"""Bauhinia-4B Collaborative Student Network with Packed INT4 + BF16 LoRA execution."""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from .config import ModelConfig


def _windows_avail_commit_bytes() -> Optional[int]:
    if os.name != "nt":
        return None
    try:
        import ctypes

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        fn = ctypes.windll.kernel32.GlobalMemoryStatusEx
        fn.argtypes = [ctypes.POINTER(MEMORYSTATUSEX)]
        fn.restype = ctypes.c_int
        if fn(ctypes.byref(stat)):
            return int(stat.ullAvailPageFile)
    except Exception:
        pass
    return None


class Int4QuantizedLinearWithLoRA(nn.Module):
    """Weight-only packed 4-bit linear layer with trainable BF16 LoRA adapters.

    Packs two 4-bit signed integers (range [-7, 7], stored offset by +8 in [1, 15])
    per uint8 byte along the input feature dimension, reducing 3.85B backbone weights
    from ~15.4 GB (FP32) / ~7.7 GB (BF16) down to ~1.93 GB + ~0.12 GB group scales.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        lora_rank: int = 16,
        lora_alpha: float = 32.0,
        group_size: int = 64,
        device: Optional[torch.device | str] = None,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.group_size = int(group_size)
        self.lora_rank = int(lora_rank)
        self.lora_alpha = float(lora_alpha)
        self.scaling = self.lora_alpha / max(1, self.lora_rank)
        self.logical_weight_numel = self.in_features * self.out_features

        # Pad in_features to multiple of 2 (and group alignment)
        self.padded_in = ((self.in_features + 1) // 2) * 2
        self.num_groups = (self.padded_in + self.group_size - 1) // self.group_size

        dev = torch.device(device) if device is not None else torch.device("cpu")
        self.register_buffer(
            "qweight",
            torch.full(
                (self.out_features, self.padded_in // 2),
                0x88,
                dtype=torch.uint8,
                device=dev,
            ),
        )
        self.register_buffer(
            "scales",
            torch.ones((self.out_features, self.num_groups), dtype=dtype, device=dev),
        )
        if bias:
            self.bias = nn.Parameter(torch.zeros(self.out_features, dtype=dtype, device=dev))
        else:
            self.register_parameter("bias", None)

        if self.lora_rank > 0:
            self.lora_A = nn.Parameter(
                torch.empty((self.lora_rank, self.in_features), dtype=dtype, device=dev)
            )
            self.lora_B = nn.Parameter(
                torch.zeros((self.out_features, self.lora_rank), dtype=dtype, device=dev)
            )
            if dev.type != "meta":
                nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        else:
            self.register_parameter("lora_A", None)
            self.register_parameter("lora_B", None)

        self._cached_weight: Optional[torch.Tensor] = None
        self._cached_bias: Optional[torch.Tensor] = None

    @torch.no_grad()
    def pack_from_float(self, weight: torch.Tensor, bias: Optional[torch.Tensor] = None) -> None:
        """Quantize and pack a float weight matrix into uint8 4-bit storage."""
        w = weight.detach()
        if w.shape != (self.out_features, self.in_features):
            raise ValueError(f"Expected weight {(self.out_features, self.in_features)}, got {tuple(w.shape)}")

        pad_cols = self.num_groups * self.group_size - self.in_features
        if pad_cols > 0:
            w = F.pad(w, (0, pad_cols), value=0.0)

        w_grp = w.view(self.out_features, self.num_groups, self.group_size).float()
        amax = w_grp.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6)
        scales = (amax / 7.0).squeeze(-1).to(self.scales.dtype)
        q = torch.clamp(torch.round(w_grp / (amax / 7.0)), -7, 7).to(torch.int8) + 8
        q_flat = q.view(self.out_features, self.num_groups * self.group_size)[:, : self.padded_in]
        q_u8 = q_flat.to(torch.uint8)
        low = q_u8[:, 0::2] & 0x0F
        high = (q_u8[:, 1::2] & 0x0F) << 4
        packed = low | high

        self.qweight.copy_(packed.to(self.qweight.device))
        self.scales.copy_(scales.to(self.scales.device))
        if self.bias is not None and bias is not None:
            self.bias.copy_(bias.detach().to(dtype=self.bias.dtype, device=self.bias.device))

    @classmethod
    @torch.no_grad()
    def from_linear(
        cls,
        linear: nn.Linear,
        lora_rank: int = 16,
        lora_alpha: float = 32.0,
        group_size: int = 64,
        device: Optional[torch.device | str] = None,
        dtype: torch.dtype = torch.bfloat16,
        seed: Optional[int] = None,
        init_scale: float = 1.0,
        portable_cpu_init: bool = False,
    ) -> "Int4QuantizedLinearWithLoRA":
        target_dev = torch.device(device) if device is not None else linear.weight.device
        if target_dev.type == "meta":
            target_dev = torch.device("cpu")
        mod = cls(
            in_features=linear.in_features,
            out_features=linear.out_features,
            bias=(linear.bias is not None),
            lora_rank=lora_rank,
            lora_alpha=lora_alpha,
            group_size=group_size,
            device=target_dev,
            dtype=dtype,
        )
        if linear.weight.device.type == "meta":
            rng_dev = torch.device("cpu") if portable_cpu_init else target_dev
            gen = torch.Generator(device=rng_dev)
            gen.manual_seed(42 if seed is None else int(seed))
            std = float(init_scale) / math.sqrt(linear.in_features)
            tmp_w = (
                torch.randn(
                    (linear.out_features, linear.in_features),
                    generator=gen,
                    device=rng_dev,
                    dtype=torch.float32 if portable_cpu_init else dtype,
                )
                * std
            )
            tmp_b = torch.zeros(linear.out_features, device=rng_dev, dtype=dtype) if linear.bias is not None else None
            # Pack directly from CPU float32 when portable_cpu_init=True before transferring buffers to target_dev
            mod.pack_from_float(tmp_w, tmp_b)
            del tmp_w
        else:
            mod.pack_from_float(linear.weight.to(target_dev), linear.bias.to(target_dev) if linear.bias is not None else None)
        return mod

    def dequantize_weight(self, dtype: torch.dtype) -> torch.Tensor:
        low = (self.qweight & 0x0F).to(torch.int8) - 8
        high = ((self.qweight >> 4) & 0x0F).to(torch.int8) - 8
        q_full = torch.stack((low, high), dim=-1).view(self.out_features, self.padded_in)
        if self.num_groups * self.group_size == self.in_features:
            scales = self.scales if self.scales.dtype == dtype else self.scales.to(dtype)
            return (
                q_full.view(self.out_features, self.num_groups, self.group_size).to(dtype)
                * scales.unsqueeze(-1)
            ).view(self.out_features, self.in_features)
        pad_cols = self.num_groups * self.group_size - self.padded_in
        if pad_cols > 0:
            q_full = F.pad(q_full, (0, pad_cols), value=0)
        q_grp = q_full.view(self.out_features, self.num_groups, self.group_size).to(dtype)
        w = (q_grp * self.scales.to(dtype).unsqueeze(-1)).view(
            self.out_features, self.num_groups * self.group_size
        )
        return w[:, : self.in_features]

    @torch.no_grad()
    def prepare_fast_inference(self, dtype: Optional[torch.dtype] = None) -> None:
        """Cache merged dequantized + LoRA BF16 weight for zero-overhead inference."""
        if self.qweight.device.type == "meta":
            return
        tgt_dtype = dtype or self.scales.dtype
        w = self.dequantize_weight(tgt_dtype)
        if self.lora_A is not None and self.lora_B is not None:
            w = w + torch.matmul(self.lora_B.to(tgt_dtype), self.lora_A.to(tgt_dtype)) * self.scaling
        self._cached_weight = w.contiguous()
        self._cached_bias = self.bias.to(tgt_dtype) if self.bias is not None else None

    def release_fast_inference(self) -> None:
        self._cached_weight = None
        self._cached_bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training and self._cached_weight is not None:
            cw = self._cached_weight
            x_c = x if x.dtype == cw.dtype else x.to(cw.dtype)
            cb = (
                (self._cached_bias if self._cached_bias.dtype == cw.dtype else self._cached_bias.to(cw.dtype))
                if self._cached_bias is not None
                else None
            )
            return F.linear(x_c, cw, cb)
        w = self.dequantize_weight(x.dtype)
        bias = self.bias.to(x.dtype) if self.bias is not None else None
        out = F.linear(x, w, bias)
        if self.lora_A is not None and self.lora_B is not None:
            lora_out = F.linear(F.linear(x, self.lora_A.to(x.dtype)), self.lora_B.to(x.dtype))
            out = out + lora_out * self.scaling
        return out

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"lora_rank={self.lora_rank}, group_size={self.group_size}, packed=int4"
        )


class SparseWindowAttention(nn.Module):
    """Fast-VGGT-inspired local windowed multi-head self-attention with optional shift."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        window_size: int = 64,
        shift_window: bool = False,
        qkv_bias: bool = True,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.window_size = max(8, int(window_size))
        self.shift_window = shift_window
        self.qkv = nn.Linear(embed_dim, embed_dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(embed_dim, embed_dim, bias=qkv_bias)
        self._mask_cache: Dict[Tuple[int, int, str, torch.dtype], torch.Tensor] = {}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        shift = self.window_size // 2 if (self.shift_window and seq_len > self.window_size) else 0
        if shift > 0:
            x = torch.roll(x, shifts=-shift, dims=1)

        pad_len = (self.window_size - (seq_len % self.window_size)) % self.window_size
        if pad_len > 0:
            x_in = F.pad(x, (0, 0, 0, pad_len), value=0.0)
        else:
            x_in = x

        total_len = x_in.shape[1]
        num_win = total_len // self.window_size

        qkv = self.qkv(x_in)
        qkv = qkv.view(bsz * num_win, self.window_size, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B*nw, H, W, Hd)
        q, k, v = qkv[0], qkv[1], qkv[2]

        # Mask padded tokens in last window if pad_len > 0 (bounded LRU cache avoids per-layer allocations)
        attn_mask = None
        if pad_len > 0:
            m_key = (seq_len, bsz, str(x.device), q.dtype)
            attn_mask = self._mask_cache.get(m_key)
            if attn_mask is None:
                valid = torch.ones((bsz, total_len), dtype=torch.bool, device=x.device)
                valid[:, seq_len:] = False
                valid_win = valid.view(bsz * num_win, self.window_size)
                attn_mask = torch.zeros((bsz * num_win, 1, 1, self.window_size), dtype=q.dtype, device=x.device)
                attn_mask.masked_fill_(~valid_win.unsqueeze(1).unsqueeze(2), float("-inf"))
                if len(self._mask_cache) >= 16:
                    self._mask_cache.clear()
                self._mask_cache[m_key] = attn_mask

        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=0.0)
        attn = attn.transpose(1, 2).contiguous().view(bsz, total_len, dim)
        if pad_len > 0:
            attn = attn[:, :seq_len, :]
        if shift > 0:
            attn = torch.roll(attn, shifts=shift, dims=1)
        return self.proj(attn)


class SparseTransformerBlock(nn.Module):
    """Pre-LN Transformer block with standard 2-linear FFN (12*d^2 params)."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        window_size: int = 64,
        shift_window: bool = False,
        qkv_bias: bool = True,
        mlp_bias: bool = True,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = SparseWindowAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            window_size=window_size,
            shift_window=shift_window,
            qkv_bias=qkv_bias,
        )
        self.norm2 = nn.LayerNorm(embed_dim)
        hidden_dim = int(embed_dim * mlp_ratio)
        self.fc1 = nn.Linear(embed_dim, hidden_dim, bias=mlp_bias)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, embed_dim, bias=mlp_bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        h = self.fc2(self.act(self.fc1(self.norm2(x))))
        return x + h


class BauhiniaStudentNet(nn.Module):
    """Bauhinia-4B Collaborative Student Network.

    Supports:
    - Exact ~3.86B parameter verification via `with torch.device("meta"): BauhiniaStudentNet(ModelConfig.bauhinia_4b_spec())`
    - Real single-GPU (24GB RTX 5090 D v2 / Colab T4-L4) execution via packed INT4 + BF16 LoRA adapters
      and gradient checkpointing (`BauhiniaStudentNet.from_config(cfg, quantize_4bit=True, device="cuda")`).
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.embed_dim

        self.feat_proj = nn.Linear(cfg.in_channels, d)
        self.coord_proj = nn.Linear(3, d)
        self.stem_norm = nn.LayerNorm(d)

        self.blocks = nn.ModuleList(
            [
                SparseTransformerBlock(
                    embed_dim=d,
                    num_heads=cfg.heads,
                    mlp_ratio=cfg.mlp_ratio,
                    window_size=cfg.window_size,
                    shift_window=(i % 2 == 1),
                    qkv_bias=cfg.qkv_bias,
                    mlp_bias=cfg.mlp_bias,
                )
                for i in range(cfg.depth)
            ]
        )
        self.final_norm = nn.LayerNorm(d)

        # 5 output heads
        self.occ_head = nn.Linear(d, 1)
        self.sdf_head = nn.Linear(d, 1)
        self.normal_head = nn.Linear(d, 3)
        self.sem_head = nn.Linear(d, cfg.num_sem_classes)
        self.conf_head = nn.Linear(d, 1)

        # Speculative Early-Exit heads at intermediate depth (layer = cfg.early_exit_layer, mid = cfg.mid_exit_layer)
        self.early_exit_layer = max(1, min(cfg.depth, int(cfg.early_exit_layer)))
        self.mid_exit_layer = max(self.early_exit_layer, min(cfg.depth, int(getattr(cfg, "mid_exit_layer", cfg.depth // 2))))
        self.early_norm = nn.LayerNorm(d)
        self.early_occ_head = nn.Linear(d, 1)
        self.early_sdf_head = nn.Linear(d, 1)
        self.early_normal_head = nn.Linear(d, 3)
        self.early_sem_head = nn.Linear(d, cfg.num_sem_classes)
        self.early_conf_head = nn.Linear(d, 1)

        self._is_quantized_int4 = False
        self._fast_inference_prepared = False

    @classmethod
    def from_config(
        cls,
        cfg: ModelConfig,
        quantize_4bit: bool = False,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.bfloat16,
    ) -> "BauhiniaStudentNet":
        """Instantiate cleanly; when quantize_4bit=True, constructs on meta first (0 RAM)
        and materializes packed INT4+BF16 LoRA layers directly on `device`."""
        target_dev = torch.device(device)
        if quantize_4bit:
            with torch.device("meta"):
                model = cls(cfg)
            model.to_int4_lora(device=target_dev, dtype=dtype)
            return model

        model = cls(cfg).to(device=target_dev, dtype=dtype)
        return model

    @torch.no_grad()
    def to_int4_lora(
        self,
        device: str | torch.device = "cuda",
        dtype: torch.dtype = torch.bfloat16,
    ) -> "BauhiniaStudentNet":
        """Convert backbone transformer linears to packed INT4 + trainable BF16 LoRA,
        and materialize stem/norm/heads in BF16 on `device`."""
        target_dev = torch.device(device)
        portable_cpu_init = bool(getattr(self.cfg, "portable_cpu_init", False))
        layer_idx = 0

        # Materialize non-backbone modules first
        for mod_name in (
            "feat_proj",
            "coord_proj",
            "stem_norm",
            "final_norm",
            "occ_head",
            "sdf_head",
            "normal_head",
            "sem_head",
            "conf_head",
            "early_norm",
            "early_occ_head",
            "early_sdf_head",
            "early_normal_head",
            "early_sem_head",
            "early_conf_head",
        ):
            mod = getattr(self, mod_name)
            if any(p.device.type == "meta" for p in mod.parameters()):
                new_mod = self._materialize_small_module(
                    mod, target_dev, dtype, seed=self.cfg.seed + layer_idx, portable_cpu_init=portable_cpu_init
                )
                setattr(self, mod_name, new_mod)
                layer_idx += 1
            else:
                mod.to(device=target_dev, dtype=dtype)

        # Quantize each transformer block in place layer-by-layer (peak temp < 80 MB)
        for blk in self.blocks:
            for norm_attr in ("norm1", "norm2"):
                norm = getattr(blk, norm_attr)
                if any(p.device.type == "meta" for p in norm.parameters()):
                    setattr(
                        blk,
                        norm_attr,
                        self._materialize_small_module(
                            norm, target_dev, dtype, self.cfg.seed + layer_idx, portable_cpu_init=portable_cpu_init
                        ),
                    )
                else:
                    norm.to(device=target_dev, dtype=dtype)
                layer_idx += 1

            # Replace 4 large linears in block with Int4QuantizedLinearWithLoRA
            for parent, attr, i_scale in (
                (blk.attn, "qkv", 1.0),
                (blk.attn, "proj", 0.01),
                (blk, "fc1", 1.0),
                (blk, "fc2", 0.01),
            ):
                lin = getattr(parent, attr)
                if isinstance(lin, nn.Linear):
                    q_lin = Int4QuantizedLinearWithLoRA.from_linear(
                        lin,
                        lora_rank=self.cfg.lora_rank,
                        lora_alpha=self.cfg.lora_alpha,
                        group_size=self.cfg.quant_group_size,
                        device=target_dev,
                        dtype=dtype,
                        seed=self.cfg.seed + layer_idx,
                        init_scale=i_scale,
                        portable_cpu_init=portable_cpu_init,
                    )
                    setattr(parent, attr, q_lin)
                    del lin
                layer_idx += 1

        self._is_quantized_int4 = True
        self.configure_trainable_params(train_lora_and_heads_only=True)
        return self

    @staticmethod
    def _materialize_small_module(
        mod: nn.Module,
        device: torch.device,
        dtype: torch.dtype,
        seed: int,
        portable_cpu_init: bool = False,
    ) -> nn.Module:
        rng_dev = torch.device("cpu") if portable_cpu_init else device
        gen = torch.Generator(device=rng_dev)
        gen.manual_seed(seed)
        if isinstance(mod, nn.Linear):
            new_m = nn.Linear(mod.in_features, mod.out_features, bias=(mod.bias is not None), device=device, dtype=dtype)
            std = 1.0 / math.sqrt(mod.in_features)
            w_init = torch.randn(new_m.weight.shape, generator=gen, device=rng_dev, dtype=torch.float32) * std
            new_m.weight.copy_(w_init.to(device=device, dtype=dtype))
            if new_m.bias is not None:
                new_m.bias.zero_()
            return new_m
        if isinstance(mod, nn.LayerNorm):
            new_m = nn.LayerNorm(mod.normalized_shape, eps=mod.eps, elementwise_affine=mod.elementwise_affine, device=device, dtype=dtype)
            if new_m.weight is not None:
                new_m.weight.fill_(1.0)
            if new_m.bias is not None:
                new_m.bias.zero_()
            return new_m
        return mod.to_empty(device=device).to(dtype=dtype)

    def configure_trainable_params(self, train_lora_and_heads_only: bool = True) -> None:
        if not train_lora_and_heads_only:
            for p in self.parameters():
                p.requires_grad_(True)
            return

        for p in self.parameters():
            p.requires_grad_(False)

        # Train stem, heads, norms, early-exit heads, and LoRA A/B adapters
        for mod in (
            self.feat_proj,
            self.coord_proj,
            self.stem_norm,
            self.final_norm,
            self.occ_head,
            self.sdf_head,
            self.normal_head,
            self.sem_head,
            self.conf_head,
            self.early_norm,
            self.early_occ_head,
            self.early_sdf_head,
            self.early_normal_head,
            self.early_sem_head,
            self.early_conf_head,
        ):
            for p in mod.parameters():
                p.requires_grad_(True)

        for m in self.modules():
            if isinstance(m, Int4QuantizedLinearWithLoRA):
                if m.lora_A is not None:
                    m.lora_A.requires_grad_(True)
                if m.lora_B is not None:
                    m.lora_B.requires_grad_(True)
            elif isinstance(m, nn.LayerNorm):
                for p in m.parameters():
                    p.requires_grad_(True)

    def logical_param_count(self) -> int:
        """Total logical parameter count (counting packed INT4 weights at full matrix numel)."""
        total = sum(p.numel() for p in self.parameters())
        for m in self.modules():
            if isinstance(m, Int4QuantizedLinearWithLoRA):
                total += m.logical_weight_numel
        return total

    def trainable_param_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    @torch.no_grad()
    def prepare_fast_inference(self, max_blocks: Optional[int] = None) -> int:
        """Idempotently cache merged weights on quantized blocks within available GPU/host commit."""
        if not self._is_quantized_int4:
            self._fast_inference_prepared = True
            return len(self.blocks)
        dev = next(self.parameters()).device
        dtype = self.feat_proj.weight.dtype
        elem_bytes = 2 if dtype in (torch.float16, torch.bfloat16) else 4
        cached_blocks = 0
        for idx, blk in enumerate(self.blocks):
            if max_blocks is not None and idx >= max_blocks:
                break
            q_mods = [m for m in blk.modules() if isinstance(m, Int4QuantizedLinearWithLoRA)]
            if q_mods and all(m._cached_weight is not None for m in q_mods):
                cached_blocks += 1
                continue
            bytes_per_block = sum(m.logical_weight_numel * elem_bytes for m in q_mods)
            if dev.type == "cuda":
                free_b, _ = torch.cuda.mem_get_info(dev)
                if free_b < bytes_per_block + 2_500_000_000:
                    break
            avail_commit = _windows_avail_commit_bytes()
            if avail_commit is not None and avail_commit < bytes_per_block + 4_500_000_000:
                break
            newly_cached: list[Int4QuantizedLinearWithLoRA] = []
            try:
                for m in q_mods:
                    if m._cached_weight is None:
                        m.prepare_fast_inference(dtype=dtype)
                        newly_cached.append(m)
            except RuntimeError as exc:
                msg = str(exc).lower()
                if "out of memory" not in msg and "not enough memory" not in msg:
                    raise
                for m in newly_cached:
                    m.release_fast_inference()
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
                break
            cached_blocks += 1
        any_cached = any(
            m._cached_weight is not None
            for m in self.modules()
            if isinstance(m, Int4QuantizedLinearWithLoRA)
        )
        self._fast_inference_prepared = any_cached
        # Warm up CUDA cublasLt / SDPA kernels once so first benchmark call has zero cold-start jitter
        if dev.type == "cuda" and self._fast_inference_prepared:
            was_training = self.training
            self.eval()
            dummy_f = torch.zeros((1, 256, self.cfg.in_channels), device=dev, dtype=dtype)
            dummy_c = torch.zeros((1, 256, 3), device=dev, dtype=dtype)
            warm_gate = 0.0 if cached_blocks <= self.early_exit_layer else 1.0
            use_amp = dtype in (torch.float16, torch.bfloat16)
            with torch.amp.autocast("cuda", dtype=dtype, enabled=use_amp):
                _ = self.forward_early_exit(dummy_f, dummy_c, tau=0.12, tau_early=warm_gate)
            torch.cuda.empty_cache()
            if was_training:
                self.train()
        return cached_blocks

    def release_fast_inference(self) -> None:
        for m in self.modules():
            if isinstance(m, Int4QuantizedLinearWithLoRA):
                m.release_fast_inference()
        self._fast_inference_prepared = False
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _apply_heads(self, h: torch.Tensor, trunc: float, early: bool = False) -> Dict[str, torch.Tensor]:
        if early:
            hn = self.early_norm(h)
            occ_logit = self.early_occ_head(hn)
            raw_sdf = self.early_sdf_head(hn).float() * 0.25
            normal_raw = self.early_normal_head(hn)
            sem_logits = self.early_sem_head(hn)
            conf_raw = self.early_conf_head(hn)
        else:
            hn = self.final_norm(h)
            occ_logit = self.occ_head(hn)
            raw_sdf = self.sdf_head(hn).float() * 0.25
            normal_raw = self.normal_head(hn)
            sem_logits = self.sem_head(hn)
            conf_raw = self.conf_head(hn)

        sdf = (trunc * (raw_sdf / (1.0 + raw_sdf.abs()))).to(h.dtype)
        n_f = normal_raw.float()
        n_len = torch.linalg.norm(n_f, dim=-1, keepdim=True)
        fallback_n = torch.zeros_like(n_f)
        fallback_n[..., 2] = 1.0
        normal = torch.where(n_len > 1e-8, n_f / n_len.clamp_min(1e-8), fallback_n).to(h.dtype)
        confidence = torch.sigmoid(conf_raw.float()).to(h.dtype)
        return {
            "occ_logit": occ_logit,
            "sdf": sdf,
            "normal": normal,
            "sem_logits": sem_logits,
            "confidence": confidence,
        }

    @staticmethod
    def _sanitize_inputs(
        features: torch.Tensor, coords: Optional[torch.Tensor]
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        f = torch.nan_to_num(features, nan=0.0, posinf=1e4, neginf=-1e4).clamp(-1e4, 1e4)
        c = (
            torch.nan_to_num(coords, nan=0.0, posinf=1e4, neginf=-1e4).clamp(-1e4, 1e4)
            if coords is not None
            else None
        )
        return f, c

    def forward(
        self,
        features: torch.Tensor,
        coords: Optional[torch.Tensor] = None,
        tau: Optional[float] = None,
        early_exit: bool = False,
        early_exit_thresh: Optional[float] = None,
    ) -> Dict[str, torch.Tensor]:
        """Forward pass on sparse voxel tokens (also attaches `early_preds` during training)."""
        if early_exit and not self.training:
            return self.forward_early_exit(
                features, coords=coords, tau=tau, tau_early=early_exit_thresh
            )

        if features.dim() == 2:
            features = features.unsqueeze(0)
            if coords is not None and coords.dim() == 2:
                coords = coords.unsqueeze(0)

        features, coords = self._sanitize_inputs(features, coords)
        target_dtype = self.feat_proj.weight.dtype
        x_in = features.to(target_dtype)
        h = self.feat_proj(x_in)
        if coords is not None:
            h = h + self.coord_proj(coords.to(target_dtype))
        h = self.stem_norm(h)

        trunc = float(tau if tau is not None else 0.12)
        early_preds = None
        mid_preds = None
        use_ckpt = self.training and self.cfg.grad_checkpointing and torch.is_grad_enabled() and h.requires_grad
        for idx, blk in enumerate(self.blocks):
            if use_ckpt:
                h = grad_checkpoint(blk, h, use_reentrant=False)
            else:
                h = blk(h)
            if self.training and idx == self.early_exit_layer - 1:
                early_preds = self._apply_heads(h, trunc, early=True)
            elif self.training and idx == self.mid_exit_layer - 1 and self.mid_exit_layer < len(self.blocks):
                mid_preds = self._apply_heads(h, trunc, early=True)

        out = self._apply_heads(h, trunc, early=False)
        if early_preds is not None:
            out["early_preds"] = early_preds  # type: ignore[assignment]
        if mid_preds is not None:
            out["mid_preds"] = mid_preds  # type: ignore[assignment]
        return out

    @torch.inference_mode()
    def forward_early_exit(
        self,
        features: torch.Tensor,
        coords: Optional[torch.Tensor] = None,
        tau: Optional[float] = None,
        tau_early: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Progressive 3-stage speculative early-exit forward pass (layer 8 -> layer 16 -> layer 34)."""
        if features.dim() == 2:
            features = features.unsqueeze(0)
            if coords is not None and coords.dim() == 2:
                coords = coords.unsqueeze(0)

        features, coords = self._sanitize_inputs(features, coords)
        target_dtype = self.feat_proj.weight.dtype
        h = self.feat_proj(features.to(target_dtype))
        if coords is not None:
            h = h + self.coord_proj(coords.to(target_dtype))
        h = self.stem_norm(h)

        trunc = float(tau if tau is not None else 0.12)
        gate = float(tau_early if tau_early is not None else self.cfg.tau_early)

        for blk in self.blocks[: self.early_exit_layer]:
            h = blk(h)

        preds = self._apply_heads(h, trunc, early=True)
        if gate <= 0.0 or self.early_exit_layer >= len(self.blocks):
            preds["early_exit_ratio"] = 1.0
            return preds

        conf_flat = preds["confidence"].squeeze(-1)  # (B, N)
        hard_mask = conf_flat < gate
        early_exit_ratio = float((~hard_mask).float().mean().item())

        if torch.any(hard_mask):
            h_rem = h[hard_mask].unsqueeze(0)
            # Stage 2: mid_exit_layer checkpoint
            if self.mid_exit_layer > self.early_exit_layer and self.mid_exit_layer < len(self.blocks):
                for blk in self.blocks[self.early_exit_layer : self.mid_exit_layer]:
                    h_rem = blk(h_rem)
                mid_preds = self._apply_heads(h_rem, trunc, early=True)
                mid_conf = mid_preds["confidence"].squeeze(-1)
                still_hard = mid_conf < gate
                # Write stage-2 exits back
                hard_indices = torch.nonzero(hard_mask, as_tuple=False)
                mid_exit_mask = ~still_hard.squeeze(0)
                if torch.any(mid_exit_mask):
                    ex_idx = hard_indices[mid_exit_mask]
                    for k in ("occ_logit", "sdf", "normal", "sem_logits", "confidence"):
                        preds[k][ex_idx[:, 0], ex_idx[:, 1]] = mid_preds[k].squeeze(0)[mid_exit_mask]
                if torch.any(still_hard):
                    h_deep = h_rem[still_hard].unsqueeze(0)
                    for blk in self.blocks[self.mid_exit_layer :]:
                        h_deep = blk(h_deep)
                    deep_preds = self._apply_heads(h_deep, trunc, early=False)
                    deep_idx = hard_indices[still_hard.squeeze(0)]
                    for k in ("occ_logit", "sdf", "normal", "sem_logits", "confidence"):
                        preds[k][deep_idx[:, 0], deep_idx[:, 1]] = deep_preds[k].squeeze(0)
            else:
                for blk in self.blocks[self.early_exit_layer :]:
                    h_rem = blk(h_rem)
                deep_preds = self._apply_heads(h_rem, trunc, early=False)
                for k in ("occ_logit", "sdf", "normal", "sem_logits", "confidence"):
                    preds[k][hard_mask] = deep_preds[k].squeeze(0)

        preds["early_exit_ratio"] = early_exit_ratio
        return preds

    def save_lora_checkpoint(self, path: str | Path, extra_meta: Optional[Dict[str, Any]] = None) -> Path:
        """Save only trainable parameters (LoRA + stem + norms + heads) + config (<100 MB)."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        trainable_state = {
            k: v.detach().cpu()
            for k, v in self.state_dict().items()
            if not (k.endswith(".qweight") or k.endswith(".scales"))
        }
        payload = {
            "config": self.cfg.to_dict(),
            "is_quantized_int4": self._is_quantized_int4,
            "logical_param_count": self.logical_param_count(),
            "trainable_param_count": self.trainable_param_count(),
            "state_dict": trainable_state,
            "meta": extra_meta or {},
        }
        torch.save(payload, out_path)
        return out_path

    @classmethod
    def load_lora_checkpoint(
        cls,
        path: str | Path,
        quantize_4bit: bool = True,
        device: str | torch.device = "cuda",
        dtype: torch.dtype = torch.bfloat16,
    ) -> Tuple["BauhiniaStudentNet", Dict[str, Any]]:
        payload = torch.load(Path(path), map_location="cpu", weights_only=True)
        cfg = ModelConfig.from_dict(payload["config"])
        model = cls.from_config(cfg, quantize_4bit=quantize_4bit, device=device, dtype=dtype)
        missing, unexpected = model.load_state_dict(payload["state_dict"], strict=False)
        # Only qweight/scales buffers may be missing if loading LoRA-only delta
        bad_missing = [k for k in missing if not (k.endswith(".qweight") or k.endswith(".scales"))]
        if bad_missing:
            raise RuntimeError(f"Unexpected missing keys in LoRA checkpoint: {bad_missing}")
        if unexpected:
            raise RuntimeError(f"Unexpected keys in LoRA checkpoint: {unexpected}")
        return model, payload.get("meta", {})
