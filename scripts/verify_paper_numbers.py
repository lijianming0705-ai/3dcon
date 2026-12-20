#!/usr/bin/env python3
"""
Automated Paper Number, Citation, Figure & Benchmark Integrity Checker.

Verifies:
1. All \\cite{...} (LaTeX) and [@...] (Markdown) keys exist in paper/references.bib,
   with no duplicate BibTeX entries.
2. All referenced figures (\\includegraphics and Markdown ![...](...)) exist and
   are non-empty.
3. No unresolved placeholders (PENDING_ROUND_2_BENCHMARK, TODO, TBD, XX, ???) exist
   in the manuscript.
4. Every quantitative metric cell in Result / Ablation tables in both main.tex and
   main.md is grounded in outputs/benchmarks/*.json within display-rounding
   tolerance, and main.tex / main.md result tables are mutually consistent.

Exit code:
  0  -> All checks PASSED (zero placeholders, all citations/figures/numbers grounded).
  1  -> FAILED (missing citations/figures, unresolved placeholders, missing
        benchmark JSONs, or ungrounded/mismatched numbers).
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


PLACEHOLDER_PATTERNS = [
    (re.compile(r"\[?PENDING(?:\\_|_)(?:ROUND(?:\\_|_)\d+|FINAL)(?:\\_|_)BENCHMARK\]?"), "PENDING_BENCHMARK"),
    (re.compile(r"\bTODO\b"), "TODO"),
    (re.compile(r"\bTBD\b"), "TBD"),
    (re.compile(r"\bFIXME\b"), "FIXME"),
    (re.compile(r"(?<![A-Za-z0-9_])XX+(?![A-Za-z0-9_])"), "XX"),
    (re.compile(r"\?\?\?+"), "???"),
]

NUMERIC_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9_])([+-]?\d+(?:,\d{3})*(?:\.\d+)?)(%?)\s*(?:\\times|x(?![A-Za-z]))?"
)


@dataclass
class CheckReport:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return len(self.errors) == 0


def strip_tex_comments(tex: str) -> str:
    lines = []
    for line in tex.splitlines():
        # Remove unescaped % comments while preserving \%
        out = []
        i = 0
        while i < len(line):
            if line[i] == "\\" and i + 1 < len(line) and line[i + 1] == "%":
                out.append("\\%")
                i += 2
            elif line[i] == "%":
                break
            else:
                out.append(line[i])
                i += 1
        lines.append("".join(out))
    return "\n".join(lines)


def parse_bib_keys(bib_path: Path) -> tuple[set[str], list[str]]:
    text = bib_path.read_text(encoding="utf-8")
    keys: set[str] = set()
    duplicates: list[str] = []
    for m in re.finditer(r"@\w+\s*\{\s*([^,\s]+)\s*,", text):
        k = m.group(1).strip()
        if k.lower() in {"string", "preamble", "comment"}:
            continue
        if k in keys:
            duplicates.append(k)
        keys.add(k)
    return keys, duplicates


def extract_tex_citations(tex_clean: str) -> set[str]:
    cited: set[str] = set()
    for m in re.finditer(r"\\cite[a-zA-Z]*\*?(?:\[[^\]]*\])*\{([^}]+)\}", tex_clean):
        for raw in m.group(1).split(","):
            k = raw.strip()
            if k:
                cited.add(k)
    return cited


def extract_md_citations(md_text: str) -> set[str]:
    cited: set[str] = set()
    # Pandoc/Quarto style [@key1; @key2] or [@key]
    for m in re.finditer(r"\[([^\]]*@[^\]]+)\]", md_text):
        for km in re.finditer(r"@([A-Za-z0-9_:\-]+)", m.group(1)):
            cited.add(km.group(1))
    # Also support \cite{...} if used in md
    for m in re.finditer(r"\\cite[a-zA-Z]*\*?\{([^}]+)\}", md_text):
        for raw in m.group(1).split(","):
            k = raw.strip()
            if k:
                cited.add(k)
    return cited


def resolve_figure_path(raw_path: str, paper_dir: Path) -> Path | None:
    raw = raw_path.strip().strip('"').strip("'")
    candidates = [paper_dir / raw, paper_dir.parent / raw]
    expanded: list[Path] = []
    for c in candidates:
        expanded.append(c)
        if c.suffix == "":
            for ext in (".png", ".pdf", ".jpg", ".jpeg", ".svg"):
                expanded.append(c.with_suffix(ext))
    for p in expanded:
        if p.exists() and p.is_file():
            return p
    return None


def extract_tex_figures(tex_clean: str) -> list[str]:
    figs: list[str] = []
    for m in re.finditer(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex_clean):
        figs.append(m.group(1).strip())
    return figs


def extract_md_figures(md_text: str) -> list[str]:
    figs: list[str] = []
    for m in re.finditer(r"!\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)", md_text):
        figs.append(m.group(1).strip())
    return figs


def scan_placeholders(text: str, label: str) -> list[str]:
    hits: list[str] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        for pat, tag in PLACEHOLDER_PATTERNS:
            if pat.search(line):
                snippet = line.strip()
                if len(snippet) > 100:
                    snippet = snippet[:97] + "..."
                hits.append(f"{label}:{lineno} [{tag}]: {snippet}")
    return hits


def flatten_benchmark_numbers(obj: Any, prefix: str = "") -> list[tuple[str, float]]:
    nums: list[tuple[str, float]] = []
    if isinstance(obj, bool):
        return nums
    if isinstance(obj, (int, float)):
        val = float(obj)
        if math.isfinite(val):
            nums.append((prefix, val))
    elif isinstance(obj, dict):
        for k, v in obj.items():
            nxt = f"{prefix}.{k}" if prefix else str(k)
            nums.extend(flatten_benchmark_numbers(v, nxt))
    elif isinstance(obj, list):
        for idx, v in enumerate(obj):
            nxt = f"{prefix}[{idx}]"
            nums.extend(flatten_benchmark_numbers(v, nxt))
    return nums


def parse_numeric_token(token_str: str, is_pct: bool) -> list[tuple[float, float]]:
    """
    Returns candidate (value, rounding_half_ulp) pairs for a displayed numeric token.
    For percentages like '95.4%', allows matching 95.4 OR 0.954 in JSON.
    """
    clean = token_str.replace(",", "")
    val = float(clean)
    if "." in clean:
        decimals = len(clean.split(".", 1)[1])
        half_ulp = 0.5 * (10.0 ** (-decimals))
    else:
        half_ulp = 0.5
    candidates = [(val, half_ulp + 1e-6)]
    if is_pct:
        candidates.append((val / 100.0, (half_ulp / 100.0) + 1e-6))
    return candidates


def is_result_table_context(block_text: str, surrounding_section: str) -> bool:
    """
    Determines whether a LaTeX or Markdown table is a quantitative Result/Ablation
    table that must be strictly grounded in outputs/benchmarks/*.json.
    Explicit metadata/setup tables (tab:datasets, tab:hardware, tab:ccr, tab:sota_qual,
    tab:five_petals, or '% verify:metadata') are excluded.
    """
    lower_block = block_text.lower()
    if "verify:metadata" in lower_block or "verify:setup" in lower_block:
        return False
    if "verify:results" in lower_block:
        return True

    metadata_labels = (
        "tab:datasets",
        "tab:ccr",
        "tab:sota_qual",
        "tab:five_petals",
        "tab:petals",
        "tab:architecture",
        "tab:hardware",
        "tab:runtimes",
        "tab:notation",
    )
    for ml in metadata_labels:
        if ml in lower_block:
            return False

    result_labels = ("tab:res", "tab:abl", "tab:bench", "tab:perf", "tab:gta", "tab:speedup")
    if any(rl in lower_block for rl in result_labels):
        return True

    sec_lower = surrounding_section.lower()
    return any(k in sec_lower for k in ("result", "ablation", "evaluation", "benchmark"))


def extract_tex_result_tables(tex_raw: str) -> list[dict[str, Any]]:
    tables: list[dict[str, Any]] = []
    # Track section context by position
    sec_spans: list[tuple[int, str]] = [(0, "")]
    for m in re.finditer(r"\\(?:sub)?section\*?\{([^}]+)\}", tex_raw):
        sec_spans.append((m.start(), m.group(1)))

    def section_at(pos: int) -> str:
        cur = ""
        for sp, title in sec_spans:
            if sp <= pos:
                cur = title
            else:
                break
        return cur

    for m in re.finditer(
        r"\\begin\{table\*?\}.*?\\end\{table\*?\}", tex_raw, flags=re.DOTALL
    ):
        block = m.group(0)
        sec = section_at(m.start())
        if not is_result_table_context(block, sec):
            continue
        label_m = re.search(r"\\label\{([^}]+)\}", block)
        label = label_m.group(1) if label_m else f"table@{m.start()}"
        tab_m = re.search(
            r"\\begin\{tabular\}\{[^}]*\}(.*?)\\end\{tabular\}", block, flags=re.DOTALL
        )
        rows: list[list[str]] = []
        if tab_m:
            body = strip_tex_comments(tab_m.group(1))
            # Split after \midrule if present to skip headers
            if r"\midrule" in body:
                body = body.split(r"\midrule", 1)[1]
            body = body.replace(r"\bottomrule", "").replace(r"\hline", "")
            for raw_row in body.split(r"\\"):
                row_str = raw_row.strip()
                if not row_str or row_str.startswith(r"\toprule"):
                    continue
                if row_str.startswith(r"\multicolumn"):
                    continue
                cells = [c.strip() for c in row_str.split("&")]
                if cells:
                    rows.append(cells)
        tables.append({"label": label, "section": sec, "rows": rows, "raw": block})
    return tables


def extract_md_result_tables(md_text: str) -> list[dict[str, Any]]:
    tables: list[dict[str, Any]] = []
    lines = md_text.splitlines()
    cur_sec = ""
    i = 0
    while i < len(lines):
        line = lines[i]
        hm = re.match(r"^#{1,4}\s+(.+)$", line)
        if hm:
            cur_sec = hm.group(1).strip()
            i += 1
            continue
        if line.strip().startswith("|") and i + 1 < len(lines) and re.match(
            r"^\s*\|[\s:\-\|]+\|\s*$", lines[i + 1]
        ):
            # Gather context comment above table if any
            ctx = "\n".join(lines[max(0, i - 3) : i + 1])
            tbl_lines = [line]
            j = i + 2
            while j < len(lines) and lines[j].strip().startswith("|"):
                tbl_lines.append(lines[j])
                j += 1
            if is_result_table_context(ctx + "\n" + "\n".join(tbl_lines), cur_sec):
                rows: list[list[str]] = []
                for rline in tbl_lines[1:]:
                    cells = [c.strip() for c in rline.strip().strip("|").split("|")]
                    rows.append(cells)
                tables.append(
                    {"label": f"md_table@{i+1}({cur_sec})", "section": cur_sec, "rows": rows}
                )
            i = j
            continue
        i += 1
    return tables


def clean_cell_for_numbers(cell: str) -> str:
    # Remove LaTeX formatting macros while keeping their inner text
    s = re.sub(r"\\(?:textbf|textit|emph|mathrm|mathbf|text)\{([^}]*)\}", r"\1", cell)
    s = s.replace(r"\%", "%").replace(r"\times", "x")
    s = s.replace("$", "").replace("\\", " ")
    return s


def extract_numbers_from_rows(rows: list[list[str]]) -> list[tuple[int, int, str, float, float]]:
    """
    Extracts (row_idx, col_idx, token_text, val, tol) from metric columns (col >= 1).
    Skips column 0 (method/dataset label) and skips tokens that are clearly
    identifiers like 'Petal 1', 'F@1cm', 'F@5cm', 't=0'.
    """
    extracted: list[tuple[int, int, str, float, float]] = []
    for r_idx, row in enumerate(rows):
        for c_idx, cell in enumerate(row):
            if c_idx == 0:
                continue
            cleaned = clean_cell_for_numbers(cell)
            # Remove condition tags like F@1cm, @5cm, t=0, 10%-100% range descriptions in text
            cleaned_no_at = re.sub(r"@\d+(?:\.\d+)?\s*(?:cm|mm|m)\b", "", cleaned)
            for m in NUMERIC_TOKEN_RE.finditer(cleaned_no_at):
                tok = m.group(1)
                is_pct = m.group(2) == "%"
                # Return primary candidate; full candidate list checked later
                cands = parse_numeric_token(tok, is_pct)
                extracted.append((r_idx, c_idx, m.group(0).strip(), cands[0][0], cands[0][1]))
    return extracted


def verify_paper(
    paper_tex: Path,
    benchmarks_dir: Path,
    paper_md: Path | None = None,
    bib_path: Path | None = None,
    min_tol: float = 0.0,
) -> CheckReport:
    report = CheckReport()
    paper_dir = paper_tex.parent

    if not paper_tex.exists():
        report.errors.append(f"Missing LaTeX manuscript: {paper_tex}")
        return report

    if paper_md is None:
        candidate_md = paper_dir / "main.md"
        if candidate_md.exists():
            paper_md = candidate_md

    if bib_path is None:
        bib_path = paper_dir / "references.bib"

    tex_raw = paper_tex.read_text(encoding="utf-8")
    tex_clean = strip_tex_comments(tex_raw)
    md_raw = paper_md.read_text(encoding="utf-8") if (paper_md and paper_md.exists()) else ""

    # 1. Bibliography check
    if not bib_path.exists():
        report.errors.append(f"Missing bibliography file: {bib_path}")
        bib_keys: set[str] = set()
    else:
        bib_keys, dup_keys = parse_bib_keys(bib_path)
        for dk in dup_keys:
            report.errors.append(f"Duplicate BibTeX key in {bib_path.name}: '{dk}'")
        tex_cites = extract_tex_citations(tex_clean)
        missing_tex_cites = sorted(tex_cites - bib_keys)
        for mk in missing_tex_cites:
            report.errors.append(f"Undefined LaTeX \\cite{{{mk}}} not found in {bib_path.name}")
        if md_raw:
            md_cites = extract_md_citations(md_raw)
            missing_md_cites = sorted(md_cites - bib_keys)
            for mk in missing_md_cites:
                report.errors.append(f"Undefined Markdown citation [@{mk}] not found in {bib_path.name}")
            report.stats["md_citations"] = len(md_cites)
        unused_bib = sorted(bib_keys - tex_cites)
        if unused_bib:
            report.warnings.append(f"Unused BibTeX entries ({len(unused_bib)}): {', '.join(unused_bib)}")
        report.stats["bib_keys"] = len(bib_keys)
        report.stats["tex_citations"] = len(tex_cites)

    # 2. Figure check
    tex_figs = extract_tex_figures(tex_clean)
    for fig in tex_figs:
        resolved = resolve_figure_path(fig, paper_dir)
        if resolved is None or resolved.stat().st_size == 0:
            report.errors.append(f"Missing or empty LaTeX figure: '{fig}'")
    if md_raw:
        md_figs = extract_md_figures(md_raw)
        for fig in md_figs:
            resolved = resolve_figure_path(fig, paper_dir)
            if resolved is None or resolved.stat().st_size == 0:
                report.errors.append(f"Missing or empty Markdown figure: '{fig}'")
        report.stats["md_figures"] = len(md_figs)
    report.stats["tex_figures"] = len(tex_figs)

    # 3. Placeholder check
    ph_tex = scan_placeholders(tex_clean, paper_tex.name)
    ph_md = scan_placeholders(md_raw, paper_md.name) if md_raw else []
    for hit in ph_tex + ph_md:
        report.errors.append(f"Unresolved placeholder -> {hit}")
    report.stats["placeholder_hits"] = len(ph_tex) + len(ph_md)

    # 4. Benchmark JSON loading
    bench_files = sorted(benchmarks_dir.glob("*.json")) if benchmarks_dir.exists() else []
    bench_numbers: list[tuple[str, float]] = []
    for bf in bench_files:
        try:
            data = json.loads(bf.read_text(encoding="utf-8"))
            bench_numbers.extend(flatten_benchmark_numbers(data, bf.stem))
        except Exception as exc:
            report.errors.append(f"Failed to parse benchmark JSON {bf}: {exc}")

    report.stats["benchmark_json_files"] = len(bench_files)
    report.stats["benchmark_numeric_values"] = len(bench_numbers)

    # 5. Result table verification (LaTeX + Markdown)
    tex_tables = extract_tex_result_tables(tex_raw)
    md_tables = extract_md_result_tables(md_raw) if md_raw else []
    report.stats["tex_result_tables"] = len(tex_tables)
    report.stats["md_result_tables"] = len(md_tables)

    if (tex_tables or md_tables) and not bench_files:
        report.errors.append(
            f"No benchmark JSON files found in '{benchmarks_dir}' to ground {len(tex_tables)} LaTeX / {len(md_tables)} Markdown result tables."
        )

    def check_tables(tables: list[dict[str, Any]], source_name: str) -> list[list[float]]:
        table_sigs: list[list[float]] = []
        for tbl in tables:
            nums = extract_numbers_from_rows(tbl["rows"])
            sig: list[float] = []
            for r_idx, c_idx, tok_text, val, half_ulp in nums:
                sig.append(val)
                if not bench_numbers:
                    continue
                is_pct = tok_text.endswith("%")
                raw_num = tok_text.rstrip("%xX").replace("\\times", "").strip()
                cands = parse_numeric_token(raw_num, is_pct)
                matched = False
                for cand_val, cand_ulp in cands:
                    tol = max(cand_ulp, min_tol)
                    for _, bval in bench_numbers:
                        if abs(cand_val - bval) <= tol:
                            matched = True
                            break
                    if matched:
                        break
                if not matched:
                    report.errors.append(
                        f"Ungrounded number in {source_name} [{tbl['label']}] row {r_idx+1} col {c_idx+1}: '{tok_text}' not found in {benchmarks_dir}/*.json"
                    )
            table_sigs.append(sig)
        return table_sigs

    tex_sigs = check_tables(tex_tables, paper_tex.name)
    md_sigs = check_tables(md_tables, paper_md.name if paper_md else "main.md")

    # Check LaTeX vs Markdown result table parity
    if md_raw and len(tex_sigs) != len(md_sigs):
        report.errors.append(
            f"Result table count mismatch between {paper_tex.name} ({len(tex_sigs)}) and {paper_md.name} ({len(md_sigs)})"
        )
    elif md_raw:
        for idx, (ts, ms) in enumerate(zip(tex_sigs, md_sigs), start=1):
            if len(ts) != len(ms):
                report.errors.append(
                    f"Result table #{idx} numeric cell count mismatch: {paper_tex.name} has {len(ts)}, {paper_md.name} has {len(ms)}"
                )
            else:
                for k, (tv, mv) in enumerate(zip(ts, ms)):
                    if abs(tv - mv) > 1e-6:
                        report.errors.append(
                            f"Result table #{idx} value mismatch (#{k+1}): {paper_tex.name}={tv} vs {paper_md.name}={mv}"
                        )

    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify paper citations, figures, placeholders, and numeric grounding against benchmark JSONs."
    )
    parser.add_argument(
        "--paper",
        type=Path,
        default=Path(r"D:\Dev\3dcon\paper\main.tex"),
        help="Path to main.tex",
    )
    parser.add_argument(
        "--markdown",
        type=Path,
        default=None,
        help="Optional path to main.md (defaults to sibling main.md if present)",
    )
    parser.add_argument(
        "--bib",
        type=Path,
        default=None,
        help="Optional path to references.bib (defaults to sibling references.bib)",
    )
    parser.add_argument(
        "--benchmarks",
        type=Path,
        default=Path(r"D:\Dev\3dcon\outputs\benchmarks"),
        help="Directory containing benchmark *.json files",
    )
    parser.add_argument(
        "--tol",
        type=float,
        default=0.0,
        help="Optional minimum absolute tolerance override (default uses display-precision half-ULP)",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to write verification report JSON",
    )
    args = parser.parse_args(argv)

    report = verify_paper(
        paper_tex=args.paper,
        benchmarks_dir=args.benchmarks,
        paper_md=args.markdown,
        bib_path=args.bib,
        min_tol=args.tol,
    )

    status = "PASSED" if report.passed else "FAILED"
    print(f"=== verify_paper_numbers.py: {status} ===")
    for k, v in report.stats.items():
        print(f"  [stat] {k}: {v}")
    for w in report.warnings:
        print(f"  [WARN] {w}")
    for e in report.errors:
        print(f"  [FAIL] {e}")

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(
                {
                    "status": status,
                    "passed": report.passed,
                    "stats": report.stats,
                    "warnings": report.warnings,
                    "errors": report.errors,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    return 0 if report.passed else 1


if __name__ == "__main__":
    sys.exit(main())
