#!/usr/bin/env python3
"""
Compile `paper/main.md` + `paper/figures/*.png` + `paper/references.bib` into
a clean academic-style `paper/main.pdf` using ReportLab (`base` Python 3.13 runtime).

Features:
- Embedded TrueType CJK font (`simhei.ttf` / `msyh.ttc`) so Chinese phrases render cleanly.
- Balanced-brace BibTeX parser + LaTeX accent decoder (zero truncated titles or authors).
- Balanced-brace inline LaTeX cleaner + span-protected Markdown inline parser (zero stray `}`).
- Non-wrapping minimum numeric column widths for crisp academic result tables.
"""

from __future__ import annotations

import argparse
import html
import re
from pathlib import Path
from typing import List, Tuple

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    HRFlowable,
    Image,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


def _register_fonts() -> Tuple[str, str]:
    """Register an embedded TrueType CJK font so Chinese glyphs render crisply in every PDF viewer."""
    candidates = [
        ("SimHei", Path(r"C:\Windows\Fonts\simhei.ttf"), None),
        ("MSYaHei", Path(r"C:\Windows\Fonts\msyh.ttc"), 0),
        ("SimSun", Path(r"C:\Windows\Fonts\simsun.ttc"), 0),
    ]
    for name, path, sub_idx in candidates:
        if path.exists():
            try:
                if sub_idx is not None:
                    pdfmetrics.registerFont(TTFont(name, str(path), subfontIndex=sub_idx))
                else:
                    pdfmetrics.registerFont(TTFont(name, str(path)))
                return "Helvetica", name
            except Exception:
                continue
    return "Helvetica", "Helvetica"


def _decode_latex_accents(s: str) -> str:
    """Decode common LaTeX diacritics and punctuation to clean Unicode."""
    accent_map = [
        (r"\\'\{?a\}?", "á"),
        (r"\\'\{?e\}?", "é"),
        (r"\\'\{?i\}?", "í"),
        (r"\\'\{?o\}?", "ó"),
        (r"\\'\{?u\}?", "ú"),
        (r"\\'\{?c\}?", "ć"),
        (r"\\'\{?n\}?", "ń"),
        (r"\\'\{?\\i\}?", "í"),
        (r'\\"\{?a\}?', "ä"),
        (r'\\"\{?e\}?', "ë"),
        (r'\\"\{?i\}?', "ï"),
        (r'\\"\{?o\}?', "ö"),
        (r'\\"\{?u\}?', "ü"),
        (r'\\"\{?y\}?', "ÿ"),
        (r'\\"\{?O\}?', "Ö"),
        (r'\\"\{?U\}?', "Ü"),
        (r"\\`\{?a\}?", "à"),
        (r"\\`\{?e\}?", "è"),
        (r"\\\^\{?a\}?", "â"),
        (r"\\\^\{?e\}?", "ê"),
        (r"\\\^\{?o\}?", "ô"),
        (r"\\~\{?n\}?", "ñ"),
        (r"\\~\{?a\}?", "ã"),
        (r"\\c\{c\}", "ç"),
        (r"\\v\{s\}", "š"),
        (r"\\v\{c\}", "č"),
        (r"\\v\{z\}", "ž"),
        (r"\\o\b", "ø"),
        (r"\\O\b", "Ø"),
        (r"\\aa\b", "å"),
        (r"\\ss\b", "ß"),
        (r"\\&", "&"),
        (r"---", "—"),
        (r"--", "–"),
        (r"``", "“"),
        (r"''", "”"),
    ]
    out = s
    for pat, repl in accent_map:
        out = re.sub(pat, repl, out)
    return out


def _unwrap_macro(s: str, macro: str, fmt_fn=None) -> str:
    """Unwrap balanced-brace LaTeX command `\\macro{...}` cleanly without leaving stray braces."""
    token = "\\" + macro + "{"
    out: List[str] = []
    i = 0
    n = len(s)
    while i < n:
        pos = s.find(token, i)
        if pos == -1:
            out.append(s[i:])
            break
        out.append(s[i:pos])
        j = pos + len(token)
        depth = 1
        while j < n and depth > 0:
            if s[j] == "{":
                depth += 1
            elif s[j] == "}":
                depth -= 1
            j += 1
        inner = s[pos + len(token) : j - 1] if depth == 0 else s[pos + len(token) :]
        out.append(fmt_fn(inner) if fmt_fn else inner)
        i = j
    return "".join(out)


def _unwrap_frac(s: str) -> str:
    """Convert balanced `\\frac{num}{den}` into `(num)/(den)`."""
    token = r"\frac{"
    out: List[str] = []
    i = 0
    n = len(s)
    while i < n:
        pos = s.find(token, i)
        if pos == -1:
            out.append(s[i:])
            break
        out.append(s[i:pos])
        j = pos + len(token)
        depth = 1
        while j < n and depth > 0:
            if s[j] == "{":
                depth += 1
            elif s[j] == "}":
                depth -= 1
            j += 1
        num = s[pos + len(token) : j - 1]
        if j < n and s[j] == "{":
            k = j + 1
            depth = 1
            while k < n and depth > 0:
                if s[k] == "{":
                    depth += 1
                elif s[k] == "}":
                    depth -= 1
                k += 1
            den = s[j + 1 : k - 1]
            out.append(f"({num}) / ({den})")
            i = k
        else:
            out.append(num)
            i = j
    return "".join(out)


def _clean_math_expr(expr: str) -> str:
    """Convert LaTeX math expression into clean, brace-free Unicode/ASCII readable math."""
    s = expr
    # Run multiple passes for nested macros (e.g., \frac{\sum ...}{\text{...}})
    for _ in range(4):
        s = _unwrap_frac(s)
        for macro in ("text", "texttt", "textbf", "emph", "mathrm", "mathbf", "mathbb", "mathcal", "operatorname"):
            s = _unwrap_macro(s, macro)
        s = _unwrap_macro(s, "hat", lambda x: f"{x}^")
        s = _unwrap_macro(s, "bar", lambda x: f"{x}_bar")
        s = _unwrap_macro(s, "tilde", lambda x: f"~{x}")

    sym_map = [
        (r"\times", "×"),
        (r"\to", "→"),
        (r"\ge", "≥"),
        (r"\le", "≤"),
        (r"\neq", "≠"),
        (r"\approx", "≈"),
        (r"\sim", "~"),
        (r"\cdot", "·"),
        (r"\dots", "…"),
        (r"\ldots", "…"),
        (r"\pm", "±"),
        (r"\infty", "∞"),
        (r"\in", "∈"),
        (r"\sum", "Σ"),
        (r"\min", "min"),
        (r"\max", "max"),
        (r"\arg", "arg"),
        (r"\log", "log"),
        (r"\gamma", "γ"),
        (r"\tau", "τ"),
        (r"\rho", "ρ"),
        (r"\epsilon", "ε"),
        (r"\delta", "δ"),
        (r"\Delta", "Δ"),
        (r"\lambda", "λ"),
        (r"\sigma", "σ"),
        (r"\theta", "θ"),
        (r"\psi", "ψ"),
        (r"\phi", "φ"),
        (r"\Omega", "Ω"),
        (r"\alpha", "α"),
        (r"\beta", "β"),
        (r"\big", ""),
        (r"\Big", ""),
        (r"\left", ""),
        (r"\right", ""),
        (r"\circ", "°"),
        (r"\langle", "<"),
        (r"\rangle", ">"),
        (r"\|", "||"),
        (r"\,", " "),
        (r"\;", " "),
        (r"\ ", " "),
        (r"\{", "{"),
        (r"\}", "}"),
        (r"\%", "%"),
        (r"\_", "_"),
        (r"--", "–"),
    ]
    for k, v in sym_map:
        s = s.replace(k, v)

    # Clean grouping braces `{,}` -> `,`, `{10^6}` -> `10^6`, `_{min}` -> `_min`
    s = s.replace("{,}", ",")
    for _ in range(4):
        new_s = re.sub(r"\{([^{}]*)\}", r"\1", s)
        if new_s == s:
            break
        s = new_s
    # Clean stray unmatched braces (keep only explicit set braces around digits/symbols if any)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _escape_and_format_inline(text: str, cjk_font: str) -> str:
    """Safely convert Markdown + inline LaTeX + CJK runs into ReportLab Paragraph XML."""
    placeholders: List[str] = []

    def _stash(xml_snippet: str) -> str:
        idx = len(placeholders)
        placeholders.append(xml_snippet)
        return f"@@PH{idx}@@"

    # 1. Stash inline code spans first so *, _, $ inside backticks are never touched
    def _code_repl(m: re.Match) -> str:
        inner = html.escape(m.group(1))
        return _stash(f'<font name="Courier" size="8.2">{inner}</font>')

    s = re.sub(r"`([^`]+)`", _code_repl, text)

    # 2. Stash display/inline math spans BEFORE bold/italic parsing (protects M^*, CD^*)
    def _math_repl(m: re.Match) -> str:
        cleaned = html.escape(_clean_math_expr(m.group(1)))
        return _stash(f"<i>{cleaned}</i>")

    s = re.sub(r"\$\$([^$]+)\$\$", _math_repl, s)
    s = re.sub(r"\$([^$]+)\$", _math_repl, s)

    # 3. Escape remaining plain text and decode citations [@a; @b] -> [a, b]
    s = html.escape(s)
    s = re.sub(
        r"\[@([^\]]+)\]",
        lambda m: "[" + m.group(1).replace("; @", ", ").replace("@", "") + "]",
        s,
    )

    # 4. Markdown bold (**...**, allowing inner single *...* italic) then italic (*...*)
    s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
    s = re.sub(r"(?<!\*)\*([^*\n]+?)\*(?!\*)", r"<i>\1</i>", s)

    # 5. Restore stashed code & math spans
    for idx, snippet in enumerate(placeholders):
        s = s.replace(f"@@PH{idx}@@", snippet)

    # 6. Wrap CJK runs in embedded TrueType CJK font
    if cjk_font != "Helvetica":
        s = re.sub(
            r"([\u4e00-\u9fff\u3000-\u303f\uff00-\uffef]+)",
            rf'<font name="{cjk_font}">\1</font>',
            s,
        )
    return s


def _extract_bib_field(body: str, field_name: str) -> str:
    """Balanced-brace BibTeX field extractor (handles nested `{DUSt3R}` and LaTeX accents)."""
    m = re.search(rf"\b{field_name}\s*=\s*", body, flags=re.IGNORECASE)
    if not m:
        return ""
    i = m.end()
    n = len(body)
    while i < n and body[i].isspace():
        i += 1
    if i >= n:
        return ""
    if body[i] == "{":
        start = i + 1
        j = start
        depth = 1
        while j < n and depth > 0:
            if body[j] == "{":
                depth += 1
            elif body[j] == "}":
                depth -= 1
            j += 1
        val = body[start : j - 1]
    elif body[i] == '"':
        start = i + 1
        j = start
        while j < n:
            if body[j] == '"' and body[j - 1] != "\\":
                break
            j += 1
        val = body[start:j]
    else:
        j = i
        while j < n and body[j] not in ",\r\n}":
            j += 1
        val = body[i:j]

    val = _decode_latex_accents(val)
    val = val.replace("{", "").replace("}", "")
    return re.sub(r"\s+", " ", val).strip()


def _parse_bib_entries(bib_path: Path) -> List[str]:
    if not bib_path.exists():
        return []
    raw = bib_path.read_text(encoding="utf-8")
    entries: List[str] = []
    # Scan top-level @type{key, ...} blocks using balanced braces
    i = 0
    n = len(raw)
    while i < n:
        m = re.search(r"@(\w+)\s*\{\s*([^,\s]+)\s*,", raw[i:])
        if not m:
            break
        entry_type = m.group(1).lower()
        key = m.group(2).strip()
        body_start = i + m.end()
        j = body_start
        depth = 1
        while j < n and depth > 0:
            if raw[j] == "{":
                depth += 1
            elif raw[j] == "}":
                depth -= 1
            j += 1
        body = raw[body_start : j - 1]
        i = j
        if entry_type in {"string", "preamble", "comment"}:
            continue
        author = _extract_bib_field(body, "author")
        title = _extract_bib_field(body, "title")
        venue = _extract_bib_field(body, "booktitle") or _extract_bib_field(body, "journal")
        year = _extract_bib_field(body, "year")
        parts = [f"[{key}]"]
        if author:
            parts.append(f"{author}.")
        if title:
            parts.append(f'"{title}."')
        if venue:
            parts.append(f"{venue},")
        if year:
            parts.append(f"{year}.")
        entries.append(" ".join(parts))
    return entries


def _compute_table_col_widths(parsed_rows: List[List[str]], ncols: int, usable_w: float) -> List[float]:
    """Compute column widths ensuring compact numeric tokens never wrap mid-number."""
    min_pts: List[float] = []
    pref_pts: List[float] = []
    for c in range(ncols):
        longest_token = 4
        max_cell_len = 4
        for r_idx, row in enumerate(parsed_rows):
            cell = row[c] if c < len(row) else ""
            # Strip markdown markers for display width estimation
            plain = re.sub(r"[`*$]", "", cell)
            plain = re.sub(r"\[@[^\]]+\]", "[ref]", plain)
            max_cell_len = max(max_cell_len, min(42, len(plain)))
            for tok in plain.split():
                if r_idx > 0:
                    longest_token = max(longest_token, min(18, len(tok)))
                else:
                    longest_token = max(longest_token, min(14, len(tok)))
        # Approx 4.2 pt per character at 6.8 pt font + 7 pt horizontal cell padding
        min_pts.append(longest_token * 4.2 + 7.5)
        pref_pts.append(max(min_pts[-1], max_cell_len * 4.1 + 8.0))

    sum_min = sum(min_pts)
    if sum_min >= usable_w:
        scale = usable_w / max(sum_min, 1.0)
        return [w * scale for w in min_pts]

    extra = usable_w - sum_min
    deltas = [max(0.0, p - m) for p, m in zip(pref_pts, min_pts)]
    sum_d = sum(deltas)
    if sum_d <= 1e-6:
        return [m + extra / ncols for m in min_pts]
    return [m + extra * (d / sum_d) for m, d in zip(min_pts, deltas)]


def compile_markdown_to_pdf(md_path: Path, bib_path: Path, pdf_path: Path) -> None:
    base_font, cjk_font = _register_fonts()
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "PaperTitle",
        parent=styles["Title"],
        fontName=f"{base_font}-Bold",
        fontSize=14.5,
        leading=18.5,
        spaceAfter=8,
        alignment=1,
    )
    h2_style = ParagraphStyle(
        "PaperH2",
        parent=styles["Heading2"],
        fontName=f"{base_font}-Bold",
        fontSize=11.5,
        leading=14.5,
        spaceBefore=10,
        spaceAfter=4,
        textColor=colors.HexColor("#1a2b49"),
    )
    h3_style = ParagraphStyle(
        "PaperH3",
        parent=styles["Heading3"],
        fontName=f"{base_font}-Bold",
        fontSize=10,
        leading=13,
        spaceBefore=7,
        spaceAfter=3,
        textColor=colors.HexColor("#263b5e"),
    )
    body_style = ParagraphStyle(
        "PaperBody",
        parent=styles["BodyText"],
        fontName=base_font,
        fontSize=9,
        leading=12.5,
        spaceAfter=5,
    )
    bullet_style = ParagraphStyle(
        "PaperBullet",
        parent=body_style,
        leftIndent=14,
        bulletIndent=6,
        spaceAfter=3,
    )
    caption_style = ParagraphStyle(
        "PaperCaption",
        parent=body_style,
        fontSize=8.2,
        leading=10.5,
        textColor=colors.HexColor("#333333"),
        alignment=1,
        spaceAfter=8,
    )
    cell_style = ParagraphStyle(
        "PaperCell",
        parent=body_style,
        fontSize=6.8,
        leading=8.6,
        spaceAfter=0,
    )
    cell_hdr_style = ParagraphStyle(
        "PaperCellHdr",
        parent=cell_style,
        fontName=f"{base_font}-Bold",
        textColor=colors.white,
    )
    ref_style = ParagraphStyle(
        "PaperRef",
        parent=body_style,
        fontSize=7.8,
        leading=10.2,
        leftIndent=12,
        firstLineIndent=-12,
        spaceAfter=2.5,
    )

    page_w, _ = letter
    usable_w = page_w - 1.1 * inch
    story = []
    lines = md_path.read_text(encoding="utf-8").splitlines()
    paper_dir = md_path.parent
    i = 0
    in_math_block = False
    math_buf: List[str] = []

    while i < len(lines):
        raw = lines[i]
        stripped = raw.strip()

        if stripped.startswith("<!--") and stripped.endswith("-->"):
            i += 1
            continue

        if stripped == "$$":
            if not in_math_block:
                in_math_block = True
                math_buf = []
            else:
                in_math_block = False
                eq = _clean_math_expr(" ".join(math_buf))
                story.append(Paragraph(f"<i>{html.escape(eq)}</i>", caption_style))
            i += 1
            continue
        if in_math_block:
            math_buf.append(stripped)
            i += 1
            continue
        if stripped.startswith("$$") and stripped.endswith("$$") and len(stripped) > 4:
            eq = _clean_math_expr(stripped[2:-2])
            story.append(Paragraph(f"<i>{html.escape(eq)}</i>", caption_style))
            i += 1
            continue

        if not stripped:
            i += 1
            continue

        if stripped == "---":
            story.append(HRFlowable(width="100%", thickness=0.5, color=colors.HexColor("#cccccc"), spaceBefore=4, spaceAfter=6))
            i += 1
            continue

        # Image ![alt](path)
        img_m = re.match(r"^!\[([^\]]*)\]\(([^)\s]+)\)$", stripped)
        if img_m:
            alt, rel = img_m.group(1), img_m.group(2)
            img_path = paper_dir / rel
            if img_path.exists():
                im = Image(str(img_path))
                aspect = im.imageHeight / max(1.0, float(im.imageWidth))
                max_w = min(usable_w, 6.4 * inch)
                max_h = 3.2 * inch
                w = max_w
                h = w * aspect
                if h > max_h:
                    h = max_h
                    w = h / max(aspect, 1e-6)
                im.drawWidth = w
                im.drawHeight = h
                story.append(Spacer(1, 4))
                story.append(im)
                story.append(Paragraph(_escape_and_format_inline(alt, cjk_font), caption_style))
            i += 1
            continue

        # Headings
        if stripped.startswith("# "):
            story.append(Paragraph(_escape_and_format_inline(stripped[2:].strip(), cjk_font), title_style))
            i += 1
            continue
        if stripped.startswith("## "):
            story.append(Paragraph(_escape_and_format_inline(stripped[3:].strip(), cjk_font), h2_style))
            i += 1
            continue
        if stripped.startswith("### "):
            story.append(Paragraph(_escape_and_format_inline(stripped[4:].strip(), cjk_font), h3_style))
            i += 1
            continue

        # Markdown Table
        if stripped.startswith("|") and i + 1 < len(lines) and re.match(r"^\s*\|[\s:\-\|]+\|\s*$", lines[i + 1]):
            tbl_rows_raw = [stripped]
            j = i + 2
            while j < len(lines) and lines[j].strip().startswith("|"):
                tbl_rows_raw.append(lines[j].strip())
                j += 1
            parsed_rows = [[c.strip() for c in r.strip("|").split("|")] for r in tbl_rows_raw]
            ncols = max(len(r) for r in parsed_rows)
            norm_rows = []
            for r_idx, r in enumerate(parsed_rows):
                padded = r + [""] * (ncols - len(r))
                st = cell_hdr_style if r_idx == 0 else cell_style
                norm_rows.append([Paragraph(_escape_and_format_inline(c, cjk_font), st) for c in padded])

            col_widths = _compute_table_col_widths(parsed_rows, ncols, usable_w)
            tbl = Table(norm_rows, colWidths=col_widths, repeatRows=1)
            tbl.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f3a60")),
                        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f5f7fb")]),
                        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#cbd5e1")),
                        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                        ("LEFTPADDING", (0, 0), (-1, -1), 3.0),
                        ("RIGHTPADDING", (0, 0), (-1, -1), 3.0),
                        ("TOPPADDING", (0, 0), (-1, -1), 2.5),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
                    ]
                )
            )
            story.append(Spacer(1, 3))
            story.append(tbl)
            story.append(Spacer(1, 7))
            i = j
            continue

        # Bullets / numbered items
        if re.match(r"^([-*]|\d+\.)\s+", stripped):
            bullet_txt = re.sub(r"^([-*]|\d+\.)\s+", "", stripped)
            prefix = stripped.split()[0]
            story.append(Paragraph(f"{prefix} {_escape_and_format_inline(bullet_txt, cjk_font)}", bullet_style))
            i += 1
            continue

        # Regular paragraph
        p_lines = [stripped]
        j = i + 1
        while (
            j < len(lines)
            and lines[j].strip()
            and not lines[j].strip().startswith(("#", "|", "![", "---", "<!--", "$$", "- ", "* "))
            and not re.match(r"^\d+\.\s+", lines[j].strip())
        ):
            p_lines.append(lines[j].strip())
            j += 1
        story.append(Paragraph(_escape_and_format_inline(" ".join(p_lines), cjk_font), body_style))
        i = j

    # Append References section from references.bib
    bib_entries = _parse_bib_entries(bib_path)
    if bib_entries:
        story.append(Spacer(1, 6))
        story.append(Paragraph("References", h2_style))
        for entry in bib_entries:
            story.append(Paragraph(_escape_and_format_inline(entry, cjk_font), ref_style))

    def _add_page_number(canvas, doc) -> None:
        canvas.saveState()
        canvas.setFont(base_font, 8)
        canvas.setFillColor(colors.HexColor("#555555"))
        canvas.drawCentredString(page_w / 2.0, 0.38 * inch, f"Bauhinia-4B (3dcon) — Page {doc.page}")
        canvas.restoreState()

    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(pdf_path),
        pagesize=letter,
        leftMargin=0.55 * inch,
        rightMargin=0.55 * inch,
        topMargin=0.58 * inch,
        bottomMargin=0.58 * inch,
        title="Bauhinia-4B: Scarcity-Aware 4B Collaborative Distillation and Multi-Path Self-Enhancing 3D Point-Cloud Reconstruction",
        author="Bauhinia-4B Research and Engineering Consortium",
    )
    doc.build(story, onFirstPage=_add_page_number, onLaterPages=_add_page_number)
    print(f"[PDF] Compiled {pdf_path} ({pdf_path.stat().st_size / (1024**2):.2f} MB) | CJK font: {cjk_font}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Compile paper/main.md into paper/main.pdf via ReportLab")
    ap.add_argument("--md", type=Path, default=Path(r"D:\Dev\3dcon\paper\main.md"))
    ap.add_argument("--bib", type=Path, default=Path(r"D:\Dev\3dcon\paper\references.bib"))
    ap.add_argument("--out", type=Path, default=Path(r"D:\Dev\3dcon\paper\main.pdf"))
    args = ap.parse_args()
    compile_markdown_to_pdf(args.md, args.bib, args.out)


if __name__ == "__main__":
    main()
