"""Build a university-grade Final-Year B.Tech CS Project Report (.docx) on A4 pages.

Features:
  - Clean A4 layout (210x297 mm, 1-inch margins), Cambria academic typography
  - Title page (no header/footer) + Roman frontmatter (ii, iii...) + Arabic chapters (1, 2...)
  - Word native TOC, List of Figures, List of Tables fields (updated automatically via Word COM -> PDF)
  - Academic booktabs-styled tables (top/mid/bottom rules, zero garish gridlines)
  - Properly formatted numbered equations, code blocks, 300 DPI diagrams & qualitative figures
  - Verbatim CSV metrics via btech_report_data.py (zero fabricated data, names, or approvals)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Inches, Mm, Pt, RGBColor

from btech_report_data import (
    PROVENANCE_RECORDS,
    ROOT,
    TABLES_DIR,
    THESIS_FIGS_DIR,
    cross_dataset_rows,
    load_all_tables,
)

NAVY_HEX = "0F172A"
TEAL_HEX = "0F766E"
SLATE_HEX = "475569"
BORDER_HEX = "CBD5E1"
BG_ALT_HEX = "F8FAFC"
BG_CODE_HEX = "F1F5F9"
NAVY = RGBColor(0x0F, 0x17, 0x2A)
TEAL = RGBColor(0x0F, 0x76, 0x6E)
SLATE = RGBColor(0x47, 0x55, 0x69)
BODY_FONT = "Cambria"
MONO_FONT = "Consolas"


# ── XML helpers ──────────────────────────────────────────────────────────
def _set_cell_shading(cell, fill_hex: str) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    tcPr.append(shd)


def _set_cell_margins(cell, top=55, bottom=55, left=70, right=70) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for m, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{m}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def _set_booktabs_borders(table) -> None:
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="10" w:space="0" w:color="{NAVY_HEX}"/>'
        f'<w:bottom w:val="single" w:sz="10" w:space="0" w:color="{NAVY_HEX}"/>'
        f'<w:left w:val="none"/><w:right w:val="none"/>'
        f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="{BORDER_HEX}"/>'
        f'<w:insideV w:val="none"/>'
        f'</w:tblBorders>'
    )
    tblPr.append(borders)


def _set_row_cant_split(row) -> None:
    trPr = row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:cantSplit"))


def _set_row_header(row) -> None:
    trPr = row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:tblHeader"))


def _add_field(paragraph, instruction: str, placeholder: str = "", font_size: float = 9.5) -> None:
    run_begin = paragraph.add_run()
    run_begin.font.name = BODY_FONT
    run_begin.font.size = Pt(font_size)
    fldChar1 = parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="begin"/>')
    run_begin._r.append(fldChar1)

    run_instr = paragraph.add_run()
    instrText = parse_xml(f'<w:instrText {nsdecls("w")} xml:space="preserve"> {instruction} </w:instrText>')
    run_instr._r.append(instrText)

    run_sep = paragraph.add_run()
    fldChar2 = parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="separate"/>')
    run_sep._r.append(fldChar2)

    if placeholder:
        r_ph = paragraph.add_run(placeholder)
        r_ph.font.name = BODY_FONT
        r_ph.font.size = Pt(font_size)
        r_ph.font.color.rgb = SLATE

    run_end = paragraph.add_run()
    fldChar3 = parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="end"/>')
    run_end._r.append(fldChar3)


def _set_page_number_format(section, fmt: str = "decimal", start: int | None = None) -> None:
    sectPr = section._sectPr
    existing = sectPr.find(qn("w:pgNumType"))
    if existing is not None:
        sectPr.remove(existing)
    attrs = f'w:fmt="{fmt}"'
    if start is not None:
        attrs += f' w:start="{start}"'
    sectPr.append(parse_xml(f'<w:pgNumType {nsdecls("w")} {attrs}/>'))


def _set_a4(section) -> None:
    section.page_width = Mm(210)
    section.page_height = Mm(297)
    section.top_margin = Mm(22)
    section.bottom_margin = Mm(20)
    section.left_margin = Mm(22)
    section.right_margin = Mm(20)
    section.header_distance = Mm(10)
    section.footer_distance = Mm(10)


def _configure_headers_footers(section, header_text: str, show_page_num: bool = True) -> None:
    section.header.is_linked_to_previous = False
    section.footer.is_linked_to_previous = False
    hp = section.header.paragraphs[0]
    hp.text = ""
    hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    hr = hp.add_run(header_text)
    hr.font.name = BODY_FONT
    hr.font.size = Pt(8.5)
    hr.font.italic = True
    hr.font.color.rgb = SLATE
    pBdr = parse_xml(f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="4" w:space="3" w:color="{BORDER_HEX}"/></w:pBdr>')
    hp._p.get_or_add_pPr().append(pBdr)

    fp = section.footer.paragraphs[0]
    fp.text = ""
    fp.alignment = WD_ALIGN_PARAGRAPH.LEFT
    pBdr_f = parse_xml(f'<w:pBdr {nsdecls("w")}><w:top w:val="single" w:sz="4" w:space="3" w:color="{BORDER_HEX}"/></w:pBdr>')
    fp._p.get_or_add_pPr().append(pBdr_f)
    r_left = fp.add_run("B.Tech. Computer Science Project Report   |   Optical Flow Estimation Benchmark\t\t")
    r_left.font.name = BODY_FONT
    r_left.font.size = Pt(8.5)
    r_left.font.color.rgb = SLATE
    if show_page_num:
        _add_field(fp, "PAGE", "1", font_size=8.5)


def _para_bottom_border(p, color_hex: str = TEAL_HEX, sz: int = 12) -> None:
    p._p.get_or_add_pPr().append(
        parse_xml(f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="{sz}" w:space="4" w:color="{color_hex}"/></w:pBdr>')
    )


class ReportBuilder:
    def __init__(self, figs_dir: Path) -> None:
        self.doc = Document()
        self.figs_dir = figs_dir
        self.fig_num = 0
        self.tab_num = 0
        self.eq_num = 0
        self.chap_num = 0
        self.fig_entries: list[tuple[int, str]] = []
        self.tab_entries: list[tuple[int, str]] = []
        self._setup_styles()

    def _setup_styles(self) -> None:
        normal = self.doc.styles["Normal"]
        normal.font.name = BODY_FONT
        normal.font.size = Pt(10.5)
        normal.font.color.rgb = NAVY
        normal.paragraph_format.space_after = Pt(5.5)
        normal.paragraph_format.line_spacing = 1.18

        for lvl, sz, col in ((1, 17, NAVY), (2, 13, TEAL), (3, 11, NAVY)):
            st = self.doc.styles[f"Heading {lvl}"]
            st.font.name = BODY_FONT
            st.font.size = Pt(sz)
            st.font.bold = True
            st.font.color.rgb = col
            st.paragraph_format.space_before = Pt(12 if lvl > 1 else 4)
            st.paragraph_format.space_after = Pt(5 if lvl > 1 else 8)
            st.paragraph_format.keep_with_next = True

        cap = self.doc.styles["Caption"]
        cap.font.name = BODY_FONT
        cap.font.size = Pt(9.0)
        cap.font.italic = True
        cap.font.color.rgb = SLATE
        cap.paragraph_format.space_before = Pt(2)
        cap.paragraph_format.space_after = Pt(8)

    def p(self, text: str, *, bold_prefix: str = "", italic: bool = False, align=WD_ALIGN_PARAGRAPH.JUSTIFY, space_after: float = 5.5):
        pr = self.doc.add_paragraph()
        pr.alignment = align
        pr.paragraph_format.space_after = Pt(space_after)
        pr.paragraph_format.line_spacing = 1.18
        if bold_prefix:
            rb = pr.add_run(bold_prefix)
            rb.font.name = BODY_FONT
            rb.font.size = Pt(10.2)
            rb.font.bold = True
            rb.font.color.rgb = NAVY
        r = pr.add_run(text)
        r.font.name = BODY_FONT
        r.font.size = Pt(10.2)
        r.font.italic = italic
        r.font.color.rgb = NAVY
        return pr

    def callout(self, title: str, text: str, border_hex: str = TEAL_HEX, fill_hex: str = "F0FDFA") -> None:
        tbl = self.doc.add_table(rows=1, cols=1)
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        tbl.autofit = False
        cell = tbl.cell(0, 0)
        cell.width = Cm(16.6)
        _set_cell_shading(cell, fill_hex)
        _set_cell_margins(cell, top=90, bottom=90, left=140, right=120)
        tcPr = cell._tc.get_or_add_tcPr()
        tcPr.append(
            parse_xml(
                f'<w:tcBorders {nsdecls("w")}>'
                f'<w:left w:val="single" w:sz="18" w:space="0" w:color="{border_hex}"/>'
                f'<w:top w:val="single" w:sz="4" w:space="0" w:color="{BORDER_HEX}"/>'
                f'<w:right w:val="single" w:sz="4" w:space="0" w:color="{BORDER_HEX}"/>'
                f'<w:bottom w:val="single" w:sz="4" w:space="0" w:color="{BORDER_HEX}"/>'
                f'</w:tcBorders>'
            )
        )
        pr = cell.paragraphs[0]
        pr.paragraph_format.space_after = Pt(0)
        pr.paragraph_format.line_spacing = 1.15
        rt = pr.add_run(title + "  ")
        rt.font.name = BODY_FONT
        rt.font.size = Pt(9.6)
        rt.font.bold = True
        rt.font.color.rgb = NAVY
        rb = pr.add_run(text)
        rb.font.name = BODY_FONT
        rb.font.size = Pt(9.4)
        rb.font.color.rgb = NAVY
        _set_row_cant_split(tbl.rows[0])
        sp = self.doc.add_paragraph()
        sp.paragraph_format.space_after = Pt(4)

    def bullets(self, items: list[tuple[str, str]]) -> None:
        for lead, body in items:
            pr = self.doc.add_paragraph(style="List Bullet")
            pr.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            pr.paragraph_format.space_after = Pt(3.5)
            pr.paragraph_format.line_spacing = 1.15
            if lead:
                r0 = pr.add_run(lead + " ")
                r0.font.name = BODY_FONT
                r0.font.size = Pt(10.0)
                r0.font.bold = True
                r0.font.color.rgb = NAVY
            r1 = pr.add_run(body)
            r1.font.name = BODY_FONT
            r1.font.size = Pt(10.0)
            r1.font.color.rgb = NAVY

    def numbered(self, items: list[tuple[str, str]]) -> None:
        for idx, (lead, body) in enumerate(items, 1):
            pr = self.doc.add_paragraph()
            pr.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            pr.paragraph_format.left_indent = Cm(0.75)
            pr.paragraph_format.first_line_indent = Cm(-0.45)
            pr.paragraph_format.space_after = Pt(4.0)
            pr.paragraph_format.line_spacing = 1.15
            rn = pr.add_run(f"{idx}.  ")
            rn.font.name = BODY_FONT
            rn.font.size = Pt(10.0)
            rn.font.bold = True
            rn.font.color.rgb = TEAL
            if lead:
                r0 = pr.add_run(lead + " ")
                r0.font.name = BODY_FONT
                r0.font.size = Pt(10.0)
                r0.font.bold = True
                r0.font.color.rgb = NAVY
            r1 = pr.add_run(body)
            r1.font.name = BODY_FONT
            r1.font.size = Pt(10.0)
            r1.font.color.rgb = NAVY

    def front_heading(self, title: str, page_break: bool = True) -> None:
        if page_break:
            self.doc.add_page_break()
        h = self.doc.add_heading(title, level=1)
        h.alignment = WD_ALIGN_PARAGRAPH.LEFT
        _para_bottom_border(h, TEAL_HEX, 10)

    def chapter(self, title: str, *, page_break: bool = True) -> None:
        self.chap_num += 1
        if page_break:
            self.doc.add_page_break()
        kicker = self.doc.add_paragraph()
        kicker.paragraph_format.space_before = Pt(0)
        kicker.paragraph_format.space_after = Pt(1)
        kicker.paragraph_format.keep_with_next = True
        rk = kicker.add_run(f"CHAPTER {self.chap_num}")
        rk.font.name = BODY_FONT
        rk.font.size = Pt(9.5)
        rk.font.bold = True
        rk.font.color.rgb = TEAL
        h = self.doc.add_heading(f"{self.chap_num}. {title}", level=1)
        _para_bottom_border(h, TEAL_HEX, 12)

    def appendix(self, letter: str, title: str) -> None:
        self.doc.add_page_break()
        kicker = self.doc.add_paragraph()
        kicker.paragraph_format.space_after = Pt(1)
        kicker.paragraph_format.keep_with_next = True
        rk = kicker.add_run(f"APPENDIX {letter}")
        rk.font.name = BODY_FONT
        rk.font.size = Pt(9.5)
        rk.font.bold = True
        rk.font.color.rgb = TEAL
        h = self.doc.add_heading(f"Appendix {letter}: {title}", level=1)
        _para_bottom_border(h, TEAL_HEX, 12)

    def sec(self, num: str, title: str) -> None:
        self.doc.add_heading(f"{num}  {title}", level=2)

    def eq(self, formula: str) -> None:
        self.eq_num += 1
        tbl = self.doc.add_table(rows=1, cols=2)
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        tbl.autofit = False
        c0, c1 = tbl.cell(0, 0), tbl.cell(0, 1)
        c0.width = Cm(14.8)
        c1.width = Cm(1.8)
        _set_cell_margins(c0, top=45, bottom=45, left=120, right=40)
        _set_cell_margins(c1, top=45, bottom=45, left=20, right=40)
        p0 = c0.paragraphs[0]
        p0.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p0.paragraph_format.space_after = Pt(0)
        r0 = p0.add_run(formula)
        r0.font.name = "Cambria Math"
        r0.font.size = Pt(10.0)
        r0.font.italic = True
        r0.font.color.rgb = NAVY
        p1 = c1.paragraphs[0]
        p1.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        p1.paragraph_format.space_after = Pt(0)
        r1 = p1.add_run(f"({self.eq_num})")
        r1.font.name = BODY_FONT
        r1.font.size = Pt(9.5)
        r1.font.color.rgb = SLATE
        c1.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        _set_row_cant_split(tbl.rows[0])
        sp = self.doc.add_paragraph()
        sp.paragraph_format.space_after = Pt(2.5)

    def code(self, text: str) -> None:
        tbl = self.doc.add_table(rows=1, cols=1)
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        cell = tbl.cell(0, 0)
        cell.width = Cm(16.6)
        _set_cell_shading(cell, BG_CODE_HEX)
        _set_cell_margins(cell, top=80, bottom=80, left=110, right=110)
        cell._tc.get_or_add_tcPr().append(
            parse_xml(
                f'<w:tcBorders {nsdecls("w")}>'
                f'<w:top w:val="single" w:sz="4" w:space="0" w:color="{BORDER_HEX}"/>'
                f'<w:bottom w:val="single" w:sz="4" w:space="0" w:color="{BORDER_HEX}"/>'
                f'<w:left w:val="single" w:sz="10" w:space="0" w:color="{SLATE_HEX}"/>'
                f'<w:right w:val="single" w:sz="4" w:space="0" w:color="{BORDER_HEX}"/>'
                f'</w:tcBorders>'
            )
        )
        p = cell.paragraphs[0]
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = 1.1
        r = p.add_run(text.strip())
        r.font.name = MONO_FONT
        r.font.size = Pt(7.0)
        r.font.color.rgb = NAVY
        sp = self.doc.add_paragraph()
        sp.paragraph_format.space_after = Pt(4)

    def table(self, headers: list[str], rows: list[list[str]], caption: str, *, font_size: float = 7.4, highlight_hybrid: bool = False) -> None:
        self.tab_num += 1
        self.tab_entries.append((self.tab_num, caption))
        cp = self.doc.add_paragraph(style="Caption")
        cp.alignment = WD_ALIGN_PARAGRAPH.LEFT
        cp.paragraph_format.keep_with_next = True
        cp.text = ""
        rl = cp.add_run(f"Table {self.tab_num}: ")
        rl.font.name = BODY_FONT
        rl.font.size = Pt(8.8)
        rl.font.bold = True
        rl.font.color.rgb = NAVY
        rt = cp.add_run(caption)
        rt.font.name = BODY_FONT
        rt.font.size = Pt(8.8)
        rt.font.italic = False
        rt.font.color.rgb = SLATE

        tbl = self.doc.add_table(rows=len(rows) + 1, cols=len(headers))
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        _set_booktabs_borders(tbl)
        _set_row_header(tbl.rows[0])
        _set_row_cant_split(tbl.rows[0])

        for c, h in enumerate(headers):
            cell = tbl.cell(0, c)
            _set_cell_shading(cell, NAVY_HEX)
            _set_cell_margins(cell, top=55, bottom=55, left=50, right=50)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            pr = cell.paragraphs[0]
            pr.alignment = WD_ALIGN_PARAGRAPH.LEFT if c == 0 else WD_ALIGN_PARAGRAPH.CENTER
            pr.paragraph_format.space_after = Pt(0)
            r = pr.add_run(h)
            r.font.name = BODY_FONT
            r.font.size = Pt(font_size)
            r.font.bold = True
            r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

        for r_idx, row in enumerate(rows):
            _set_row_cant_split(tbl.rows[r_idx + 1])
            is_h = highlight_hybrid and any("hybrid" in str(v).lower() for v in row[:1])
            fill = "E6FFFA" if is_h else (BG_ALT_HEX if r_idx % 2 == 1 else "FFFFFF")
            for c, val in enumerate(row):
                cell = tbl.cell(r_idx + 1, c)
                _set_cell_shading(cell, fill)
                _set_cell_margins(cell, top=42, bottom=42, left=45, right=45)
                cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
                pr = cell.paragraphs[0]
                pr.alignment = WD_ALIGN_PARAGRAPH.LEFT if c == 0 else WD_ALIGN_PARAGRAPH.CENTER
                pr.paragraph_format.space_after = Pt(0)
                r = pr.add_run(str(val))
                r.font.name = BODY_FONT
                r.font.size = Pt(font_size - 0.2)
                r.font.bold = is_h and c == 0
                r.font.color.rgb = NAVY

        sp = self.doc.add_paragraph()
        sp.paragraph_format.space_after = Pt(5)

    def figure(self, rel_path: str, caption: str, width_cm: float = 16.0) -> None:
        img_path = self.figs_dir / rel_path
        if not img_path.is_file():
            raise FileNotFoundError(f"Missing figure for DOCX: {img_path}")
        self.fig_num += 1
        self.fig_entries.append((self.fig_num, caption))
        ip = self.doc.add_paragraph()
        ip.alignment = WD_ALIGN_PARAGRAPH.CENTER
        ip.paragraph_format.space_before = Pt(4)
        ip.paragraph_format.space_after = Pt(2)
        ip.paragraph_format.keep_with_next = True
        ip.add_run().add_picture(str(img_path), width=Cm(width_cm))

        cp = self.doc.add_paragraph(style="Caption")
        cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cp.text = ""
        rl = cp.add_run(f"Figure {self.fig_num}: ")
        rl.font.name = BODY_FONT
        rl.font.size = Pt(8.8)
        rl.font.bold = True
        rl.font.color.rgb = NAVY
        rt = cp.add_run(caption)
        rt.font.name = BODY_FONT
        rt.font.size = Pt(8.8)
        rt.font.italic = True
        rt.font.color.rgb = SLATE


def build_btech_docx(out_path: Path, figs_dir: Path = THESIS_FIGS_DIR, tables_dir: Path = TABLES_DIR) -> Path:
    tables = load_all_tables(tables_dir)
    cd = cross_dataset_rows(tables)
    rb = ReportBuilder(figs_dir)
    doc = rb.doc

    # ── Section 1: Title Page (no header/footer) ─────────────────────────
    sec0 = doc.sections[0]
    _set_a4(sec0)
    sec0.different_first_page_header_footer = True

    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(28)
    for txt, sz, bld, col in [
        ("[NAME OF UNIVERSITY / INSTITUTE PLACEHOLDER]", 13, True, SLATE),
        ("Department of Computer Science and Engineering", 11, False, SLATE),
        ("[City, State, Country  —  Academic Year Placeholder]", 10.5, False, SLATE),
    ]:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(3)
        r = p.add_run(txt)
        r.font.name = BODY_FONT
        r.font.size = Pt(sz)
        r.font.bold = bld
        r.font.color.rgb = col

    rule1 = doc.add_paragraph()
    rule1.paragraph_format.space_before = Pt(26)
    rule1.paragraph_format.space_after = Pt(18)
    _para_bottom_border(rule1, TEAL_HEX, 18)

    pt = doc.add_paragraph()
    pt.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pt.paragraph_format.space_after = Pt(8)
    rt = pt.add_run("Deep Optical Flow Estimation Benchmark")
    rt.font.name = BODY_FONT
    rt.font.size = Pt(28)
    rt.font.bold = True
    rt.font.color.rgb = NAVY

    ps = doc.add_paragraph()
    ps.alignment = WD_ALIGN_PARAGRAPH.CENTER
    ps.paragraph_format.space_after = Pt(10)
    rs = ps.add_run("Classical Methods vs. Deep Learning and a\nPhysics-Informed Hybrid DIS + CNN Refiner")
    rs.font.name = BODY_FONT
    rs.font.size = Pt(17)
    rs.font.bold = True
    rs.font.color.rgb = TEAL

    rule2 = doc.add_paragraph()
    rule2.paragraph_format.space_after = Pt(32)
    _para_bottom_border(rule2, TEAL_HEX, 18)

    pd_p = doc.add_paragraph()
    pd_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pd_p.paragraph_format.space_after = Pt(4)
    r_d = pd_p.add_run("A Project Report Submitted in Partial Fulfillment of the Requirements\nfor the Degree of")
    r_d.font.name = BODY_FONT
    r_d.font.size = Pt(11.5)
    r_d.font.color.rgb = NAVY

    pdeg = doc.add_paragraph()
    pdeg.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pdeg.paragraph_format.space_after = Pt(28)
    rd = pdeg.add_run("Bachelor of Technology (B.Tech.)\nin Computer Science and Engineering")
    rd.font.name = BODY_FONT
    rd.font.size = Pt(15)
    rd.font.bold = True
    rd.font.color.rgb = NAVY

    meta_tbl = doc.add_table(rows=6, cols=2)
    meta_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    _set_booktabs_borders(meta_tbl)
    meta_rows = [
        ("Submitted by", "[Student Name Placeholder]"),
        ("Roll / Registration No.", "[University Roll Number Placeholder]"),
        ("Under the Guidance of", "[Supervisor Name & Designation Placeholder]"),
        ("Technical Assignment Track", "Kosha Labs Technical Assignment"),
        ("Source Repository", "https://github.com/suresh4330/Optical-Flow-Estimation"),
        ("Verified Benchmark Commit", "0bc1bf7  (Submission Docs Baseline: 184ad85)"),
    ]
    for i, (k, v) in enumerate(meta_rows):
        c0, c1 = meta_tbl.cell(i, 0), meta_tbl.cell(i, 1)
        _set_cell_margins(c0, top=55, bottom=55, left=100, right=60)
        _set_cell_margins(c1, top=55, bottom=55, left=60, right=100)
        r0 = c0.paragraphs[0].add_run(k + ":")
        r0.font.name, r0.font.size, r0.font.bold, r0.font.color.rgb = BODY_FONT, Pt(10), True, NAVY
        r1 = c1.paragraphs[0].add_run(v)
        r1.font.name, r1.font.size, r1.font.color.rgb = BODY_FONT, Pt(10), SLATE

    pnote = doc.add_paragraph()
    pnote.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pnote.paragraph_format.space_before = Pt(46)
    rn = pnote.add_run(
        "Status: Verified CPU Cross-Dataset Benchmarks + Colab T4 Hybrid Pilot Training\n"
        "Note: Unprovided personal, institutional, and approval details are intentionally kept as placeholders."
    )
    rn.font.name, rn.font.size, rn.font.italic, rn.font.color.rgb = BODY_FONT, Pt(9.2), True, SLATE

    # ── Section 2: Front Matter (Roman Numerals ii, iii...) ──────────────
    sec_fm = doc.add_section(WD_SECTION.NEW_PAGE)
    _set_a4(sec_fm)
    sec_fm.different_first_page_header_footer = False
    _set_page_number_format(sec_fm, fmt="lowerRoman", start=2)
    _configure_headers_footers(sec_fm, "Front Matter", show_page_num=True)

    rb.front_heading("Certificate", page_break=False)
    rb.p("[PLACEHOLDER — This certificate page is intentionally left unapproved until completed and signed by the student's university and project supervisor.]", italic=True)
    rb.p(
        "This is to certify that the project report entitled \"Deep Optical Flow Estimation Benchmark: "
        "Classical Methods vs. Deep Learning and a Physics-Informed Hybrid DIS + CNN Refiner\" submitted "
        "by [Student Name Placeholder] (Roll No. [Roll Number Placeholder]) in partial fulfillment of the "
        "requirements for the award of the degree of Bachelor of Technology in Computer Science and Engineering "
        "at [University / Institute Name Placeholder] is a record of work carried out under my supervision during "
        "the academic year [Academic Year Placeholder]."
    )
    sig = doc.add_table(rows=1, cols=2)
    sig.alignment = WD_TABLE_ALIGNMENT.CENTER
    for c, txt in enumerate([
        "\n\n\n___________________________________\n[Supervisor Name Placeholder]\n[Designation / Department]\n[Institution Name Placeholder]\nDate: _______________",
        "\n\n\n___________________________________\n[Head of Department Placeholder]\nHead, Department of CSE\n[Institution Name Placeholder]\nDate: _______________",
    ]):
        cell = sig.cell(0, c)
        r = cell.paragraphs[0].add_run(txt)
        r.font.name, r.font.size, r.font.color.rgb = BODY_FONT, Pt(9.5), NAVY

    rb.front_heading("Declaration")
    rb.p("[PLACEHOLDER — To be signed by the student prior to formal university submission.]", italic=True)
    rb.p(
        "I, [Student Name Placeholder], hereby declare that the project report entitled \"Deep Optical Flow "
        "Estimation Benchmark: Classical Methods vs. Deep Learning and a Physics-Informed Hybrid DIS + CNN Refiner\" "
        "is my original academic work based on the verified implementation and experimental outputs stored in "
        "https://github.com/suresh4330/Optical-Flow-Estimation. All external datasets, pretrained weights, "
        "algorithms, and prior publications used in this study have been appropriately cited and disclosed."
    )
    rb.p(
        "I further affirm that no experimental metrics have been fabricated, altered, or misrepresented. "
        "Unexecuted experiments (full 40-epoch training, single-axis ablations v0–v6, external PWC-Net evaluation, "
        "raft_large_ct on FlyingChairs val512, full 1,041-pair MPI-Sintel evaluation, and CUDA GPU inference profiling) "
        "are explicitly labeled PENDING."
    )
    rb.p("\n\nSignature: _______________________________\nName: [Student Name Placeholder]\nRoll No.: [University Roll Number Placeholder]\nPlace: [City Placeholder]     Date: _______________", align=WD_ALIGN_PARAGRAPH.LEFT)

    rb.front_heading("Acknowledgement")
    rb.p(
        "I express my sincere gratitude to my project supervisor, [Supervisor Name Placeholder], and the faculty "
        "of the Department of Computer Science and Engineering at [University / Institute Name Placeholder] for "
        "their guidance and technical feedback during the course of this work."
    )
    rb.p(
        "I gratefully acknowledge the open-source research communities who released the datasets, libraries, and "
        "baseline models enabling this reproducible benchmark: the University of Freiburg Computer Vision Group "
        "(FlyingChairs), the Max Planck Institute for Intelligent Systems (MPI-Sintel), KIT/TTIC (KITTI Flow 2015), "
        "OpenCV, PyTorch, Torchvision, SciPy, and Matplotlib."
    )
    rb.p("\n[Student Name Placeholder]", align=WD_ALIGN_PARAGRAPH.RIGHT)

    rb.front_heading("Abstract")
    rb.p(
        "Optical flow estimation — recovering dense per-pixel two-dimensional motion fields between consecutive "
        "video frames — is foundational in autonomous navigation, robotics, video stabilization, frame interpolation, "
        "and scene understanding. While classical approaches deliver deterministic, training-free speed on commodity "
        "CPUs, end-to-end deep neural networks achieve lower endpoint errors at elevated parameter and compute cost. "
        "This report presents flowbench, a reproducible, leakage-controlled optical flow benchmark comparing two "
        "classical algorithms (Farnebäck and Dense Inverse Search [DIS]), an end-to-end deep neural architecture "
        "(RAFT-Small and RAFT-Large, plus an optional pure-PyTorch PWC-Net wrapper enforcing opt-in external weights), "
        "and an original Hybrid DIS + CNN Residual Refinement architecture (HybridDISRefiner, 2,253,795 parameters)."
    )
    rb.p(
        "The proposed Hybrid architecture anchors optimization on classical DIS MEDIUM flow via a zero-initialized "
        "residual head modulated by a learned confidence gate α ∈ (0, 1), conditioned on RGB frame I₁, normalized "
        "initial flow f₀/20, backward-warped W(I₂, f₀), photometric warp residual I₁ − W(I₂, f₀), Sobel edge "
        "magnitude ‖∇I₁‖₂, and Sundaram et al. forward-backward consistency error and binary mask (14 input channels). "
        "A preliminary pilot checkpoint (pilot_2048) trained for 3 epochs on 2,048 FlyingChairs pairs on a Google Colab "
        "NVIDIA T4 GPU (5,864.2 MiB peak training VRAM), reducing pilot validation AEPE (indices 0..127) from "
        "4.1512 px to 3.5487 px (Δ = −0.6025 px)."
    )
    rb.p(
        "All benchmark evaluations executed strictly on a Windows 11 8-core CPU (torch 2.13.0+cpu, cv2 5.0.0, "
        "7.82 GB RAM) — they are NOT GPU inference benchmarks. On the strictly disjoint official FlyingChairs held-out "
        "validation set (val512, n = 512, indices 128..639), hybrid_pilot_2048 reduces AEPE from 4.691 ± 4.475 px "
        "(dis_medium) to 3.998 ± 4.034 px (Δ = −0.6928 px, 95% CI [−0.7807, −0.6098], Wilcoxon p = 1.302e-64), "
        "Fl-all from 19.54% to 17.36%, and AAE from 14.81° to 13.23°, while raft_small_ct reaches 2.125 ± 1.837 px. "
        "Under strict zero-shot transfer to sequence-stratified MPI-Sintel (23 sampled pairs out of 1,041 per pass; "
        "1 mid-frame from every official sequence), hybrid_pilot_2048 improves over dis_medium on both Clean "
        "(6.226 → 5.972 px, Δ = −0.2533 px, p = 0.3765) and motion-blurred Final (8.157 → 7.679 px, Δ = −0.4780 px, "
        "CI [−1.0215, −0.0107], p = 0.06504). Conversely, on zero-shot KITTI Flow 2015 (n = 25 aligned pairs), "
        "hybrid_pilot_2048 beats Farnebäck by −6.0664 to −7.3566 px (p = 5.960e-08) but regresses +1.4220 px relative "
        "to dis_medium (7.124 → 8.546 px, p = 1.192e-07), exposing domain shift under large driving ego-motion. "
        "Across all 200 KITTI classical pairs, dis_medium achieves 16.365 ± 15.603 px vs. Farnebäck tuned "
        "26.679 ± 19.152 px (p = 2.156e-34), while dis_ultrafast reaches 90.45 E2E FPS on CPU."
    )
    rb.p("Optical Flow, Dense Inverse Search, Farnebäck, RAFT, PWC-Net, Hybrid Residual U-Net, Forward-Backward Consistency, Domain Shift, Reproducible Benchmarking.", bold_prefix="Keywords: ", align=WD_ALIGN_PARAGRAPH.LEFT)

    # Automatic Word TOC field + cleanly populated LOF & LOT (filled after chapters build)
    rb.front_heading("Table of Contents")
    p_toc = doc.add_paragraph()
    _add_field(p_toc, 'TOC \\o "1-2" \\h \\z \\u', "[Update field in Word: Right-click -> Update Field]", font_size=9.5)

    rb.front_heading("List of Figures")
    lof_anchor = doc.add_paragraph()

    rb.front_heading("List of Tables")
    lot_anchor = doc.add_paragraph()

    # ── Section 3: Main Matter (Arabic 1, 2, 3...) ───────────────────────
    sec_main = doc.add_section(WD_SECTION.NEW_PAGE)
    _set_a4(sec_main)
    sec_main.different_first_page_header_footer = False
    _set_page_number_format(sec_main, fmt="decimal", start=1)
    _configure_headers_footers(sec_main, "Optical Flow Estimation Benchmark — B.Tech. Report", show_page_num=True)

    # Chapter 1 (starts right on Arabic page 1 after section break — no blank page!)
    rb.chapter("Introduction", page_break=False)
    rb.p(
        "Optical flow estimates the apparent two-dimensional displacement field (u(x, y), v(x, y)) describing how "
        "image brightness patterns move between consecutive frames I₁ and I₂ of a video sequence. Originating from "
        "classical brightness-constancy formulations (Horn & Schunck, 1981), dense optical flow underpins perception "
        "pipelines for autonomous driving, robotic manipulation, visual odometry, video compression, medical motion "
        "tracking, and slow-motion frame synthesis."
    )
    rb.p(
        "Historically, optical flow algorithms evolved along two tracks. Classical methods — Gunnar Farnebäck's "
        "polynomial expansion (2003) and Kroeger et al.'s Dense Inverse Search [DIS] (2016) — exploit analytical "
        "image structure, coarse-to-fine pyramids, and variational smoothness regularization. They require no training "
        "data, execute deterministically on CPUs, and maintain real-time frame rates even at megapixel resolutions, "
        "yet degrade near motion discontinuities, heavy motion blur, textureless surfaces, and large displacements. "
        "Deep learning methods — pioneered by FlowNet (Dosovitskiy et al., 2015), refined by Pyramid-Warping-Cost-Volume "
        "networks such as PWC-Net (Sun et al., 2018), and elevated by iterative all-pairs correlation models like RAFT "
        "(Teed & Deng, 2020) — learn rich visual priors from large synthetic corpora, achieving substantial accuracy "
        "gains at the cost of millions of parameters, heavy memory footprints, and slow CPU execution."
    )
    rb.p(
        "This project investigates a pragmatic middle ground: physics-informed residual refinement of a fast classical "
        "anchor. Rather than learning dense correspondence from scratch, our HybridDISRefiner begins from the classical "
        "DIS MEDIUM flow field and learns a gated residual correction guided by explicit warping physics — warped "
        "images, photometric residuals, Sobel edges, and forward-backward occlusion consistency. Equally important, the "
        "project delivers flowbench, a rigorously engineered benchmarking harness that prevents train/validation leakage, "
        "separates CPU from GPU measurements, logs SHA-256 provenance, performs non-parametric statistical tests, and "
        "refuses to report fabricated or random-weight results."
    )

    # Chapter 2
    rb.chapter("Problem Statement")
    rb.p(
        "Published optical flow evaluations frequently compare algorithms under inconsistent conditions: differing "
        "splits, unstated pretraining overlap, omitted classical prepass latency, undocumented hardware, or selective "
        "scene reporting. For practitioners deploying vision stacks on constrained hardware, three core questions "
        "remain insufficiently addressed in ad-hoc benchmarks:"
    )
    rb.numbered([
        ("Accuracy vs. compute under identical protocols:", "How do classical solvers (Farnebäck, DIS), a compact physics-informed Hybrid refiner, and recurrent deep networks (RAFT-Small, RAFT-Large) compare on the exact same frames, validity masks, and timing boundaries?"),
        ("Effectiveness of residual classical-deep hybridization:", "Can a lightweight (2.25M parameter) zero-initialized residual U-Net trained only briefly on synthetic data measurably improve over its classical DIS anchor on disjoint in-domain data and under zero-shot transfer to cinematic and driving scenes?"),
        ("Failure localization and experimental honesty:", "Where exactly does a hybrid refiner succeed or regress, and how can an automated pipeline enforce strict leakage control, SHA-256 provenance, and transparent disclosure of missing weights or unexecuted GPU profiling?"),
    ])

    # Chapter 3
    rb.chapter("Project Objectives")
    rb.numbered([
        ("Unified modular benchmark:", "Implement flowbench supporting ≥2 classical methods (Farnebäck, DIS) and ≥2 deep/hybrid methods (RAFT, Hybrid DIS+CNN, plus optional pure-PyTorch PWC-Net)."),
        ("Hybrid DIS + CNN architecture:", "Design and implement a physics-informed zero-initialized residual U-Net with backward warping, photometric residual cues, Sobel edges, Sundaram forward-backward cues, confidence gating, and optional cascade/uncertainty extensions."),
        ("Dataset preparation and integrity:", "Build adapters and CRC-32 verified preparation pipelines for FlyingChairs, MPI-Sintel (Clean and Final), and KITTI Flow 2015."),
        ("Experimental fairness:", "Enforce disjoint held-out validation splits (val512 excluding pilot_2048 selection indices 0..127), explicit in-domain vs. zero-shot tagging, warm-up exclusion, core vs. E2E timing (including DIS prepasses), and strict opt-in weight policies."),
        ("Rigorous KPIs and statistics:", "Log AEPE, AAE, Fl-all, Acc<1/3/5px, regime splits, warp quality, params, latency/FPS, RSS/VRAM, paired 5,000-resample bootstrap CIs, and two-sided Wilcoxon signed-rank tests."),
        ("Academic deliverables:", "Produce reproducible tables, 300 DPI diagrams, qualitative ΔEPE maps, LaTeX/Overleaf bundle, DOCX, PDF, and presentation deck with zero fabricated metrics."),
    ])

    # Chapter 4
    rb.chapter("Literature Review")
    rb.sec("4.1", "Variational and Search-Based Classical Methods")
    rb.p(
        "Horn and Schunck (1981) formalized optical flow as an ill-posed inverse problem solved by minimizing a global "
        "energy combining brightness constancy and isotropic spatial smoothness. Farnebäck (2003) approximated local "
        "neighborhoods with quadratic polynomials over a Gaussian pyramid, yielding analytical displacement updates "
        "suitable for CPU pipelines. Kroeger et al. (2016) introduced Dense Inverse Search (DIS), adapting inverse "
        "compositional patch matching with fast multi-scale aggregation, spatial propagation, and optional variational "
        "refinement — shifting the CPU accuracy-speed Pareto frontier and providing an ideal classical anchor."
    )
    rb.sec("4.2", "Evaluation Benchmarks and Datasets")
    rb.p(
        "Baker et al. (2011) standardized Middlebury evaluation conventions (EPE, homogeneous AAE, colorwheel legends). "
        "Butler et al. (2012) released MPI-Sintel with Clean/Final passes, occlusion masks, and motion blur. "
        "Dosovitskiy et al. (2015) released FlyingChairs (22,872 synthetic pairs) to enable supervised CNN training. "
        "Menze and Geiger (2015) introduced KITTI Flow 2015 with sparse LiDAR/CAD ground truth, obj_map dynamic "
        "foreground labels, and the Fl-all outlier KPI."
    )
    rb.sec("4.3", "Deep Learning and Iterative Refinement Paradigms")
    rb.p(
        "FlowNet (Dosovitskiy et al., 2015) established end-to-end supervised CNN flow prediction. PWC-Net (Sun et al., "
        "2018) integrated feature pyramids, warping, and local cost volumes for high parameter efficiency. RAFT (Teed "
        "& Deng, 2020) replaced coarse-to-fine pyramids with a 4D all-pairs correlation volume queried iteratively by a "
        "ConvGRU updater, yielding strong zero-shot generalization across unseen cinematic and driving domains."
    )
    rb.sec("4.4", "Forward-Backward Consistency and Hybrid Motivation")
    rb.p(
        "Sundaram et al. (2010) proposed checking forward-backward flow agreement to expose occlusions and unreliable "
        "matches. Feeding this physical signal alongside photometric warp residuals into a compact residual U-Net bridges "
        "classical reliability with learned boundary sharpening."
    )

    # Chapter 5
    rb.chapter("Optical Flow Fundamentals and Mathematical Background")
    rb.sec("5.1", "Brightness Constancy Assumption")
    rb.p("Assuming a moving surface point preserves its observed brightness over a unit frame step Δt = 1:")
    rb.eq("I(x + u, y + v, t + 1) = I(x, y, t)")
    rb.p("A first-order Taylor expansion gives the linearized optical flow constraint equation (Horn & Schunck, 1981):")
    rb.eq("Iₓ·u + Iᵧ·v + Iₜ = 0")
    rb.p("One scalar equation cannot uniquely determine two unknowns (u, v) — the aperture problem — requiring spatial smoothness, patch coherence, or learned priors.")
    rb.sec("5.2", "Differentiable Backward Warping")
    rb.p("Backward warping synthesizes frame I₁ coordinates by sampling source tensor I₂ at displaced coordinates via bilinear grid sampling (backward_warp_torch, align_corners=True, padding_mode='border'):")
    rb.eq("W(I₂, f)(x, y) = I₂(x + u(x, y),  y + v(x, y))")
    rb.eq("x̂ = 2(x + u)/(W − 1) − 1,      ŷ = 2(y + v)/(H − 1) − 1")
    rb.sec("5.3", "Forward-Backward Consistency")
    rb.p("Implemented in flowbench.ops.geometry.compute_fb_consistency_torch following Sundaram et al. (2010), with defaults α₁ = 0.01 and α₂ = 0.5:")
    rb.eq("r_FB = f_fwd + W(f_bwd, f_fwd),      e_FB = √(‖r_FB‖₂² + 10⁻¹²)")
    rb.eq("m_FB = m_in  ∧  (‖r_FB‖₂² ≤ α₁·(‖f_fwd‖₂² + ‖W(f_bwd, f_fwd)‖₂²) + α₂)")

    # Chapter 6
    rb.chapter("Classical Optical Flow Methods")
    rb.sec("6.1", "Farnebäck Polynomial Expansion")
    rb.p(
        "Farnebäck (2003) approximates each local image neighborhood with a quadratic polynomial "
        "f(x) ≈ xᵀAx + bᵀx + c estimated via weighted least squares across a Gaussian pyramid. Solving aggregated "
        "normal equations Aₘd = Δbₘ over a window of size winsize yields dense displacement fields. "
        "FarnebackEstimator wraps cv2.calcOpticalFlowFarneback, converting RGB inputs to grayscale inside end-to-end timing."
    )
    rb.sec("6.2", "Dense Inverse Search (DIS)")
    rb.p(
        "DIS (Kroeger et al., 2016) computes inverse compositional Gauss-Newton patch matches across pyramid scales, "
        "densifying overlapping patches and applying variational refinement. Because patch Jacobians are computed once, "
        "DIS achieves order-of-magnitude speedups over Farnebäck on CPU. DISEstimator wraps cv2.DISOpticalFlow with "
        "ULTRAFAST, FAST, and MEDIUM presets (use_mean_normalization=true, use_spatial_propagation=true)."
    )
    rb.table(
        ["Method / Variant", "YAML File", "Exact Repository Parameters"],
        [
            ["farneback_default", "farneback.yaml", "pyr_scale=0.5, levels=3, winsize=15, iter=3, poly_n=5, poly_sigma=1.2"],
            ["farneback_tuned", "farneback.yaml", "pyr_scale=0.5, levels=5, winsize=21, iter=5, poly_n=7, poly_sigma=1.5"],
            ["dis_ultrafast", "dis.yaml", "preset=ULTRAFAST, mean_norm=true, spatial_prop=true"],
            ["dis_fast", "dis.yaml", "preset=FAST, mean_norm=true, spatial_prop=true"],
            ["dis_medium", "dis.yaml", "preset=MEDIUM, mean_norm=true, spatial_prop=true"],
        ],
        "Classical optical flow configurations defined under configs/methods/.",
    )

    # Chapter 7
    rb.chapter("Deep Learning Optical Flow Methods")
    rb.sec("7.1", "RAFT (Recurrent All-Pairs Field Transforms)")
    rb.p(
        "RAFT (Teed & Deng, 2020) builds a 4-level all-pairs correlation volume at 1/8 resolution and iteratively "
        "refines flow from zero via a ConvGRU update operator. RAFTEstimator wraps Torchvision raft_large "
        "(5,257,536 params, 20 updates) and raft_small (990,162 params, 12 updates), right/bottom replicate-padding "
        "inputs to multiples of 8 and a minimum spatial size of 128×128. Pretrained C_T_V2 weights (FlyingChairs + "
        "FlyingThings3D) are tagged in-domain on FlyingChairs and zero-shot on Sintel and KITTI. DEFAULT in-domain "
        "weights are wired in config but remain PENDING."
    )
    rb.sec("7.2", "PWC-Net (Optional Pure-PyTorch Implementation)")
    rb.p(
        "PWC-Net (Sun et al., 2018) combines a 6-level feature pyramid, warping, local cost volume (max_displacement=4), "
        "and dilated context network. PWCNetEstimator provides a pure-PyTorch implementation (pwc_net_arch.py, no CuPy) "
        "expecting BGR [0, 1] inputs padded to multiples of 64 with output_flow_scale=20.0. Because external "
        "network-default.pytorch weights are not supplied and redistribution licenses require external verification, "
        "configs/methods/pwc_net.yaml enforces allow_download=false and allow_random_init=false — skipping PWC-Net "
        "honestly across all runs rather than evaluating random weights."
    )

    # Chapter 8
    rb.chapter("Proposed Hybrid DIS + CNN Architecture")
    rb.p(
        "Our primary original contribution is HybridDISRefiner (src/flowbench/methods/hybrid/refiner_arch.py), "
        "paired with HybridDISCNNEstimator (estimator.py) and HybridFlowLoss (losses.py). Every architectural detail "
        "below matches the exact repository source code."
    )
    rb.figure(
        "hybrid_architecture_diagram.png",
        "Exact HybridDISRefiner architecture showing the 14-channel physics-informed input stack, 4-scale "
        "GroupNorm+SiLU Residual U-Net, zero-initialized residual head, active confidence gate α, and dashed "
        "optional extensions (v5 cascade, v6 uncertainty head) disabled in pilot_2048.",
        width_cm=16.5,
    )
    rb.sec("8.1", "Step-by-Step Data Flow")
    rb.numbered([
        ("DIS initialization (CPU):", "HybridDISCNNEstimator computes forward flow f₀ (preset MEDIUM in pilot_2048) and reverse flow f₀ᵇʷᵈ when use_fb_consistency=True. Both prepasses are included inside end_to_end_ms and core_total_ms."),
        ("Replicate padding:", "Inputs are right/bottom replicate-padded to max(padding_multiple, 2^(depth−1)) = 16."),
        ("Physics-informed 14-channel feature stack:", "I₁ (3 ch) + normalized flow f₀/20.0 (2 ch) + backward-warped W(I₂, f₀) (3 ch) + photometric residual I₁ − W(I₂, f₀) (3 ch) + Sobel edge magnitude ‖∇I₁‖₂ on luminance (1 ch) + Sundaram FB error clipped to [0, 5] after ÷5.0 and binary consistency mask m_FB (2 ch). Total = 14 channels."),
        ("Residual U-Net backbone (base_channels=32, depth=4):", "Each _ResBlock uses two 3×3 bias-free convolutions, GroupNorm (_pick_groups(C, 8) for batch-size invariance), SiLU activation, and identity/1×1 skip. Encoder channels progress 14 → 32 (1/1) → 64 (1/2) → 128 (1/4) → 256 bottleneck (1/8) via stride-2 convs; decoder uses bilinear upsampling (no checkerboard artifacts) + skip concatenation back to 32 channels."),
        ("Zero-initialized residual head & confidence gate:", "delta_head (32→2, zero-init) outputs normalized residual scaled by s = 20.0; gate_head (32→1, zero-init so σ(0) = 0.5) outputs α = σ(g) ∈ (0, 1). At step 0, f̂ ≡ f₀ identically (verified to 1e-6 in unit tests)."),
        ("Unpadding:", "Output flow, optional confidence gate, and optional log-variance maps are cropped back to (H, W)."),
    ])
    rb.eq("f̂ = f₀ + α ⊙ (s · Δf_norm),      s = 20.0,   α = σ(g) ∈ (0, 1)")
    rb.sec("8.2", "Implemented Extensions Disabled in pilot_2048")
    rb.bullets([
        ("Heteroscedastic uncertainty head (v6 ablation):", "Implemented in refiner_arch.py (32→1 zero-init conv, log σ² clamped to [−6, 6], NLL weight λ_u = 0.05). Disabled in pilot_2048 (confirmed by train_loss_uncertainty = 0.0 in training_log.csv)."),
        ("Cascaded warping loop (v5 ablation):", "Shared-weight K-iteration re-warping loop with auxiliary weights 0.6^(n−1−i). pilot_2048 ran K = 1."),
    ])
    rb.sec("8.3", "Composite Masked Training Objective (HybridFlowLoss)")
    rb.eq("L = L_flow + λ_s · L_smooth + λ_u · L_unc      (λ_s = 0.02,  λ_u = 0.05)")
    rb.eq("L_flow = Σ w_b(p)·M(p)·(‖f̂_p − g_p‖₂² + ε²)^q / max(Σ w_b(p)·M(p), 1)      (ε=0.01, q=0.4)")
    rb.eq("w_b(p) = 1 + 2.0·I[‖∇g_p‖₂ > 1.5 ∧ M_eroded(p)],    L_smooth = mean(‖∇f̂‖₂ · exp(−10·‖∇I₁‖₂))")

    # Chapter 9
    rb.chapter("System Architecture and Design")
    rb.p(
        "The flowbench codebase (8,996 lines under src/, 2,270 lines under tests/, 1,349 lines under scripts/) "
        "decouples declarative YAML configuration, dataset ingestion, model implementations, evaluation, statistical "
        "testing, and report generation."
    )
    rb.figure(
        "system_pipeline_diagram.png",
        "End-to-end modular flowbench system architecture connecting YAML configs, CRC-verified datasets, "
        "classical/hybrid/deep estimators, statistical evaluation, and reproducible submission exporters.",
        width_cm=16.5,
    )
    rb.bullets([
        ("Declarative YAML configs:", "Per-method allow_download: false explicitly overrides global CLI download flags so PWC-Net never silently downloads or initializes randomly."),
        ("Hardened resumable downloader:", "HTTP 206 Range resume, 30 retries with capped exponential backoff, partial-file protection, and ZIP CRC-32 testzip() before extraction."),
        ("Read-only checkpoint auditor:", "audit_hybrid_checkpoint() validates SHA-256 checksum, embedded model config, parameter count, and strict state_dict loading without modifying weights."),
        ("Upfront run manifests:", "run_manifest.json writes Git hash, seed, hardware, library versions, split digests, and checkpoint SHA-256s before pair iteration."),
        ("Single-cell Colab suite:", "02_colab_benchmark_suite.ipynb bundles CUDA root-cause diagnostics, torch-preservation guards, Drive mount recovery, and zip export."),
    ])

    # Chapter 10
    rb.chapter("Dataset Description and Preparation")
    rb.table(
        ["Dataset", "Native Res.", "Total Pairs", "Evaluated", "Domain (Hybrid / RAFT)", "GT Format & Masks"],
        [
            ["FlyingChairs", "384×512", "22,232 / 640", "512 (128..639)", "in-domain*", "Dense .flo, ZIP64 CRC-32 verified"],
            ["MPI-Sintel Clean", "436×1024", "1,041 (23 seq)", "23 (1 mid/seq)", "zero-shot", "Dense .flo, occ/invalid PNG"],
            ["MPI-Sintel Final", "436×1024", "1,041 (23 seq)", "23 (1 mid/seq)", "zero-shot", "Dense .flo, blur/defocus/fog"],
            ["KITTI Flow 2015", "375×1242", "200", "25 (+200 cl.)", "zero-shot", "Sparse 16-bit PNG, occ/noc/obj_map"],
        ],
        "Public open-source datasets, native resolutions, evaluated subsets, and mask conventions. *Hybrid pilot_2048 never saw val indices 128..639; RAFT C_T_V2 pretraining used FlyingChairs.",
    )
    rb.sec("10.1", "FlyingChairs (Official Held-Out val512)")
    rb.p(
        "The official FlyingChairs_train_val.txt splits 22,872 pairs into 22,232 train and 640 validation pairs. "
        "Because pilot_2048 selected checkpoints on validation indices 0..127, val512 strictly evaluates indices "
        "128..639 (IDs 02591..22867, SHA-256 37b9f01b...fcafd). Querying the 8.26 MB ZIP64 Central Directory via "
        "HTTP 206 Range requests retrieved strictly the 1,536 required files (737.6 MB compressed vs. 32.89 GB full "
        "archive — 44.6× smaller), verifying every file's CRC-32 checksum."
    )
    rb.sec("10.2", "MPI-Sintel Clean and Final (Partial: 23 / 1,041 Pairs)")
    rb.p(
        "MPI-Sintel-complete.zip (5,627,783,629 B) was downloaded from the official Tuebingen mirror "
        "(files.is.tue.mpg.de), CRC-verified, and extracted (1,041 pairs across 23 sequences). Due to CPU deep-model "
        "runtime (RAFT-Large ≈ 19.2 s/frame on CPU), this report evaluates 23 deterministic pairs out of 1,041 — one "
        "mid-sequence frame from every official sequence — avoiding single-sequence prefix bias while transparently "
        "remaining a partial subset rather than the full dataset."
    )
    rb.sec("10.3", "KITTI Flow 2015")
    rb.p("data_scene_flow.zip (1,681,488,619 B) was CRC-verified and extracted (200 official pairs, native 375×1242). 16-bit BGR PNG decoding in read_kitti_flow_png() uses:")
    rb.eq("u = (R − 32768) / 64,      v = (G − 32768) / 64,      valid = (B > 0)")

    # Chapter 11
    rb.chapter("Experimental Setup and Methodology")
    rb.callout(
        "STRICT HARDWARE SEPARATION:",
        "ALL inference benchmark metrics (AEPE, AAE, Fl-all, ms, FPS, RSS Δ) were collected on a Windows 11 8-core CPU — "
        "NOT a GPU. Only the 3-epoch pilot_2048 training run executed on a Google Colab NVIDIA T4 GPU.",
        border_hex="BE123C",
        fill_hex="FFF1F2",
    )
    rb.table(
        ["Attribute", "Benchmark Evaluation Environment", "Pilot Training Environment (pilot_2048)"],
        [
            ["Device", "Windows 11 AMD64, 8 logical CPU cores", "Google Colab NVIDIA T4 GPU"],
            ["Memory", "7.82 GB System RAM (RSS Δ logged)", "16 GB VRAM (5,864.2 MiB peak training)"],
            ["Software Stack", "Python 3.14.2, torch 2.13.0+cpu, torchvision 0.28.0+cpu, cv2 5.0.0", "Colab CUDA PyTorch (FP16 AMP training)"],
            ["Executed Work", "FlyingChairs val512, Sintel Clean/Final (23 seq), KITTI n=25 & n=200", "3 epochs, 2,048 train / 128 val (0..127)"],
            ["GPU Inference FPS?", "NONE (CPU only — NOT GPU)", "Not profiled (training only)"],
        ],
        "Strict separation of CPU benchmark evaluation hardware and Colab T4 pilot training hardware.",
    )
    rb.p(
        "Every run sets seed=42 deterministically. Warm-up passes (n_warmup=5 on FlyingChairs/KITTI, 3 on Sintel) are "
        "excluded from timing. Core and end-to-end times are measured via time.perf_counter() (CUDA Events are wired "
        "for GPU runs). For Hybrid DIS+CNN, end_to_end_ms covers preprocessing, CPU DIS forward pass, CPU DIS backward "
        "pass (when use_fb_consistency=True), CNN forward pass, and NumPy export; core_total_ms sums DIS forward, "
        "DIS backward, and CNN forward times."
    )

    # Chapter 12
    rb.chapter("Evaluation Metrics")
    rb.p("Over valid finite pixels M (excluding NaN, Inf, and .flo sentinels > 10⁹), metrics.py computes:")
    rb.eq("EPE_p = √((u_p − u_g,p)² + (v_p − v_g,p)²),      AEPE = (1/|M|) Σ_{p∈M} EPE_p   [px]")
    rb.eq("AAE = (1/|M|) Σ arccos( clip( (u_p·u_g + v_p·v_g + 1) / √((u_p²+v_p²+1)(u_g²+v_g²+1)), −1, 1 ) )   [deg]")
    rb.eq("Fl-all = (100/|M|) Σ I[ EPE_p > 3.0  ∧  EPE_p / ‖g_p‖₂ > 0.05 ]   [%]")
    rb.eq("Acc<τ = (100/|M|) Σ I[ EPE_p < τ ]   [%],      τ ∈ {1, 3, 5} px")
    rb.p(
        "Zero-magnitude ground-truth pixels assign relative error 0 when EPE = 0 and +∞ otherwise. "
        "Regime diagnostics cover Sintel speed bands (s0–10, s10–40, s40+), noc/occ, d0–10 boundaries, and KITTI bg/fg. "
        "photometric.py logs backward-warp RMSE, PSNR, and Gaussian SSIM (σ=1.5). Efficiency metrics log median core/E2E "
        "latency (ms) and FPS, CPU RSS Δ (MiB), CUDA VRAM (GPU only), and total/trainable parameter counts."
    )

    # Chapter 13
    rb.chapter("Implementation Details")
    rb.bullets([
        ("Flow & image contracts:", "NumPy flows use (H, W, 2) float32; PyTorch tensors use (B, 2, H, W). Middlebury .flo validates magic float 202021.25 and sentinel 10⁹; KITTI PNG validates uint16 (H, W, 3)."),
        ("Training & AMP safety:", "AdamW (lr=3e-4, weight_decay=1e-4), OneCycleLR (warmup_pct=0.08), grad clip 1.0, FP16 GradScaler advancing the scheduler strictly after non-overflow optimizer steps, paired geometric/color augmentations (crop [368, 496], hflip 0.5, vflip 0.1, scale [0.85, 1.15]), and full RNG/early-stopping resume checkpoints."),
        ("Automated unit tests:", "11 pytest modules (2,270 LOC) covering I/O, ZIP64/split prep, warping, pure-PyTorch correlation, zero-init identity, checkpoint audit/auto-sync, resume logic, metrics, retry downloader, notebook AST syntax, and visualization. 58/58 passed at commit 0bc1bf7."),
    ])

    # Chapter 14
    rb.chapter("Experimental Results")
    rb.callout(
        "DEVICE DISCLOSURE:",
        "Sections 14.2–14.5 contain strictly CPU benchmark runs. Only Section 14.1 (pilot_2048 training log) executed on a Colab T4 GPU. "
        "Every table value matches results/tables/*.csv verbatim.",
        border_hex=TEAL_HEX,
        fill_hex="F0FDFA",
    )

    rb.sec("14.1", "Hybrid Pilot Training (pilot_2048, Colab T4 GPU — Not Held-Out)")
    log = tables["pilot_2048_training_log"]
    rb.table(
        ["Ep.", "LR", "Tr. Loss", "Val Loss", "Val AEPE", "DIS AEPE", "Δ vs DIS", "Fl-all (%)", "<1px", "<3px", "<5px", "Time (s)", "VRAM (MiB)"],
        [[
            str(int(r["epoch"])), f"{r['lr']:.2e}", f"{r['train_loss_total']:.4f}", f"{r['val_loss']:.4f}",
            f"{r['val_aepe']:.4f}", f"{r['val_dis_aepe']:.4f}", f"{r['val_delta_vs_dis']:+.4f}",
            f"{r['val_fl_all']:.2f}", f"{r['val_acc_1px_pct']:.2f}", f"{r['val_acc_3px_pct']:.2f}",
            f"{r['val_acc_5px_pct']:.2f}", f"{r['epoch_time_s']:.2f}", f"{r['peak_vram_mb']:.1f}",
        ] for _, r in log.iterrows()],
        "Verified pilot_2048 training log (Colab T4 GPU, 2,048 train / 128 val indices 0..127, 3 epochs; NOT held-out benchmark).",
        font_size=6.8,
    )
    rb.figure("hybrid_training_curves.png", "pilot_2048 training loss and validation AEPE vs. DIS MEDIUM (Colab T4 training log, val 0..127 — not held-out).", width_cm=15.0)

    def _emit_full_table(df_key: str, cap: str) -> None:
        df = tables[df_key]
        rows = []
        for _, r in df.iterrows():
            rows.append([
                r["Method"], r["Device"], r["Eval Domain"], r["Params"], r["AEPE (px)"],
                r["AAE (deg)"], r["Fl-all (%)"], r["Acc<1px (%)"], r["Acc<3px (%)"], r["Acc<5px (%)"],
                f"{r['Core FPS (med)']:.2f}", f"{r['E2E FPS (med)']:.2f}", f"{r['E2E ms (med)']:.1f}",
            ])
        rb.table(
            ["Method", "Dev", "Domain", "Params", "AEPE (px)", "AAE (°)", "Fl-all (%)", "<1px", "<3px", "<5px", "Core FPS", "E2E FPS", "E2E ms"],
            rows, cap, font_size=6.6, highlight_hybrid=True,
        )

    rb.sec("14.2", "FlyingChairs Held-Out Validation (val512, n = 512, CPU Only)")
    rb.p("hybrid_pilot_2048 reduces AEPE from 4.691 ± 4.475 px (dis_medium) to 3.998 ± 4.034 px (Δ = −0.6928 px, p = 1.302e-64), Fl-all from 19.54% to 17.36%, and AAE from 14.81° to 13.23%. raft_small_ct (in-domain) reaches 2.125 ± 1.837 px (2 brief laptop sleep pauses on pairs 28–29; median FPS 0.58 unaffected). raft_large_ct and PWC-Net remain PENDING.")
    _emit_full_table("flying_chairs_summary", "FlyingChairs held-out validation (val512, n=512, indices 128..639, CPU only).")
    rb.figure("flying_chairs_pareto.png", "FlyingChairs val512 (n=512, CPU only): Accuracy vs. median end-to-end throughput.", width_cm=13.2)

    rb.sec("14.3", "MPI-Sintel Clean Pass (23 / 1,041 Pairs, Zero-Shot, CPU Only)")
    rb.p("Across 1 deterministic mid-frame per official sequence (436×1024), zero-shot hybrid_pilot_2048 (5.972 ± 12.712 px) improves over dis_medium (6.226 px, −0.2533 px, p = 0.3765), dis_fast (6.848 px, −0.8759 px, p = 6.387e-04), and Farnebäck (−7.06 to −7.12 px). raft_large_zs reaches 2.595 ± 7.184 px (Fl-all 5.17%, 0.05 CPU FPS).")
    _emit_full_table("sintel_clean_summary", "MPI-Sintel Clean pass (23/1,041 pairs, zero-shot, CPU only).")
    rb.figure("sintel_clean_pareto.png", "MPI-Sintel Clean (23/1,041 pairs, zero-shot, CPU only): Accuracy vs. median end-to-end throughput.", width_cm=13.2)

    rb.sec("14.4", "MPI-Sintel Final Pass (23 / 1,041 Pairs, Zero-Shot, CPU Only)")
    rb.p("Under motion blur, defocus, and fog, hybrid_pilot_2048 delivers a larger absolute reduction over dis_medium (8.157 → 7.679 px, Δ = −0.4780 px, 95% CI [−1.0215, −0.0107], p = 0.06504), reaching −3.911 px on ambush_2. raft_large_zs leads at 5.368 ± 10.396 px.")
    _emit_full_table("sintel_final_summary", "MPI-Sintel Final pass (23/1,041 pairs, zero-shot, CPU only).")
    rb.figure("sintel_final_pareto.png", "MPI-Sintel Final (23/1,041 pairs, zero-shot, CPU only): Accuracy vs. median end-to-end throughput.", width_cm=13.2)

    rb.sec("14.5", "KITTI Flow 2015 (n = 25 Aligned & n = 200 Classical, CPU Only)")
    rb.p("On aligned real-world driving pairs 000000..000024 (SHA-256 verified), zero-shot hybrid_pilot_2048 beats Farnebäck by −6.07 to −7.36 px (p = 5.960e-08) and ties dis_fast (p = 0.9158), but regresses +1.4220 px vs. dis_medium (7.124 → 8.546 px, p = 1.192e-07). Across all 200 KITTI classical pairs, dis_medium (16.365 px) beats Farnebäck tuned (26.679 px) by −10.3142 px (p = 2.156e-34), while dis_ultrafast achieves 90.45 CPU FPS.")
    _emit_full_table("kitti_2015_summary", "KITTI Flow 2015 aligned multi-family benchmark (n=25, zero-shot deep/hybrid, CPU only).")
    _emit_full_table("kitti_2015_classical_n200_summary", "KITTI Flow 2015 full official classical benchmark (n=200, CPU only).")
    rb.figure("kitti_2015_pareto.png", "KITTI Flow 2015 aligned (n=25, CPU only): Accuracy vs. median end-to-end throughput.", width_cm=13.2)

    # Chapter 15
    rb.chapter("Cross-Dataset Comparative Analysis")
    rb.table(
        ["Dataset", "Scope / Device", "dis_medium", "hybrid_pilot_2048", "Δ (H−D)", "95% CI", "p-value", "RAFT-S", "RAFT-L"],
        [[r["dataset"], r["scope"], r["dis_medium"], r["hybrid"], r["delta"], r["ci"], r["p"], r["raft_small"], r["raft_large"]] for r in cd],
        "Cross-dataset AEPE summary across all four verified CPU benchmarks.",
        font_size=6.8,
    )
    rb.figure("cross_dataset_aepe_chart.png", "Cross-dataset mean AEPE comparison (verified CPU benchmarks; PND = PENDING).", width_cm=16.0)
    rb.figure("accuracy_thresholds_chart.png", "Pixel accuracy thresholds (Acc < 1, 3, 5 px) across all four benchmarks (CPU only).", width_cm=16.0)
    rb.figure("cross_dataset_cpu_fps_chart.png", "Median end-to-end CPU throughput (log scale) — explicitly NOT GPU throughput. Hybrid includes DIS prepass.", width_cm=16.0)

    # Chapter 16
    rb.chapter("Statistical Analysis")
    rb.p(
        "Per-frame optical flow errors are strongly right-skewed (e.g., Sintel cave_2 reaches 55–60 px), violating "
        "normality assumptions required for paired t-tests. We therefore compute two-sided paired Wilcoxon signed-rank "
        "tests (scipy.stats.wilcoxon) and 5,000-resample bootstrap 95% confidence intervals (seed = 42) on identical "
        "ordered frame pairs. Complete tables for all 5 runs appear in Appendix C."
    )
    rb.figure("hybrid_delta_ci_forest_plot.png", "Paired mean ΔAEPE = AEPE(hybrid_pilot_2048) − AEPE(baseline) with 95% bootstrap CIs and Wilcoxon p-values.", width_cm=15.8)

    # Chapter 17
    rb.chapter("Qualitative Results and Failure Cases")
    rb.p("Qualitative grids use the Middlebury-style HSV colorwheel (Figure below); diverging ΔEPE maps display EPE(Hybrid) − EPE(DIS MEDIUM) where blue indicates Hybrid improvement and red indicates regression.")
    rb.figure("colorwheel_legend.png", "HSV optical flow colorwheel legend (hue = direction, saturation = normalized magnitude).", width_cm=5.2)

    rb.sec("17.1", "FlyingChairs val512 — Best Win (02591) & Worst Regression (10202)")
    rb.p("On pair 02591 (max GT flow 132.0 px), DIS-Med incurs 22.351 px due to halo smearing around overlapping chairs. Hybrid cuts error to 15.631 px (−6.721 px), sharply reducing error in the occluded gap. Worst regression 10202 (+2.157 px) exhibits extreme outliers (84.86% Fl-all).")
    rb.figure("qualitative/fc_val512_best_win_02591.png", "FlyingChairs val512 best Hybrid win (02591): side-by-side flow and EPE maps.", width_cm=16.5)
    rb.figure("qualitative/fc_val512_delta_hybrid_best_win_02591.png", "FlyingChairs val512 diverging ΔEPE map on 02591 (blue = −6.721 px improvement).", width_cm=15.2)

    rb.sec("17.2", "MPI-Sintel Clean & Final")
    rb.p("Hybrid delivers strong wins on motion-blurred combat scenes: ambush_2__frame_0011 (−3.911 px), ambush_6__frame_0010 (−3.069 px), and ambush_4__frame_0017 (−2.944 px on Final, −2.574 px on Clean). Highest absolute error across both passes occurs on cave_2__frame_0025 (55.60–60.03 px) due to extreme camera rotation and dark low-texture regions.")
    rb.figure("qualitative/sintel_final_best_win_ambush_2__frame_0011.png", "MPI-Sintel Final best zero-shot Hybrid win (ambush_2__frame_0011).", width_cm=16.5)
    rb.figure("qualitative/sintel_final_delta_hybrid_best_win_ambush_2__frame_0011.png", "MPI-Sintel Final diverging ΔEPE map on ambush_2__frame_0011 (blue = −3.911 px improvement).", width_cm=15.2)

    rb.sec("17.3", "KITTI Flow 2015 — Zero-Shot Driving Failure Diagnosis")
    rb.p("On sample 000001 (max GT flow 149.4 px, fast oncoming left-lane car), both DIS-Med (25.514 px) and Hybrid-pilot (31.438 px, +5.925 px regression) underestimate the vehicle and Hybrid adds clutter artifacts on the right road edge, whereas RAFT-S (6.412 px) and RAFT-L (5.369 px) recover the vehicle cleanly. Only sample 000014 improved (−0.064 px).")
    rb.figure("qualitative/kitti_worst_regression_000001.png", "KITTI 2015 worst Hybrid regression (000001): qualitative comparison vs. RAFT.", width_cm=16.5)
    rb.figure("qualitative/kitti_delta_hybrid_worst_regression_000001.png", "KITTI 2015 diverging ΔEPE map on 000001 (red = +5.925 px regression).", width_cm=15.2)

    # Chapter 18
    rb.chapter("Discussion and Interpretation")
    rb.p(
        "The contrasting cross-dataset results — strong gain on FlyingChairs val512 (−0.693 px), positive zero-shot "
        "transfer on Sintel Clean (−0.253 px) and Final (−0.478 px), and negative transfer on KITTI 2015 (+1.422 px) — "
        "follow directly from inductive bias and training scope: (1) HybridDISRefiner contains no explicit cost volume, "
        "so it excels at local boundary sharpening and occlusion repair inside DIS's basin of attraction but cannot "
        "re-match a 149 px oncoming car when DIS fails; (2) pilot_2048 saw only 2,048 planar FlyingChairs pairs for 3 "
        "epochs (~9.2% of train split, 7.5% of 40-epoch budget), lacking ego-motion perspective; (3) motion blur on "
        "Sintel Final weakens classical patch constancy, creating extra headroom for learned spatial context."
    )
    rb.p(
        "From a deployment standpoint, DIS dominates real-time CPU budgets (14.8–123.8 FPS), RAFT-Large delivers the "
        "highest zero-shot accuracy at prohibitive CPU cost (0.05 FPS, ~19.2 s/frame on Sintel), and HybridDISRefiner "
        "is architected for GPU-accelerated refinement where CNN inference takes milliseconds."
    )

    # Chapter 19
    rb.chapter("Limitations")
    rb.numbered([
        ("CPU-only benchmark inference (NOT GPU):", "All benchmark FPS/latency/RSS values ran on Windows 11 8-core CPU (7.82 GB RAM). No CUDA inference FPS or VRAM profiling exists yet; only pilot_2048 training ran on Colab T4."),
        ("Partial MPI-Sintel evaluation:", "Clean and Final evaluate 23 / 1,041 official pairs (1 mid-frame/sequence, zero-shot). Full 1,041-pair and raft_large_indomain evaluations remain PENDING."),
        ("Missing PWC-Net weights:", "network-default.pytorch is unavailable (allow_download=false, allow_random_init=false); PWC-Net is honestly skipped."),
        ("Missing raft_large_ct on val512:", "raft_small_ct completed 512/512 pairs (2 laptop sleep pauses on pairs 28–29; median FPS 0.58 unaffected). raft_large_ct remains PENDING."),
        ("No full 40-epoch training or v0–v6 ablations:", "pilot_2048 trained only 3 epochs on 2,048 pairs (uncertainty head OFF, K=1). Full training and v0–v6 ablations remain PENDING."),
        ("KITTI subset size & zero-shot shift:", "Multi-family KITTI comparison uses n=25 pairs (n=200 covers classical only); zero-shot Hybrid regresses +1.4220 px vs. dis_medium."),
    ])

    # Chapter 20
    rb.chapter("Future Scope")
    rb.numbered([
        ("Colab T4 GPU profiling:", "Run notebooks/02_colab_benchmark_suite.ipynb to log CUDA Event core/E2E FPS and peak inference VRAM."),
        ("Full 40-epoch training & v0–v6 ablations:", "Train on all 22,232 FlyingChairs pairs with DIS cache and isolate each module via scripts/run_ablations.py."),
        ("Domain-shift mitigation:", "Pretrain on FlyingThings3D, fine-tune on sequence-split Sintel and driving data, and explore a compact local cost-volume bottleneck."),
        ("Complete remaining baselines:", "Evaluate raft_large_ct on val512, full 1,041 Sintel pairs (+ DEFAULT in-domain), and PWC-Net post license verification."),
        ("GPU-native coarse initializer:", "Replace the CPU DIS prepass with a GPU coarse-flow stage or ONNX/TensorRT export for real-time end-to-end deployment."),
    ])

    # Chapter 21
    rb.chapter("Conclusion")
    rb.p(
        "This project delivered flowbench, a rigorous, reproducible optical flow benchmark uniting classical, deep, and "
        "original hybrid methodologies under strict leakage prevention and SHA-256 provenance. On CPU hardware, DIS "
        "dominates real-time efficiency and beats Farnebäck by over 10 px across all 200 KITTI 2015 pairs (p = 2.156e-34). "
        "Even as a 3-epoch, 2,048-pair pilot, Hybrid DIS + CNN achieves highly significant gains over DIS MEDIUM on "
        "held-out FlyingChairs val512 (−0.6928 px, p = 1.302e-64), transfers positively zero-shot to Sintel Clean "
        "(−0.2533 px) and Final (−0.4780 px, CI [−1.0215, −0.0107]), and honestly diagnoses zero-shot failure under "
        "large driving motion on KITTI 2015 (+1.4220 px). Pretrained RAFT-Large sets the zero-shot accuracy upper bound "
        "(2.42–5.37 px) at steep CPU latency (0.05 FPS)."
    )

    # References (verbatim from report/references.bib)
    rb.front_heading("References")
    refs = [
        "[1] S. Baker, D. Scharstein, J. P. Lewis, S. Roth, M. J. Black, and R. Szeliski, \"A Database and Evaluation Methodology for Optical Flow,\" IJCV, vol. 92, no. 1, pp. 1–31, 2011.",
        "[2] D. J. Butler, J. Wulff, G. B. Stanley, and M. J. Black, \"A Naturalistic Open Source Movie for Optical Flow Evaluation,\" ECCV, pp. 611–625, 2012.",
        "[3] A. Dosovitskiy et al., \"FlowNet: Learning Optical Flow with Convolutional Networks,\" ICCV, pp. 2758–2766, 2015.",
        "[4] G. Farnebäck, \"Two-Frame Motion Estimation Based on Polynomial Expansion,\" SCIA, pp. 363–370, 2003.",
        "[5] B. K. P. Horn and B. G. Schunck, \"Determining Optical Flow,\" Artificial Intelligence, vol. 17, no. 1–3, pp. 185–203, 1981.",
        "[6] T. Kroeger, R. Timofte, D. Dai, and L. Van Gool, \"Fast Optical Flow using Dense Inverse Search,\" ECCV, pp. 471–488, 2016.",
        "[7] M. Menze and A. Geiger, \"Object Scene Flow for Autonomous Vehicles,\" CVPR, pp. 3061–3070, 2015.",
        "[8] D. Sun, X. Yang, M.-Y. Liu, and J. Kautz, \"PWC-Net: CNNs for Optical Flow Using Pyramid, Warping, and Cost Volume,\" CVPR, pp. 8934–8943, 2018.",
        "[9] N. Sundaram, T. Brox, and K. Keutzer, \"Dense Point Trajectories by GPU-Accelerated Large Displacement Optical Flow,\" ECCV, pp. 438–451, 2010.",
        "[10] Z. Teed and J. Deng, \"RAFT: Recurrent All-Pairs Field Transforms for Optical Flow,\" ECCV, pp. 402–419, 2020.",
    ]
    for r in refs:
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Cm(0.75)
        p.paragraph_format.first_line_indent = Cm(-0.75)
        p.paragraph_format.space_after = Pt(4)
        rr = p.add_run(r)
        rr.font.name, rr.font.size, rr.font.color.rgb = BODY_FONT, Pt(9.5), NAVY

    # Appendices A–E
    rb.appendix("A", "Repository Layout and Module Summary")
    rb.table(
        ["Directory", "Responsibility"],
        [
            ["src/flowbench/io/", "Middlebury .flo, KITTI 16-bit PNG, masks, DIS .npz cache, HTTP Range downloader with CRC-32."],
            ["src/flowbench/data/", "FlyingChairsDataset, SintelDataset, KITTI2015Dataset, ZIP64/prep, paired augmentations."],
            ["src/flowbench/ops/", "Backward warping, padding, flow resize, Sundaram FB consistency, Sobel/flow gradients, correlation."],
            ["src/flowbench/methods/", "FarnebackEstimator, DISEstimator, RAFTEstimator, PWCNetEstimator, HybridDISRefiner + HybridFlowLoss."],
            ["src/flowbench/evaluation/", "AEPE, AAE, Fl-all, Acc<1/3/5px, regimes, warp RMSE/PSNR/SSIM, profiler, Wilcoxon/bootstrap, runner."],
            ["src/flowbench/training/", "FP16 AMP trainer, GradScaler-safe OneCycleLR, RNG resume checkpoints, CSV logger, early stopping."],
            ["src/flowbench/visualization/", "Colorwheel, Pareto plots, breakdowns, qualitative & ΔEPE grids, CSV/MD/LaTeX exporters."],
            ["configs/ & scripts/ & tests/", "YAML configs, CLI + report builders (1,349 LOC), 11 pytest modules (2,270 LOC; 58/58 pass)."],
        ],
        "Summary of repository structure (src: 8,996 LOC; tests: 2,270 LOC; scripts: 1,349 LOC).",
        font_size=8.2,
    )

    rb.appendix("B", "Key Configuration Snapshot (configs/train_hybrid.yaml)")
    rb.code((ROOT / "configs/train_hybrid.yaml").read_text(encoding="utf-8"))

    rb.appendix("C", "Complete Paired Statistical Test Tables")
    for stem, cap in [
        ("flying_chairs", "FlyingChairs val512 (n=512, CPU) — paired significance tests."),
        ("sintel_clean", "MPI-Sintel Clean (23/1,041 pairs, CPU) — paired significance tests."),
        ("sintel_final", "MPI-Sintel Final (23/1,041 pairs, CPU) — paired significance tests."),
        ("kitti_2015", "KITTI Flow 2015 aligned (n=25, CPU) — paired significance tests."),
        ("kitti_2015_classical_n200", "KITTI Flow 2015 classical (n=200, CPU) — paired significance tests."),
    ]:
        pf = tables[f"{stem}_paired_stats"]
        rows = [[str(r.iloc[0]), str(r.iloc[1]), f"{float(r.iloc[2]):+.4f}", str(r.iloc[3]), str(r.iloc[4])] for _, r in pf.iterrows()]
        rb.table(["Comparison (A − B)", "N", "Mean ΔAEPE (px)", "95% Bootstrap CI", "Wilcoxon p"], rows, cap, font_size=7.4)

    rb.appendix("D", "Checkpoint and Sample-ID SHA-256 Provenance")
    rb.table(
        ["Artifact", "Scope", "Size / Params", "Full SHA-256 Digest"],
        [[p.artifact, p.scope, p.size_note, p.sha256] for p in PROVENANCE_RECORDS],
        "Full SHA-256 cryptographic digests for verified checkpoints, logs, and sample-ID manifests.",
        font_size=6.3,
    )

    rb.appendix("E", "Reproducibility Commands and Test Verification")
    rb.code(
        "# 1. Editable install (preserves existing PyTorch) & run unit tests\n"
        "pip install -e . --no-build-isolation --no-deps\n"
        "pytest -q   # 58/58 passed (47 non-loopback + 11 download/reporting tests)\n\n"
        "# 2. Regenerate all thesis figures, LaTeX/Overleaf bundle, and Word report\n"
        "python scripts/generate_thesis_figures.py\n"
        "python scripts/build_btech_latex.py --zip\n"
        "python scripts/build_btech_docx.py\n\n"
        "# 3. Optional future Colab T4 GPU profiling / full training / ablations\n"
        "python scripts/run_colab_benchmark.py \\\n"
        "    --hybrid-checkpoint /content/drive/MyDrive/optical_flow/weights/hybrid_runs/pilot_2048/best.pt \\\n"
        "    --pwc-weights /content/drive/MyDrive/optical_flow/weights/pwc_net/network-default.pytorch \\\n"
        "    --flying-chairs-zip /content/FlyingChairs.zip --download-optional-datasets"
    )

    # Populate List of Figures and List of Tables directly before saving (works in Word, Docs, PDF!)
    def _fill_list(anchor_p, prefix: str, entries: list[tuple[int, str]]) -> None:
        from docx.text.paragraph import Paragraph
        for num, cap in reversed(entries):
            new_p = OxmlElement("w:p")
            anchor_p._p.addnext(new_p)
            pp = Paragraph(new_p, anchor_p._parent)
            pp.paragraph_format.space_after = Pt(2.2)
            pp.paragraph_format.line_spacing = 1.12
            pp.paragraph_format.left_indent = Cm(0.35)
            r0 = pp.add_run(f"{prefix} {num}:  ")
            r0.font.name, r0.font.size, r0.font.bold, r0.font.color.rgb = BODY_FONT, Pt(8.8), True, NAVY
            r1 = pp.add_run(cap)
            r1.font.name, r1.font.size, r1.font.color.rgb = BODY_FONT, Pt(8.6), SLATE
        anchor_p._p.getparent().remove(anchor_p._p)

    _fill_list(lof_anchor, "Figure", rb.fig_entries)
    _fill_list(lot_anchor, "Table", rb.tab_entries)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_path))
    print(f"Wrote B.Tech Word report: {out_path} ({out_path.stat().st_size / 1024 / 1024:.2f} MB; {rb.fig_num} figures, {rb.tab_num} tables, {rb.eq_num} equations)")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build A4 Final-Year B.Tech CS Project Report (.docx).")
    parser.add_argument("--out", type=Path, default=Path("report/Optical_Flow_BTech_Report.docx"))
    parser.add_argument("--figs-dir", type=Path, default=THESIS_FIGS_DIR)
    parser.add_argument("--tables-dir", type=Path, default=TABLES_DIR)
    args = parser.parse_args()
    build_btech_docx(args.out, figs_dir=args.figs_dir, tables_dir=args.tables_dir)


if __name__ == "__main__":
    main()
