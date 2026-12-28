# -*- coding: utf-8 -*-
"""重建《基于 YOLO 的灶台离人干烧预警系统设计》课程论文 docx。"""
import sys, os
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from docx import Document
from docx.shared import Cm, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
import content as C

SRC = r"C:\Users\shiboyu\xwechat_files\wxid_caf9dow2p59r22_b48b\msg\file\2026-11\XXX系统设计（模板）(1).docx"
OUT = r"C:\Users\shiboyu\Desktop\毕设-灶台防干烧\01 论文\基于YOLO的灶台离人干烧预警系统设计-学号-姓名.docx"
USABLE = 14.4  # cm

d = Document(SRC)

t5 = d.paragraphs[5]
if t5.runs:
    t5.runs[0].text = C.TITLE
    for extra in t5.runs[1:]:
        extra._element.getparent().remove(extra._element)
else:
    t5.add_run(C.TITLE)

body = d.element.body
for p in list(body.findall(qn("w:p")))[49:]:
    body.remove(p)

def set_font(run, name="宋体", size=12, bold=False):
    run.font.name = name
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = RGBColor(0, 0, 0)
    rPr = run._element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts"); rPr.append(rFonts)
    rFonts.set(qn("w:eastAsia"), name)
    rFonts.set(qn("w:ascii"), "Times New Roman")
    rFonts.set(qn("w:hAnsi"), "Times New Roman")

def add_caption(text, before=6, after=6):
    p = d.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pf = p.paragraph_format
    pf.first_line_indent = 0; pf.space_before = Pt(before); pf.space_after = Pt(after)
    pf.line_spacing = 1.0
    r = p.add_run(text); set_font(r, "宋体", 10.5, True)
    return p

def cell_borders(tbl):
    tblPr = tbl._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        e = OxmlElement(f"w:{edge}")
        e.set(qn("w:val"), "single"); e.set(qn("w:sz"), "4")
        e.set(qn("w:space"), "0"); e.set(qn("w:color"), "000000")
        borders.append(e)
    tblPr.append(borders)

def add_table(spec):
    add_caption(spec["caption"])
    headers, rows = spec["headers"], spec["rows"]
    widths = spec["widths"]
    k = USABLE / sum(widths)
    widths = [w * k for w in widths]
    tbl = d.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    cell_borders(tbl)
    for row in tbl.rows:
        trPr = row._tr.get_or_add_trPr()
        cant = OxmlElement("w:cantSplit"); trPr.append(cant)
    hdr = OxmlElement("w:tblHeader"); tbl.rows[0]._tr.get_or_add_trPr().append(hdr)
    for j, h in enumerate(headers):
        cell = tbl.rows[0].cells[j]
        cell.width = Cm(widths[j])
        p = cell.paragraphs[0]; p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.first_line_indent = 0
        p.paragraph_format.line_spacing = 1.0
        p.paragraph_format.space_before = Pt(2); p.paragraph_format.space_after = Pt(2)
        r = p.add_run(h); set_font(r, "宋体", 10.5, True)
    for i, row in enumerate(rows, start=1):
        for j, val in enumerate(row):
            cell = tbl.rows[i].cells[j]
            cell.width = Cm(widths[j])
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == len(headers) - 1 or j == 1 and len(headers) == 4 else WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.first_line_indent = 0
            p.paragraph_format.line_spacing = 1.0
            p.paragraph_format.space_before = Pt(2); p.paragraph_format.space_after = Pt(2)
            r = p.add_run(str(val)); set_font(r, "宋体", 10.5, False)
    return tbl

def add_fig(spec):
    p = d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = 0
    p.paragraph_format.space_before = Pt(6); p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.line_spacing = 1.0
    p.add_run().add_picture(spec["path"], width=Cm(spec["width"]))
    add_caption(spec["caption"], before=0, after=8)

style_map = {"h1": "Heading 1", "h2": "Heading 2", "h3": "标题3"}
for kind, val in C.BLOCKS:
    if kind in style_map:
        d.add_paragraph(val, style=style_map[kind])
    elif kind == "p":
        p = d.add_paragraph(val)
        for r in p.runs: set_font(r, "宋体", 12, False)
    elif kind == "table":
        add_table(val)
    elif kind == "fig":
        add_fig(val)

os.makedirs(os.path.dirname(OUT), exist_ok=True)
d.save(OUT)
print("saved", OUT)

d2 = Document(OUT)
import re
txt = "".join(p.text for p in d2.paragraphs)
print("段落", len(d2.paragraphs), "表格", len(d2.tables), "图片", len(d2.inline_shapes))
print("正文字符", len(re.sub(r"\s", "", txt)))
for t in d2.tables:
    w = sum(c.width.cm for c in t.rows[0].cells)
    print(f"  表宽 {w:.2f} cm × {len(t.rows)} 行")
for s in d2.inline_shapes:
    print(f"  图宽 {s.width.cm:.2f} cm")
