"""在「实验报告模板」的 docx 副本上完成填空：表格、问答、插图、结论。

使用 python-docx 直接操作 XML，避免 COM 在单元格末尾插入段落时的不稳定行为。
"""
import copy
import os
import sys

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Cm, Pt
from docx.table import Table
from docx.text.paragraph import Paragraph

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_fill_data as DATA  # noqa: E402

TEMP = os.environ["TEMP"]
SRC = os.path.join(TEMP, "rpt_v2.docx")
OUT = os.path.join(TEMP, "fill_out.docx")
FIG = r"D:\自然语言处理大作业\任务一\figures"

FONT = "宋体"


def set_run(run, size=9, bold=False):
    run.font.name = FONT
    run.font.size = Pt(size)
    run.font.bold = bold
    run._element.rPr.rFonts.set(qn("w:eastAsia"), FONT)


def all_tables(doc):
    return [Table(el, doc) for el in doc.element.body.iter(qn("w:tbl"))]


def all_paragraphs(doc):
    return [Paragraph(el, doc) for el in doc.element.body.iter(qn("w:p"))]


def find_table(doc, rows, cols, sig):
    for t in all_tables(doc):
        try:
            ok_cols = (cols is None) or (len(t.columns) == cols)
            if len(t.rows) == rows and ok_cols and t.cell(0, 0).text.strip() == sig:
                return t
        except Exception:
            continue
    return None


def find_para(doc, prefix):
    for p in all_paragraphs(doc):
        if p.text.strip().startswith(prefix):
            return p
    return None


def set_cell(table, r, c, text, size=9, logical=False):
    cell = table.rows[r].cells[c] if logical else table.cell(r, c)
    for p in list(cell.paragraphs)[1:]:
        p._p.getparent().remove(p._p)
    p = cell.paragraphs[0]
    for run in list(p.runs):
        run._element.getparent().remove(run._element)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.first_line_indent = Pt(0)
    set_run(p.add_run(str(text)), size=size)


def para_after(ref, text="", align=WD_ALIGN_PARAGRAPH.JUSTIFY, indent=21, size=10.5, bold=False, right_cm=0):
    new_el = copy.deepcopy(ref._p)
    for child in list(new_el):
        if child.tag != qn("w:pPr"):
            new_el.remove(child)
    pPr = new_el.find(qn("w:pPr"))
    if pPr is not None:
        for tag in ("w:numPr", "w:pStyle", "w:tabs"):
            for node in pPr.findall(qn(tag)):
                pPr.remove(node)
    ref._p.addnext(new_el)
    p = Paragraph(new_el, ref._parent)
    p.alignment = align
    p.paragraph_format.first_line_indent = Pt(indent)
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.line_spacing = 1.0
    if right_cm:
        p.paragraph_format.right_indent = Cm(right_cm)
    if text:
        set_run(p.add_run(text), size=size, bold=bold)
    return p


def main():
    doc = Document(SRC)
    payload = DATA.payload

    for spec in payload.get("resize_tables", []):
        t = find_table(doc, spec["rows"], spec["cols"], spec["sig"])
        if t is None:
            print("!! 未找到待调宽表格:", spec["sig"])
            continue
        t.autofit = False
        for row in t.rows:
            for cell in row.cells:
                cell.width = Cm(spec["width_cm"])
        tbl = t._tbl
        grid = tbl.find(qn("w:tblGrid"))
        if grid is not None:
            for gc in grid.findall(qn("w:gridCol")):
                gc.set(qn("w:w"), str(int(round(spec["width_cm"] * 567))))
        tblPr = tbl.find(qn("w:tblPr"))
        if tblPr is not None:
            tblW = tblPr.find(qn("w:tblW"))
            if tblW is None:
                from docx.oxml import OxmlElement
                tblW = OxmlElement("w:tblW")
                tblPr.append(tblW)
            tblW.set(qn("w:type"), "dxa")
            tblW.set(qn("w:w"), str(int(round(spec["width_cm"] * 567))))
        print("表格宽度调整:", spec["sig"], spec["width_cm"], "cm")

    # ---------- 一、填表 ----------
    for spec in payload["tables"]:
        t = find_table(doc, spec["rows"], spec["cols"], spec["sig"])
        if t is None:
            print("!! 未找到表:", spec["sig"], spec["rows"], "x", spec["cols"])
            continue
        if spec.get("add_rows"):
            for _ in range(spec["add_rows"]):
                t.add_row()
        if spec.get("widths_cm"):
            w = spec["widths_cm"]
            for ci in range(min(len(w), len(t.columns))):
                t.columns[ci].width = Cm(w[ci])
            for row in t.rows:
                for ci in range(min(len(w), len(row.cells))):
                    row.cells[ci].width = Cm(w[ci])
        for i, row_vals in enumerate(spec["data"]):
            for j, v in enumerate(row_vals):
                set_cell(t, spec["start_row"] - 1 + i, spec["start_col"] - 1 + j, v,
                         logical=bool(spec.get("logical")))
        print("表已填:", spec["sig"], len(spec["data"]), "行")

    # ---------- 二、过程记录 ----------
    note = payload["process_note"]
    p = find_para(doc, note["after"])
    if p is not None:
        cur = p
        for text in note["paras"]:
            cur = para_after(cur, text, right_cm=note.get("right_cm", 0))
        print("过程记录已补")

    # ---------- 三、问答 ----------
    for item in payload["answers"]:
        p = find_para(doc, item["after"])
        if p is None:
            print("!! 未找到问题:", item["after"])
            continue
        cur = p
        for text in item["paras"]:
            cur = para_after(cur, text, right_cm=item.get("right_cm", 0))
        print("问答已填:", item["after"])

    # ---------- 四、插图 ----------
    for f in payload["figures"]:
        p = find_para(doc, f["anchor"])
        if p is None:
            print("!! 未找到图位:", f["anchor"])
            continue
        for run in list(p.runs):
            run._element.getparent().remove(run._element)
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.first_line_indent = Pt(0)
        p.paragraph_format.space_before = Pt(4)
        p.paragraph_format.space_after = Pt(0)
        p.add_run().add_picture(os.path.join(FIG, f["img"]), width=Cm(f["width_cm"]))
        cap = para_after(p, f["caption"], align=WD_ALIGN_PARAGRAPH.CENTER, indent=0, bold=True)
        para_after(cap, f["note"], align=WD_ALIGN_PARAGRAPH.JUSTIFY, indent=21, size=9.5)
        print("插图完成:", f["anchor"])

    # ---------- 五、结论 ----------
    concl = payload["conclusion"]
    p = find_para(doc, concl["after"])
    if p is not None:
        cur = p
        for text in concl["paras"]:
            cur = para_after(cur, text)
        print("结论已写入")

    # ---------- 六、删除写作提示行 ----------
    for prefix in payload.get("remove_paras", []):
        p = find_para(doc, prefix)
        if p is not None and len(p.text.strip()) < 60:
            p._p.getparent().remove(p._p)
            print("删除提示行:", prefix)

    doc.save(OUT)
    d2 = Document(OUT)
    print("保存完成:", os.path.getsize(OUT), "bytes，段落", len(all_paragraphs(d2)), "表格", len(all_tables(d2)))


if __name__ == "__main__":
    main()
