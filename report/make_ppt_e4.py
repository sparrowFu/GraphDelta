#!/usr/bin/env python3
"""两页 PPT：第 1 页受控编辑怎么做、怎么验证；第 2 页编辑后的准确率表 + 说明了什么。

同一个布局描述（SLIDES）渲染两份：.pptx（正式产物）和 .png 预览（检查排版用）。
数字来自 code/outputs/<model>/seed_0/tables/e4a_results.csv、e4a_control_results.csv、e4b_probe.csv。
"""
import os
import re

from lxml import etree
from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

HERE = os.path.dirname(os.path.abspath(__file__))
IMG = os.path.normpath(os.path.join(HERE, "..", "code", "docs", "images"))
OUT_PPTX = os.path.join(HERE, "受控编辑实验_两页PPT_2026-12-02.pptx")
PREVIEW_DIR = os.path.join(HERE, "ppt预览")

SW, SH = 13.333, 7.5  # 英寸
FONT = "Microsoft YaHei"

INK, MUTED, ACCENT = "1F2937", "6B7280", "1D4ED8"
PANEL, HEAD, ALT = "F3F4F6", "DBEAFE", "F9FAFB"
GOOD, WHITE, LINE = "047857", "FFFFFF", "D1D5DB"
B = dict(bold=True)


def I(name):
    return os.path.join(IMG, name)


# 坐标单位：英寸。text 的 paras = [[(文字, 样式), ...], ...]
SLIDES = []

# ======================= 第 1 页：怎么改、怎么验证 =======================
SLIDES.append([
    dict(t="text", x=0.5, y=0.3, w=12.33, h=0.6, size=26, color=INK,
         paras=[[("受控编辑实验：同一场景只改一处", B)]]),
    dict(t="text", x=0.5, y=0.9, w=12.33, h=0.35, size=13, color=MUTED,
         paras=[[("Blender 按固定规格渲染，只改一处结构，其余全部不变；三个冻结模型，不训练", {})]]),

    # ① 颜色归属交换
    dict(t="rect", x=0.5, y=1.45, w=6.15, h=3.35, fill=PANEL),
    dict(t="text", x=0.72, y=1.55, w=5.7, h=0.4, size=16, color=ACCENT, paras=[[("① 颜色归属交换", B)]]),
    dict(t="img", path=I("e4_binding_before.png"), x=0.72, y=2.0, w=1.40, h=0.93),
    dict(t="img", path=I("e4_binding_swap.png"), x=2.22, y=2.0, w=1.40, h=0.93),
    dict(t="img", path=I("e4_binding_recolor.png"), x=3.72, y=2.0, w=1.40, h=0.93),
    dict(t="img", path=I("e4_binding_jpeg.png"), x=5.22, y=2.0, w=1.40, h=0.93),
    dict(t="text", x=0.72, y=2.95, w=5.9, h=0.28, size=11, color=MUTED,
         cols=[0, 1.5, 3.0, 4.5], cw=1.4, texts=[["before"], ["swap"], ["recolor（对照）"], ["jpeg（对照）"]]),
    dict(t="text", x=0.72, y=3.35, w=5.75, h=1.3, size=12.5, color=INK, space_after=5,
         paras=[
             [("before：", B), ("蓝立方体 + 黄球　→　", {}), ("swap：", B), ("两物体颜色互换", {})],
             [("T0 = “a blue cube and a yellow sphere”", {}), ("　　", {}), ("T1 = “a yellow cube and a blue sphere”", {})],
             [("两句用的词完全相同，只是归属换了", dict(color=MUTED))],
         ]),

    # ② 左右关系反转
    dict(t="rect", x=6.85, y=1.45, w=5.98, h=3.35, fill=PANEL),
    dict(t="text", x=7.1, y=1.55, w=5.5, h=0.4, size=16, color=ACCENT, paras=[[("② 左右关系反转", B)]]),
    dict(t="img", path=I("e4_relation_before.png"), x=7.45, y=2.0, w=1.5, h=1.0),
    dict(t="img", path=I("e4_relation_flip.png"), x=9.10, y=2.0, w=1.5, h=1.0),
    dict(t="img", path=I("e4_relation_translate.png"), x=10.75, y=2.0, w=1.5, h=1.0),
    dict(t="text", x=7.45, y=3.02, w=4.8, h=0.28, size=11, color=MUTED,
         cols=[0, 1.65, 3.3], cw=1.5, texts=[["before"], ["flip"], ["translate（对照）"]]),
    dict(t="text", x=7.1, y=3.35, w=5.5, h=1.3, size=12.5, color=INK, space_after=5,
         paras=[
             [("before：", B), ("立方体在圆柱体左边　→　", {}), ("flip：", B), ("立方体移到右边", {})],
             [("T0 = “the cube is to the left of the cylinder”", {})],
             [("T1 = “the cube is to the right of the cylinder”，词集不变", {})],
         ]),

    # 怎么验证
    dict(t="rect", x=0.5, y=5.05, w=12.33, h=1.97, fill=PANEL),
    dict(t="text", x=0.72, y=5.15, w=12, h=0.4, size=16, color=ACCENT,
         paras=[[("怎么验证：2×2 相似度矩阵 → 配对准确率", B)]]),
    dict(t="table", x=0.75, y=5.65, w=4.1, col_w=[1.2, 1.45, 1.45], row_h=[0.42, 0.42, 0.42], head_fill=HEAD, size=11,
         rows=[
             [[("", {})], [("T0（before 真句）", {})], [("T1（after 真句）", {})]],
             [[("I0 = before 图", B)], [("S00 应最大", dict(bold=True, color=GOOD))], [("S01", dict(color=MUTED))]],
             [[("I1 = after 图", B)], [("S10", dict(color=MUTED))], [("S11 应最大", dict(bold=True, color=GOOD))]],
         ]),
    dict(t="text", x=5.2, y=5.62, w=7.4, h=1.35, size=12.5, color=INK, space_after=5,
         paras=[
             [("配对准确率：", B), ("before 图在 T0/T1 里选 T0，after 图选 T1；两句反过来也各选对图；四项全对算这一对正确", {})],
             [("评测范围：", B), ("每个家族按场景 60/20/20 划分，只在留出 20% 场景上报数", {})],
         ]),
])

# ======================= 第 2 页：准确率 + 说明了什么 =======================
SLIDES.append([
    dict(t="text", x=0.5, y=0.3, w=12.33, h=0.6, size=26, color=INK,
         paras=[[("编辑后的准确率", B)]]),
    dict(t="text", x=0.5, y=0.9, w=12.33, h=0.35, size=13, color=MUTED,
         paras=[[("留出场景上的配对准确率，括号内为随机参考线", {})]]),
    dict(t="table", x=0.5, y=1.5, w=12.33, col_w=[3.53, 2.9, 2.9, 3.0],
         row_h=[0.55, 0.65, 0.65, 0.65], head_fill=HEAD, size=14,
         rows=[
             [[("", {})], [("ViT-L/14", {})], [("ViT-B/32", {})], [("SigLIP2-so400m", {})]],
             [[("颜色归属交换", B)], [("4.7%", B), ("（8.0%）", dict(color=MUTED, size=11))],
              [("4.0%", B), ("（5.0%）", dict(color=MUTED, size=11))],
              [("31.1%", B), ("（18.7%）", dict(color=MUTED, size=11))]],
             [[("左右反转", B)], [("1.6%", B), ("（3.2%）", dict(color=MUTED, size=11))],
              [("0.9%", B), ("（6.4%）", dict(color=MUTED, size=11))],
              [("0.3%", B), ("（0.1%）", dict(color=MUTED, size=11))]],
             [[("换色（对照）", B)], [("92.6%", B)], [("99.6%", B)], [("91.8%", B)]],
         ]),
    dict(t="text", x=0.5, y=4.1, w=12.33, h=0.35, size=11, color=MUTED,
         paras=[[("随机参考线：同一场景内把 before/after 标签置换 1,000 次得到的准确率；换色对照的参考线约 46–50%", {})]]),

    dict(t="text", x=0.5, y=4.65, w=12.33, h=0.45, size=18, color=ACCENT, paras=[[("说明了什么", B)]]),
    dict(t="text", x=0.5, y=5.2, w=12.33, h=2.0, size=14, color=INK, space_after=8,
         paras=[
             [("1. 换色能分（92–99.6%），颜色归属交换和左右反转分不开（≤31%）：", B),
              ("模型的整体打分只认句子里的词，不认词怎么组合", {})],
             [("2. 编辑前后的差别其实留在特征里", B), ("（线性分类器能分出 93–99%），只是匹配打分没用上", {})],
             [("3. SigLIP2 在交换任务上显著高于随机，两个 CLIP 低于随机；", B), ("主实验选 SigLIP2 做骨干", {})],
         ]),
])


# ---------------------------------------------------------------------------
# 渲染 pptx
# ---------------------------------------------------------------------------
def _set_ea(run):
    rPr = run._r.get_or_add_rPr()
    latin = rPr.find(qn("a:latin"))
    ea = rPr.find(qn("a:ea"))
    if ea is None:
        ea = etree.SubElement(rPr, qn("a:ea"))
        if latin is not None:
            latin.addnext(ea)
    ea.set("typeface", FONT)


def _fill_para(p, para, default_size, default_color, align):
    p.alignment = {"l": PP_ALIGN.LEFT, "c": PP_ALIGN.CENTER, "r": PP_ALIGN.RIGHT}[align]
    for text, st in para:
        r = p.add_run()
        r.text = text
        f = r.font
        f.size = Pt(st.get("size", default_size))
        f.bold = st.get("bold", False)
        f.color.rgb = RGBColor.from_string(st.get("color", default_color))
        f.name = FONT
        _set_ea(r)


def _textbox(s, x, y, w, h):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Inches(0.03)
    tf.vertical_anchor = MSO_ANCHOR.TOP
    return tf


def render_pptx(path, slides=SLIDES):
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(SW), Inches(SH)
    blank = prs.slide_layouts[6]
    for elems in slides:
        s = prs.slides.add_slide(blank)
        for e in elems:
            if e["t"] == "rect":
                shp = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(e["x"]), Inches(e["y"]), Inches(e["w"]), Inches(e["h"]))
                shp.fill.solid()
                shp.fill.fore_color.rgb = RGBColor.from_string(e["fill"])
                shp.line.fill.background()
                shp.shadow.inherit = False
            elif e["t"] == "img":
                s.shapes.add_picture(e["path"], Inches(e["x"]), Inches(e["y"]), Inches(e["w"]), Inches(e["h"]))
            elif e["t"] == "text":
                if e.get("cols"):
                    for cx, txt in zip(e["cols"], e["texts"]):
                        tf = _textbox(s, e["x"] + cx, e["y"], e["cw"], e["h"])
                        _fill_para(tf.paragraphs[0], [(txt[0], {})], e["size"], e["color"], "c")
                    continue
                tf = _textbox(s, e["x"], e["y"], e["w"], e["h"])
                for i, para in enumerate(e["paras"]):
                    p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
                    if "space_after" in e:
                        p.space_after = Pt(e["space_after"])
                    _fill_para(p, para, e["size"], e["color"], e.get("align", "l"))
            elif e["t"] == "table":
                nrow, ncol = len(e["rows"]), len(e["col_w"])
                shp = s.shapes.add_table(nrow, ncol, Inches(e["x"]), Inches(e["y"]), Inches(e["w"]), Inches(sum(e["row_h"])))
                tbl = shp.table
                tblPr = tbl._tbl.tblPr
                tblPr.set("firstRow", "1"); tblPr.set("bandRow", "0")
                for j, cw in enumerate(e["col_w"]):
                    tbl.columns[j].width = Inches(cw)
                for i, rh in enumerate(e["row_h"]):
                    tbl.rows[i].height = Inches(rh)
                for i, row in enumerate(e["rows"]):
                    for j, runs in enumerate(row):
                        cell = tbl.cell(i, j)
                        cell.margin_left = cell.margin_right = Inches(0.1)
                        cell.margin_top = cell.margin_bottom = Inches(0.03)
                        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
                        cell.fill.solid()
                        cell.fill.fore_color.rgb = RGBColor.from_string(e["head_fill"] if i == 0 else (WHITE if i % 2 else ALT))
                        cell.text_frame.word_wrap = True
                        _fill_para(cell.text_frame.paragraphs[0], runs, e["size"], INK, "l")
    prs.save(path)


# ---------------------------------------------------------------------------
# 渲染 PNG 预览（PIL，只用来检查排版；粗体按段落判断，和 pptx 不完全一致）
# ---------------------------------------------------------------------------
SCALE = 110


def _font(size_pt, bold=False):
    return ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-%s.ttc" % ("Bold" if bold else "Regular"),
                              int(size_pt * SCALE / 72))


_TOKEN = re.compile(r"[A-Za-z0-9_\-\.\%/\+\-×=·:;,\(\)\[\]“”\"']+|\s+|.", re.S)


def _wrap(d, text, font, max_w):
    lines, cur = [], ""
    for tok in _TOKEN.findall(text):
        if d.textlength(cur + tok, font=font) <= max_w or not cur:
            cur += tok
        else:
            lines.append(cur.rstrip()); cur = tok.lstrip()
    if cur:
        lines.append(cur.rstrip())
    return lines


def _hex(c):
    return tuple(int(c[i:i + 2], 16) for i in (0, 2, 4))


def render_preview(path, elems):
    W, H = int(SW * SCALE), int(SH * SCALE)
    im = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(im)
    px = lambda v: int(v * SCALE)
    for e in elems:
        if e["t"] == "rect":
            d.rectangle([px(e["x"]), px(e["y"]), px(e["x"] + e["w"]), px(e["y"] + e["h"])], fill=_hex(e["fill"]))
        elif e["t"] == "img":
            pic = Image.open(e["path"]).convert("RGB").resize((px(e["w"]), px(e["h"])), Image.LANCZOS)
            im.paste(pic, (px(e["x"]), px(e["y"])))
            d.rectangle([px(e["x"]), px(e["y"]), px(e["x"] + e["w"]), px(e["y"] + e["h"])], outline=_hex(LINE))
        elif e["t"] == "text":
            if e.get("cols"):
                f = _font(e["size"])
                for cx, txt in zip(e["cols"], e["texts"]):
                    w = d.textlength(txt[0], font=f)
                    d.text((px(e["x"] + cx) + (px(e["cw"]) - w) / 2, px(e["y"])), txt[0], font=f, fill=_hex(e["color"]))
                continue
            y = px(e["y"])
            for para in e["paras"]:
                plain = "".join(t for t, _ in para)
                f = _font(e["size"], any(st.get("bold") for _, st in para))
                lh = int(e["size"] * 1.3 * SCALE / 72)
                for line in _wrap(d, plain, f, px(e["w"]) - 6):
                    if y + lh > px(e["y"] + e["h"]) + 2:
                        d.rectangle([px(e["x"]), y, px(e["x"] + e["w"]), y + lh], fill=_hex("B91C1C"))
                    d.text((px(e["x"]) + 3, y), line, font=f, fill=_hex(e["color"]))
                    y += lh
                y += int(e.get("space_after", 0) * SCALE / 72)
        elif e["t"] == "table":
            y = px(e["y"])
            xs = [px(e["x"])]
            for cw in e["col_w"]:
                xs.append(xs[-1] + px(cw))
            for i, row in enumerate(e["rows"]):
                cells = []
                for j, runs in enumerate(row):
                    plain = "".join(t for t, _ in runs)
                    f = _font(max(st.get("size", e["size"]) for _, st in runs))
                    cells.append((f, _wrap(d, plain, f, xs[j + 1] - xs[j] - 2 * px(0.1))))
                lh = int(e["size"] * 1.2 * SCALE / 72)
                rh = max(px(e["row_h"][i]), lh * max(len(l) for _, l in cells) + 2 * px(0.03))
                for j, (f, lines) in enumerate(cells):
                    d.rectangle([xs[j], y, xs[j + 1], y + rh], fill=_hex(e["head_fill"] if i == 0 else (WHITE if i % 2 else ALT)), outline=_hex(LINE))
                    ty = y + (rh - lh * len(lines)) / 2
                    for line in lines:
                        d.text((xs[j] + px(0.1), ty), line, font=f, fill=_hex(INK))
                        ty += lh
                y += rh
    im.save(path)


if __name__ == "__main__":
    render_pptx(OUT_PPTX)
    print("pptx ->", OUT_PPTX)
    os.makedirs(PREVIEW_DIR, exist_ok=True)
    for k, elems in enumerate(SLIDES, 1):
        p = os.path.join(PREVIEW_DIR, "第%d页预览.png" % k)
        render_preview(p, elems)
        print("preview ->", p)
