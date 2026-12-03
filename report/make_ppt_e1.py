#!/usr/bin/env python3
"""两页 PPT：初步预实验 E1。第 1 页怎么出题、怎么算；第 2 页 E1 准确率表 + 说明了什么。

渲染函数复用 make_ppt_e4.py。数字来自 code/outputs/<model>/seed_{0,1,2}/tables/e1_results.csv、
e1_acc_by_pos_value.csv（三次抽样平均，与 analysis/预实验分析报告_平衡采样_2026-11-03.md 一致）。
"""
import os

from make_ppt_e4 import ACCENT, ALT, B, HEAD, I, INK, MUTED, PANEL, PREVIEW_DIR, HERE, render_pptx, render_preview

OUT_PPTX = os.path.join(HERE, "初步预实验E1_两页PPT_2026-12-02.pptx")

SLIDES = []

# ======================= 第 1 页：怎么出题、怎么算 =======================
SLIDES.append([
    dict(t="text", x=0.5, y=0.3, w=12.33, h=0.6, size=26, color=INK,
         paras=[[("初步预实验 E1：一张图配两句描述，看模型选哪句", B)]]),
    dict(t="text", x=0.5, y=0.9, w=12.33, h=0.35, size=13, color=MUTED,
         paras=[[("公开数据 CLEVR、PUG:SPAR，带完整标注，可自动出题并验证真假；三个冻结模型，不训练", {})]]),

    # ① CLEVR
    dict(t="rect", x=0.5, y=1.4, w=6.15, h=4.3, fill=PANEL),
    dict(t="text", x=0.72, y=1.5, w=5.7, h=0.4, size=15, color=ACCENT,
         paras=[[("① CLEVR：同一张图，六类因素各出一对句子", B)]]),
    dict(t="img", path=I("e1_clevr_example.png"), x=0.72, y=1.95, w=1.5, h=1.0),
    dict(t="text", x=2.4, y=1.95, w=4.0, h=1.0, size=10.5, color=MUTED, space_after=2,
         paras=[
             [("CLEVR_val_000000", dict(bold=True, color=INK))],
             [("场景里 5 个物体：大的棕色橡胶圆柱、大的灰色橡胶立方体、小的绿色橡胶圆柱、大的紫色金属球、小的灰色金属立方体", {})],
         ]),
    dict(t="table", x=0.72, y=3.05, w=5.75, col_w=[0.7, 2.55, 2.5],
         row_h=[0.3, 0.32, 0.32, 0.32, 0.32, 0.45, 0.32], head_fill=HEAD, size=10,
         rows=[
             [[("因素", {})], [("正例（真）", {})], [("负例（假）", {})]],
             [[("形状", B)], [("a large gray rubber cube", {})], [("a large gray rubber cylinder", {})]],
             [[("颜色", B)], [("a large gray rubber cube", {})], [("a large red rubber cube", {})]],
             [[("大小", B)], [("a large gray rubber cube", {})], [("a small gray rubber cube", {})]],
             [[("材质", B)], [("a large gray rubber cube", {})], [("a large gray metal cube", {})]],
             [[("关系", B)], [("a gray cube is left of a purple sphere", {})], [("a gray cube is right of a purple sphere", {})]],
             [[("归属", B)], [("a gray cube and a purple sphere", {})], [("a purple cube and a gray sphere", {})]],
         ]),

    # ② SPAR
    dict(t="rect", x=6.85, y=1.4, w=5.98, h=4.3, fill=PANEL),
    dict(t="text", x=7.1, y=1.5, w=5.5, h=0.4, size=15, color=ACCENT,
         paras=[[("② PUG:SPAR：同一张图，四类因素", B)]]),
    dict(t="img", path=I("e1_spar_example.png"), x=7.1, y=1.95, w=1.5, h=1.5),
    dict(t="text", x=8.75, y=1.95, w=3.9, h=1.5, size=10.5, color=MUTED, space_after=2,
         paras=[
             [("pug_spar_006002", dict(bold=True, color=INK))],
             [("arena 场景，左边蓝色贴图的 BlackRockFish，右边红色贴图的 WhiteShark", {})],
         ]),
    dict(t="table", x=7.1, y=3.55, w=5.5, col_w=[0.85, 2.35, 2.3],
         row_h=[0.3, 0.4, 0.45, 0.45, 0.45], head_fill=HEAD, size=10,
         rows=[
             [[("因素", {})], [("正例（真）", {})], [("负例（假）", {})]],
             [[("动物身份", B)], [("a BlackRockFish and a WhiteShark", {})], [("a BlackRockFish and a Squirrel", {})]],
             [[("方位词", B)], [("the BlackRockFish is left of the WhiteShark", {})], [("the BlackRockFish is right of the WhiteShark", {})]],
             [[("纹理归属", B)], [("a blue BlackRockFish and a red WhiteShark", {})], [("a red BlackRockFish and a blue WhiteShark", {})]],
             [[("对象顺序", B)], [("the BlackRockFish is left of the WhiteShark", {})], [("the WhiteShark is left of the BlackRockFish", {})]],
         ]),

    # 怎么算
    dict(t="rect", x=0.5, y=5.9, w=12.33, h=1.25, fill=PANEL),
    dict(t="text", x=0.72, y=5.97, w=12, h=0.4, size=15, color=ACCENT, paras=[[("怎么算", B)]]),
    dict(t="text", x=0.72, y=6.35, w=11.9, h=0.75, size=12, color=INK, space_after=3,
         paras=[
             [("两句分别和图算相似度，真句分数更高算对，平局记错；", {}), ("50% 是随机线", dict(bold=True))],
             [("每类题 2,000 道，按正确答案的取值分层等额（如“大”“小”各 1,000，让“永远选某个词”的策略期望正好 50%）；换三次抽样检查结果是否稳定", {})],
         ]),
])

# ======================= 第 2 页：准确率 + 说明了什么 =======================
W = dict(bold=True)  # 加粗 = 置信区间含 50%
SLIDES.append([
    dict(t="text", x=0.5, y=0.3, w=12.33, h=0.6, size=26, color=INK, paras=[[("E1 准确率", B)]]),
    dict(t="text", x=0.5, y=0.9, w=12.33, h=0.35, size=13, color=MUTED, paras=[[("三次抽样平均；50% 为随机线", {})]]),
    dict(t="table", x=0.5, y=1.4, w=7.8, col_w=[2.4, 1.8, 1.8, 1.8],
         row_h=[0.42] + [0.38] * 10, head_fill=HEAD, size=12.5,
         rows=[
             [[("数据集 / 题型", {})], [("ViT-B/32", {})], [("ViT-L/14", {})], [("SigLIP2", {})]],
             [[("CLEVR / 形状", {})], [("59.7%", {})], [("57.5%", {})], [("63.9%", {})]],
             [[("CLEVR / 颜色", {})], [("70.5%", {})], [("68.3%", {})], [("69.3%", {})]],
             [[("CLEVR / 大小", W)], [("50.0%", W)], [("50.0%", W)], [("50.1%", W)]],
             [[("CLEVR / 材质", {})], [("52.7%", {})], [("57.5%", {})], [("59.8%", {})]],
             [[("CLEVR / 空间关系", W)], [("51.2%", W)], [("51.3%", W)], [("50.3%", W)]],
             [[("CLEVR / 颜色归属", W)], [("49.8%", W)], [("49.5%", W)], [("51.5%", W)]],
             [[("SPAR / 动物身份", {})], [("74.9%", {})], [("88.7%", {})], [("99.0%", {})]],
             [[("SPAR / 方位词", W)], [("50.0%", W)], [("48.9%", W)], [("50.3%", W)]],
             [[("SPAR / 纹理归属", W)], [("39.9%", W)], [("50.7%", W)], [("52.9%", W)]],
             [[("SPAR / 对象顺序", W)], [("48.1%", W)], [("45.6%", W)], [("50.8%", W)]],
         ]),
    dict(t="text", x=0.5, y=5.75, w=7.8, h=0.7, size=11, color=MUTED,
         paras=[[("加粗 = 三次抽样的置信区间都包含 50%，没有稳定超过随机。SPAR 纹理归属 ViT-B/32（39.9%）和对象顺序 ViT-L/14（45.6%）三次区间都低于 50%", {})]]),

    dict(t="text", x=8.6, y=1.35, w=4.25, h=0.45, size=18, color=ACCENT, paras=[[("说明了什么", B)]]),
    dict(t="text", x=8.6, y=1.9, w=4.25, h=4.9, size=12.5, color=INK, space_after=8,
         paras=[
             [("1. 颜色、形状、动物身份明显高于随机；", B),
              ("大小、空间关系、颜色归属、方位词、对象顺序都在 50% 左右，和随机猜一样", {})],
             [("2. 50% 不是随机猜，是固定偏好：", B),
              ("拆开看，大小题三个模型几乎 100% 选“小”；左右题 ViT-B/32 几乎总选“左”，ViT-L/14 几乎总选“右”", {})],
             [("3. 认得出物体，不等于知道颜色属于谁：", B), ("SigLIP2 动物身份 99%，颜色归属仍 51.5%", {})],
             [("4. ", B), ("问题确认存在，但公开数据查不出原因，所以做受控编辑实验（E4）", {})],
         ]),
])

if __name__ == "__main__":
    render_pptx(OUT_PPTX, SLIDES)
    print("pptx ->", OUT_PPTX)
    os.makedirs(PREVIEW_DIR, exist_ok=True)
    for k, elems in enumerate(SLIDES, 1):
        p = os.path.join(PREVIEW_DIR, "E1_第%d页预览.png" % k)
        render_preview(p, elems)
        print("preview ->", p)
