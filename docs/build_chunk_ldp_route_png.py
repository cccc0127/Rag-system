"""Render the chunk-level LDP technical route as a PPT-ready PNG."""

from pathlib import Path
from io import BytesIO
from PIL import Image, ImageDraw, ImageFont
from matplotlib.mathtext import math_to_image
from matplotlib.font_manager import FontProperties

OUT = Path(__file__).with_name("SAP-RAG_chunk_LDP_技术路线图.png")
W, H = 1920, 1080
REG = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"


def font(size, bold=False):
    return ImageFont.truetype(BOLD if bold else REG, size)


img = Image.new("RGB", (W, H), "#F6F8FB")
d = ImageDraw.Draw(img)


def txt(xy, value, size=18, fill="#334155", bold=False, anchor="la", spacing=6):
    d.multiline_text(xy, value, font=font(size, bold), fill=fill, anchor=anchor,
                     align="center" if anchor.startswith("m") else "left", spacing=spacing)


def formula(xy, value, size=18, fill="#334155", anchor="mm"):
    """Render TeX-like math with real fractions, scripts and Greek letters."""
    buf = BytesIO()
    prop = FontProperties(family="DejaVu Serif", size=size)
    math_to_image(f"${value}$", buf, prop=prop, dpi=100, format="png", color=fill)
    buf.seek(0)
    layer = Image.open(buf).convert("RGBA")
    # math_to_image emits a white canvas; convert it to a transparent overlay.
    pixels = layer.load()
    for py in range(layer.height):
        for px in range(layer.width):
            r, g, b, _ = pixels[px, py]
            pixels[px, py] = (r, g, b, 255 - min(r, g, b))
    x, y = xy
    if anchor == "mm":
        x -= layer.width // 2
        y -= layer.height // 2
    elif anchor == "lm":
        y -= layer.height // 2
    img.paste(layer, (int(x), int(y)), layer)


def card(box, fill, line, title, lines, number=None):
    d.rounded_rectangle(box, radius=15, fill=fill, outline=line, width=3)
    x1, y1, x2, y2 = box
    if number is not None:
        d.ellipse((x1 + 16, y1 + 16, x1 + 58, y1 + 58), fill=line)
        txt((x1 + 37, y1 + 37), str(number), 17, "white", True, "mm")
    txt(((x1 + x2) // 2, y1 + 45), title, 22, "#17243A", True, "ma")
    txt(((x1 + x2) // 2, y1 + 93), lines, 17, "#334155", False, "ma", 12)


def arrow(x1, y, x2):
    d.line((x1, y, x2 - 12, y), fill="#52647A", width=4)
    d.polygon([(x2 - 12, y - 8), (x2, y), (x2 - 12, y + 8)], fill="#52647A")


d.rectangle((0, 0, W, 14), fill="#167C80")
txt((78, 54), "SAP-RAG：No-JL 块级 LDP 技术路线与安全证明边界", 40, "#17243A", True)
txt((80, 108), "目标：在可信数据端随机化每个文本块嵌入，仅向不可信检索服务发布受保护向量索引", 19, "#64748B")
d.line((80, 145, 1840, 145), fill="#D5DCE6", width=2)

d.rounded_rectangle((80, 165, 320, 207), radius=7, fill="#167C80")
txt((200, 186), "一、数据与策略输入", 20, "white", True, "mm")

boxes = [(80,230,340,420),(385,230,670,420),(715,230,1005,420),(1050,230,1405,420),(1450,230,1840,420)]
card(boxes[0], "#EAF0F8", "#3769A5", "文档语义分块", "", 1)
formula((210, 331), r"\mathcal{C}(D)=\{c_1,\ldots,c_m\}", 16)
txt((210, 386), "索引基本单位：chunk\n固定槽位替换便于定义邻接", 17, "#334155", anchor="ma", spacing=9)
card(boxes[1], "#E5F3F2", "#167C80", "隐私风险评估", "", 2)
formula((528, 322), r"r_i\in[0.1,10]", 16)
formula((528, 363), r"s_i=\frac{\operatorname{clip}(r_i)-0.1}{9.9}", 16)
txt((528, 405), "评分表示风险，不直接等于 DP 敏感度", 15, "#334155", anchor="ma")
card(boxes[2], "#E5F3F2", "#167C80", "公开策略分级", "", 3)
formula((860, 326), r"c_i\in\mathcal{X}_k", 17)
formula((860, 363), r"(\varepsilon_k,\delta_k)", 17)
txt((860, 397), "预先声明，同一等级内使用固定参数", 15, "#334155", anchor="ma")
card(boxes[3], "#FFF3D6", "#B67A16", "嵌入与 L2 裁剪", "", 4)
formula((1228, 316), r"\mathbf{v}_i=E(c_i)\in\mathbb{R}^{1024}", 16)
formula((1228, 359), r"\bar{\mathbf{v}}_i=\frac{\mathbf{v}_i}{\max(1,\Vert\mathbf{v}_i\Vert_2/C)}", 16)
formula((1228, 405), r"C=1,\quad\Vert\bar{\mathbf{v}}_i\Vert_2\leq1", 16)
card(boxes[4], "#F9EAE6", "#C95F4B", "块级替换邻接与敏感度", "", 5)
txt((1645, 313), "同等级内任意块替换", 16, "#334155", anchor="ma")
formula((1645, 359), r"\Delta_2=\sup_{c\sim c'}\Vert\bar{\mathbf{v}}(c)-\bar{\mathbf{v}}(c')\Vert_2", 15)
formula((1645, 405), r"\Delta_2\leq2C=2", 17)
for a, b in zip(boxes, boxes[1:]): arrow(a[2] + 3, 325, b[0] - 5)

d.rounded_rectangle((80, 465, 415, 507), radius=7, fill="#3769A5")
txt((247, 486), "二、解析高斯机制与索引发布", 20, "white", True, "mm")

lower = [(80,530,560,742),(605,530,1025,742),(1070,530,1420,742),(1465,530,1840,742)]
card(lower[0], "white", "#3769A5", "6　解析高斯校准", "")
formula((320, 619), r"g(u;\varepsilon_k)=\Phi\!\left(\frac{1}{2u}-\varepsilon_ku\right)", 15)
formula((320, 660), r"-e^{\varepsilon_k}\Phi\!\left(-\frac{1}{2u}-\varepsilon_ku\right)\leq\delta_k", 15)
formula((320, 712), r"\sigma_k=\Delta_2u(\varepsilon_k,\delta_k)", 17)
card(lower[1], "white", "#167C80", "7　每维独立高斯扰动", "")
formula((815, 620), r"\mathbf{Z}_i\sim\mathcal{N}(\mathbf{0},\sigma_k^2\mathbf{I}_{1024})", 17)
formula((815, 665), r"\tilde{\mathbf{v}}_i=\bar{\mathbf{v}}_i+\mathbf{Z}_i", 18)
txt((815, 716), "σₖ 是每个维度实际采样的标准差", 16, "#334155", anchor="ma")
card(lower[2], "white", "#B67A16", "8　归一化与索引", "")
formula((1245, 620), r"\hat{\mathbf{v}}_i=\frac{\tilde{\mathbf{v}}_i}{\Vert\tilde{\mathbf{v}}_i\Vert_2}", 18)
txt((1245, 674), "FAISS / HNSW", 17, "#334155", anchor="ma")
txt((1245, 716), "仅访问受保护向量：DP 后处理", 15, "#334155", anchor="ma")
card(lower[3], "white", "#C95F4B", "9　Top-K 检索", "")
formula((1652, 620), r"\hat{\mathbf{q}}=\frac{E(q)}{\Vert E(q)\Vert_2}", 18)
formula((1652, 672), r"\operatorname{TopK}=\underset{i}{\arg\max}\;\hat{\mathbf{q}}^{\mathsf{T}}\hat{\mathbf{v}}_i", 17)
txt((1652, 716), "索引保证不自动覆盖原始 chunk 和答案", 14, "#334155", anchor="ma")
for a, b in zip(lower, lower[1:]): arrow(a[2] + 3, 636, b[0] - 5)

d.rounded_rectangle((80, 775, 1840, 870), radius=14, fill="#E5F3F2", outline="#167C80", width=3)
txt((112, 798), "候选形式化结论", 20, "#167C80", True)
formula((112, 845), r"\Pr[\mathcal{M}_k(c)\in S]\leq e^{\varepsilon_k}\Pr[\mathcal{M}_k(c')\in S]+\delta_k", 18, "#17243A", "lm")
txt((995, 845), "对所有同等级相邻块", 17, "#334155", anchor="lm")
txt((1748, 823), "块级近似 LDP", 18, "#167C80", True, "mm")

d.rounded_rectangle((80, 900, 1840, 1027), radius=14, fill="#FFF7F5", outline="#C95F4B", width=3)
txt((112, 924), "当前实现与上述证明之间仍需解决的两个断点", 21, "#B94F43", True)
txt((112, 966), "断点 A：风险映射值", 17, "#334155")
formula((290, 978), r"\tilde\Delta_i=0.25+0.25s_i", 14, "#334155", "lm")
txt((510, 966), "尚未证明为敏感度；第一版建议使用", 17, "#334155")
formula((825, 978), r"\Delta_2=2", 14, "#334155", "lm")
txt((1010, 966), "断点 B：", 17, "#334155")
formula((1095, 978), r"\sigma_{\mathrm{actual}}=\sigma_{\mathrm{nom}}\frac{\mathit{utility\_scale}}{\sqrt{d}}", 14, "#334155", "lm")
txt((1470, 966), "与解析校准不一致；需取消缩放或反算真实隐私参数。", 15, "#334155")

txt((80, 1052), "安全边界：保护发布的 chunk 向量索引；查询隐私、访问模式、原始 chunk 返回和最终 LLM 答案需要额外机制。", 15, "#64748B")

img.save(OUT, quality=95)
print(OUT)
