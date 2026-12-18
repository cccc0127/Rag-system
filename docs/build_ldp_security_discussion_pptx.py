"""Generate a concise expert-discussion deck for SAP-RAG LDP analysis."""

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt


ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "SAP-RAG_LDP安全分析与证明_专家讨论版.pptx"

NAVY = "17243A"
INK = "202938"
MUTED = "667085"
BG = "F6F8FB"
WHITE = "FFFFFF"
TEAL = "167C80"
TEAL_LIGHT = "E5F3F2"
BLUE = "3769A5"
BLUE_LIGHT = "EAF0F8"
CORAL = "C95F4B"
CORAL_LIGHT = "F9EAE6"
GOLD = "B67A16"
GOLD_LIGHT = "FFF3D6"
LINE = "D5DCE6"
GREEN = "2F7D57"


def color(hex_value):
    return RGBColor.from_string(hex_value)


def set_bg(slide, fill=BG):
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = color(fill)


def text(slide, value, x, y, w, h, size=15, fill=INK, bold=False,
         align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.TOP, margin=0.06):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.margin_left = Inches(margin)
    tf.margin_right = Inches(margin)
    tf.margin_top = Inches(margin)
    tf.margin_bottom = Inches(margin)
    tf.vertical_anchor = valign
    p = tf.paragraphs[0]
    p.alignment = align
    p.space_after = Pt(0)
    r = p.add_run()
    r.text = value
    r.font.name = "Microsoft YaHei"
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.color.rgb = color(fill)
    return box


def rich_text(slide, runs, x, y, w, h, size=14, fill=INK, margin=0.08):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.clear(); tf.word_wrap = True
    for attr in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, attr, Inches(margin))
    for idx, line in enumerate(runs):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(8)
        p.line_spacing = 1.05
        for part, is_bold, part_color in line:
            r = p.add_run(); r.text = part
            r.font.name = "Microsoft YaHei"; r.font.size = Pt(size)
            r.font.bold = is_bold; r.font.color.rgb = color(part_color or fill)
    return box


def shape(slide, x, y, w, h, fill=WHITE, line=LINE, radius=True):
    kind = MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE
    obj = slide.shapes.add_shape(kind, Inches(x), Inches(y), Inches(w), Inches(h))
    obj.fill.solid(); obj.fill.fore_color.rgb = color(fill)
    obj.line.color.rgb = color(line); obj.line.width = Pt(1)
    return obj


def label(slide, value, x, y, w, fill=TEAL, fg=WHITE):
    shape(slide, x, y, w, 0.34, fill=fill, line=fill)
    text(slide, value, x, y, w, 0.34, size=11, fill=fg, bold=True,
         align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, margin=0.01)


def title(slide, heading, kicker=None, page=None):
    if kicker:
        text(slide, kicker.upper(), 0.62, 0.25, 4.2, 0.25, size=10, fill=TEAL, bold=True)
    text(slide, heading, 0.62, 0.55, 11.9, 0.56, size=27, fill=NAVY, bold=True)
    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.62), Inches(1.17), Inches(12.05), Inches(0.025))
    line.fill.solid(); line.fill.fore_color.rgb = color(LINE); line.line.fill.background()
    if page:
        text(slide, f"{page:02d}", 12.35, 0.27, 0.3, 0.25, size=10, fill=MUTED, align=PP_ALIGN.RIGHT)


def footer(slide, value="SAP-RAG · 专家讨论材料 · 2026-11"):
    text(slide, value, 0.64, 7.13, 8.0, 0.18, size=8, fill=MUTED, margin=0)


def arrow(slide, x1, y1, x2, y2, fill=TEAL, width=1.6):
    conn = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    conn.line.color.rgb = color(fill); conn.line.width = Pt(width)
    conn.line.end_arrowhead = True
    return conn


def add_card_text(slide, heading, body, x, y, w, h, accent=TEAL, fill=WHITE, body_size=13):
    shape(slide, x, y, w, h, fill=fill)
    shape(slide, x, y, 0.07, h, fill=accent, line=accent, radius=False)
    text(slide, heading, x + 0.22, y + 0.16, w - 0.4, 0.36, size=16, fill=accent, bold=True)
    text(slide, body, x + 0.22, y + 0.61, w - 0.42, h - 0.75, size=body_size, fill=INK)


def cover(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6]); set_bg(slide, NAVY)
    shape(slide, 0.66, 0.68, 0.11, 5.86, fill=TEAL, line=TEAL, radius=False)
    label(slide, "EXPERT DISCUSSION", 1.15, 0.78, 2.05, fill=TEAL)
    text(slide, "SAP-RAG 中的 LDP\n安全分析与证明", 1.12, 1.45, 9.7, 1.8, size=38, fill=WHITE, bold=True)
    text(slide, "从工程扰动到可证明隐私：当前断点、技术路线与待确认问题", 1.15, 3.56, 10.7, 0.55, size=20, fill="CFD8E6")
    text(slide, "讨论重点", 1.15, 4.58, 1.2, 0.32, size=12, fill="8FD0CC", bold=True)
    text(slide, "保护对象与相邻关系  |  实际噪声校准  |  个性化预算  |  文档级组合", 1.15, 4.98, 10.7, 0.45, size=16, fill=WHITE)
    text(slide, "基于当前代码与对比论文整理 · 2026-11-01", 1.15, 6.65, 7.3, 0.28, size=11, fill="AAB8CC")


def problem_params(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6]); set_bg(slide)
    title(slide, "用 DP 解决什么问题？参数现在如何设置？", "01 · Problem & Parameters", 2)
    add_card_text(slide, "保护目标", "限制单个文档（或 chunk）变化对已发布向量索引分布的影响，降低向量链接、属性/成员推断和敏感内容定向检索风险。", 0.65, 1.48, 4.05, 2.05, TEAL, TEAL_LIGHT, 14)
    add_card_text(slide, "当前不覆盖", "查询隐私、访问模式、返回明文 chunk、最终 LLM 答案隐私。它们需要 PIR / HE / 访问控制 / 输出 DP 等额外机制。", 0.65, 3.78, 4.05, 2.05, CORAL, CORAL_LIGHT, 14)
    shape(slide, 4.98, 1.48, 7.7, 4.95, fill=WHITE)
    label(slide, "当前代码参数链", 5.25, 1.72, 1.48, fill=BLUE)
    rows = [
        ("敏感度评分", "raw score ∈ [0.1, 10]", "规则 + 可选零样本分类"),
        ("预算映射", "εᵢ = 1.25 + 8.75(1-s)¹·⁵", "实际在 gaussian_noise.py 中计算"),
        ("失败概率", "δ = 10⁻⁵", "全局配置"),
        ("名义敏感度", "Δᵢ = 0.25 + 0.25s", "尚缺邻域推导"),
        ("表示约束", "C = 1；JL: 1024 → 256", "JL ε=0.3；seed=42"),
        ("实际采样", "σsample = σ × 0.01 / √d", "与名义 DP 校准不一致"),
    ]
    y = 2.25
    for i, (a, b, c) in enumerate(rows):
        if i:
            line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(5.25), Inches(y - 0.09), Inches(6.95), Inches(0.012))
            line.fill.solid(); line.fill.fore_color.rgb = color(LINE); line.line.fill.background()
        text(slide, a, 5.25, y, 1.25, 0.32, size=12, fill=MUTED, bold=True)
        text(slide, b, 6.65, y, 2.68, 0.34, size=13, fill=NAVY, bold=True)
        text(slide, c, 9.45, y, 2.75, 0.34, size=11, fill=CORAL if i in (3, 5) else MUTED)
        y += 0.65
    footer(slide)


def route_one(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6]); set_bg(slide)
    title(slide, "技术路线（一）：从文本到可检索的受保护索引", "02 · Engineering Route", 3)
    steps = [
        ("01", "文本分块", "chunk + 来源元数据", BLUE_LIGHT, BLUE),
        ("02", "嵌入表示", "BGE-M3 · 1024 维", BLUE_LIGHT, BLUE),
        ("03", "可选 JL", "公共矩阵 · 256/768 维", TEAL_LIGHT, TEAL),
        ("04", "L2 裁剪", "||x||₂ ≤ C = 1", TEAL_LIGHT, TEAL),
        ("05", "高斯扰动", "按策略分配 (εᵢ,δᵢ)", GOLD_LIGHT, GOLD),
        ("06", "索引检索", "归一化 · HNSW · Top-K", CORAL_LIGHT, CORAL),
    ]
    x = 0.68
    for idx, (num, head, body, fill, accent) in enumerate(steps):
        shape(slide, x, 2.0, 1.78, 2.08, fill=fill, line=accent)
        text(slide, num, x + 0.12, 2.14, 0.42, 0.32, size=11, fill=accent, bold=True)
        text(slide, head, x + 0.13, 2.62, 1.5, 0.38, size=16, fill=NAVY, bold=True, align=PP_ALIGN.CENTER)
        text(slide, body, x + 0.13, 3.17, 1.5, 0.55, size=11, fill=MUTED, align=PP_ALIGN.CENTER)
        if idx < len(steps) - 1:
            arrow(slide, x + 1.82, 3.03, x + 2.13, 3.03, fill=MUTED, width=1.1)
        x += 2.08
    add_card_text(slide, "隐私保证来源", "只有“有界敏感度 + 与实际采样一致的高斯机制”产生 DP 保证。JL 的角色是压缩与效用优化，不应单独被描述为隐私证明。", 0.68, 4.72, 5.95, 1.35, TEAL, WHITE, 13)
    add_card_text(slide, "后处理边界", "归一化、HNSW 建图、ANN 搜索和排序可保留 DP，但前提是它们只访问已随机化结果，不再读取原始向量或私有标签。", 6.85, 4.72, 5.8, 1.35, BLUE, WHITE, 13)
    footer(slide)


def route_two(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6]); set_bg(slide)
    title(slide, "技术路线（二）：把证明拆成 6 个可审计步骤", "03 · Proof Route", 4)
    items = [
        ("1", "保护单元", "chunk / 源文档 / 用户\n必须选定主张对象"),
        ("2", "相邻关系", "替换一个单元，或\n增加/删除一个单元"),
        ("3", "有界域", "||x||₂≤C；替换邻接\n通常给出 Δ₂≤2C"),
        ("4", "机制校准", "公共 JL + 裁剪后\n按真实 σ 解析校准"),
        ("5", "后处理", "归一化、HNSW、\n检索与排序不增隐私损失"),
        ("6", "组合记账", "多 chunk、重复发布、\n更新与多版本索引"),
    ]
    for i, (num, head, body) in enumerate(items):
        col, row = i % 3, i // 3
        x, y = 0.7 + col * 4.18, 1.62 + row * 2.24
        fill = TEAL_LIGHT if row == 0 else BLUE_LIGHT
        accent = TEAL if row == 0 else BLUE
        shape(slide, x, y, 3.78, 1.77, fill=fill, line=accent)
        shape(slide, x + 0.18, y + 0.25, 0.54, 0.54, fill=accent, line=accent)
        text(slide, num, x + 0.18, y + 0.25, 0.54, 0.54, size=16, fill=WHITE, bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, margin=0)
        text(slide, head, x + 0.9, y + 0.22, 2.52, 0.38, size=16, fill=NAVY, bold=True)
        text(slide, body, x + 0.9, y + 0.72, 2.55, 0.76, size=12, fill=INK)
    shape(slide, 0.7, 6.18, 12.0, 0.55, fill=GOLD_LIGHT, line=GOLD)
    text(slide, "建议主命题：外部策略预先给定 (εᵢ,δᵢ)，同一源文档的全部输出作为一个机制分析；避免从私有文本动态决定预算。", 0.92, 6.27, 11.55, 0.34, size=13, fill=GOLD, bold=True, align=PP_ALIGN.CENTER)
    footer(slide)


def proof_gaps(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6]); set_bg(slide)
    title(slide, "当前安全证明的核心困惑：哪些地方还不能下结论？", "04 · Proof Gaps", 5)
    gaps = [
        ("P0", "实际噪声不等于校准噪声", "σ 又乘 0.01/√d；名义 (ε,δ) 不再成立。", CORAL),
        ("P0", "Δᵢ 不是已证明的敏感度", "0.25–0.5 来自评分映射；替换邻接最坏可达 2C。", CORAL),
        ("P1", "数据依赖预算泄露敏感度", "私有文本决定噪声方差；需公开策略、私有选择或新定义。", GOLD),
        ("P1", "“LDP”取决于部署位置", "必须证明随机化在可信端发生，服务器从未见原始表示。", GOLD),
        ("P1", "chunk 级不能直接升级文档级", "同一文档多个相关 chunk 要联合分析或组合记账。", BLUE),
        ("P2", "经验攻击不替代 DP 定理", "链接/属性/成员攻击只能作为验证与风险刻画。", BLUE),
    ]
    y = 1.52
    for sev, head, body, accent in gaps:
        shape(slide, 0.72, y, 12.0, 0.76, fill=WHITE, line=LINE)
        label(slide, sev, 0.92, y + 0.2, 0.55, fill=accent)
        text(slide, head, 1.72, y + 0.13, 3.65, 0.42, size=15, fill=NAVY, bold=True)
        text(slide, body, 5.32, y + 0.13, 6.95, 0.46, size=13, fill=INK)
        y += 0.88
    footer(slide)


def next_steps(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6]); set_bg(slide)
    title(slide, "后续工作：先修证明链，再扩大实验结论", "05 · Next Actions", 6)
    left = [
        [("1  冻结威胁模型", True, TEAL)],
        [("索引发布隐私；明确不覆盖查询、访问模式和答案。", False, INK)],
        [("2  定义文档级邻接", True, TEAL)],
        [("同源 chunk 作为联合输出，明确替换还是增删。", False, INK)],
        [("3  改为策略预声明预算", True, TEAL)],
        [("敏感类别/预算由治理策略公开给定，不由私有内容临时推断。", False, INK)],
    ]
    right = [
        [("4  对齐真实噪声与定理", True, BLUE)],
        [("取消校准后二次缩放，或用实际 σ 反算真实 ε。", False, INK)],
        [("5  补齐敏感度与组合", True, BLUE)],
        [("优先使用 C/2C 全局上界；覆盖多 chunk、更新和重复发布。", False, INK)],
        [("6  实验只报告可审计设置", True, BLUE)],
        [("同时报告真实 ε、δ、σ、维度、NSR 和攻击指标。", False, INK)],
    ]
    shape(slide, 0.7, 1.48, 5.85, 4.95, fill=WHITE)
    label(slide, "定义与机制", 0.98, 1.75, 1.2, fill=TEAL)
    rich_text(slide, left, 1.0, 2.28, 5.15, 3.72, size=14)
    shape(slide, 6.78, 1.48, 5.9, 4.95, fill=WHITE)
    label(slide, "证明与验证", 7.06, 1.75, 1.2, fill=BLUE)
    rich_text(slide, right, 7.08, 2.28, 5.15, 3.72, size=14)
    footer(slide)


def comparisons(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6]); set_bg(slide)
    title(slide, "对比方案：保护位置不同，安全定义不能横向换算", "06 · Related Designs", 7)
    headers = ["方案", "主要机制", "保护对象 / 安全定义", "与本工作的关键差异"]
    widths = [2.2, 3.1, 3.35, 3.35]
    x0, y0 = 0.62, 1.45
    x = x0
    for h, w in zip(headers, widths):
        shape(slide, x, y0, w, 0.55, fill=NAVY, line=NAVY, radius=False)
        text(slide, h, x + 0.04, y0 + 0.08, w - 0.08, 0.34, size=12, fill=WHITE, bold=True, align=PP_ALIGN.CENTER)
        x += w
    rows = [
        ("Private RAG-RP", "共享高斯随机投影；文档与查询同域检索", "经验攻击评估；论文将正式 DP 证明留作未来工作", "适合作为经验 RP 基线；不应填写确定 ε"),
        ("DCPE + DCE", "SAP/DCPE 过滤 + DCE 精确候选重排", "IND-KPA / 已知明文攻击；密码学机密性", "保护数据库与查询向量；不是 DP，安全参数不可数值比较"),
        ("DP(Sparse)VoteRAG", "文档随机分区、token 投票、LimitedDomain、稀疏向量", "知识库对最终生成答案的记录级 DP；预算组合", "保护输出答案，不保护已发布向量索引"),
        ("PIR-RAG", "客户端选簇 + LWE-PIR 下载整簇 + 本地重排", "诚实但好奇服务器下隐藏目标簇/查询意图", "保护查询与访问目标；不限制单文档对索引的影响"),
    ]
    y = 2.0
    for ridx, row in enumerate(rows):
        x = x0; h = 1.02
        bg = WHITE if ridx % 2 == 0 else "F0F3F7"
        for cidx, (value, w) in enumerate(zip(row, widths)):
            shape(slide, x, y, w, h, fill=bg, line=LINE, radius=False)
            text(slide, value, x + 0.09, y + 0.12, w - 0.18, h - 0.2, size=11 if cidx else 12, fill=NAVY if cidx == 0 else INK, bold=(cidx == 0), valign=MSO_ANCHOR.MIDDLE)
            x += w
        y += h
    text(slide, "比较原则：按受保护资产、对手能力、信任假设、泄露面、在线成本和 ANN 支持能力比较，而不是把 ε 与密码学安全参数直接排序。", 0.8, 6.35, 11.7, 0.5, size=12, fill=CORAL, bold=True, align=PP_ALIGN.CENTER)
    footer(slide, "资料：Private RAG-RP (ICLR 2025 Workshop) · PP-ANNS/DCPE+DCE (ICDE 2025) · DPVoteRAG · PIR-RAG")


def questions(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6]); set_bg(slide, NAVY)
    label(slide, "OPEN QUESTIONS", 0.78, 0.58, 1.65, fill=TEAL)
    text(slide, "希望专家重点拍板的 5 个问题", 0.78, 1.18, 10.6, 0.65, size=30, fill=WHITE, bold=True)
    qs = [
        "定位：LDP / 个性化 LDP / 数据拥有者侧输出扰动 DP？",
        "保护单元：源文档替换相邻，还是 chunk 增删相邻？",
        "异质预算：公开策略下采用哪一种个性化 DP 定义？",
        "敏感度：JL 后采用确定性 2C 上界，还是允许高概率界？",
        "效用约束下：ε、δ 的选择依据与可接受范围是什么？",
    ]
    y = 2.15
    for i, q in enumerate(qs, 1):
        shape(slide, 0.82, y, 11.65, 0.72, fill="22334F", line="314663")
        shape(slide, 1.02, y + 0.12, 0.46, 0.46, fill=TEAL, line=TEAL)
        text(slide, str(i), 1.02, y + 0.12, 0.46, 0.46, size=14, fill=WHITE, bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, margin=0)
        text(slide, q, 1.72, y + 0.12, 10.25, 0.46, size=16, fill=WHITE, valign=MSO_ANCHOR.MIDDLE)
        y += 0.85
    text(slide, "目标：先得到一个边界清晰、参数可审计、实现与定理一致的安全主张。", 0.82, 6.72, 11.3, 0.35, size=14, fill="A9DAD7", bold=True, align=PP_ALIGN.CENTER)


def current_system(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6]); set_bg(slide)
    title(slide, "当前系统事实：保护和检索的基本单位是 chunk", "01 · Current System", 2)
    steps = [
        ("完整文档", "读取 PDF / DOCX / TXT", BLUE_LIGHT, BLUE),
        ("语义分块", "默认约 800 字符\n当前未形成真实 overlap", BLUE_LIGHT, BLUE),
        ("逐块评分", "每个 chunk 单独得到\nraw sensitivity score", TEAL_LIGHT, TEAL),
        ("逐块扰动", "每个 chunk 独立计算\nεᵢ、Δ̃ᵢ、σᵢ", GOLD_LIGHT, GOLD),
        ("向量索引", "一条 FAISS 记录\n对应一个 chunk", CORAL_LIGHT, CORAL),
        ("RAG 输出", "原始 chunk 进入 Prompt\n用户主要看到生成答案", CORAL_LIGHT, CORAL),
    ]
    x = 0.68
    for idx, (head, body, fill, accent) in enumerate(steps):
        shape(slide, x, 1.78, 1.78, 1.78, fill=fill, line=accent)
        text(slide, f"{idx + 1:02d}", x + 0.13, 1.9, 0.38, 0.26, size=10, fill=accent, bold=True)
        text(slide, head, x + 0.12, 2.28, 1.52, 0.34, size=15, fill=NAVY, bold=True, align=PP_ALIGN.CENTER)
        text(slide, body, x + 0.12, 2.75, 1.52, 0.52, size=10, fill=MUTED, align=PP_ALIGN.CENTER)
        if idx < len(steps) - 1:
            arrow(slide, x + 1.82, 2.67, x + 2.13, 2.67, fill=MUTED, width=1.1)
        x += 2.08
    add_card_text(slide, "当前最自然的安全主张", "固定公开隐私等级下的 chunk 级近似 LDP：任意一个 chunk 被另一个 chunk 替换时，受保护向量分布近似不可区分。", 0.7, 4.2, 5.85, 1.5, TEAL, WHITE, 14)
    add_card_text(slide, "不能直接扩大的结论", "它不自动等价于源文档级 LDP，也不覆盖原始 chunk、调试 Prompt 或最终答案；一个文档的多个 chunk 需要额外组合分析。", 6.8, 4.2, 5.85, 1.5, CORAL, WHITE, 14)
    shape(slide, 0.7, 6.05, 11.95, 0.55, fill=GOLD_LIGHT, line=GOLD)
    text(slide, "后续分析默认 No-JL：Embedding → L2 裁剪 → 高斯扰动 → 归一化 → FAISS/HNSW。", 0.92, 6.14, 11.5, 0.33, size=13, fill=GOLD, bold=True, align=PP_ALIGN.CENTER)
    footer(slide)


def gaussian_definition(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6]); set_bg(slide)
    title(slide, "标准高斯机制（一）：四个参数分别负责什么？", "02 · Gaussian Mechanism", 3)
    shape(slide, 0.7, 1.47, 5.25, 4.95, fill=WHITE)
    label(slide, "机制", 0.98, 1.75, 0.72, fill=TEAL)
    text(slide, "M(x) = f(x) + N(0, σ²I)", 1.05, 2.32, 4.55, 0.62, size=24, fill=NAVY, bold=True, align=PP_ALIGN.CENTER)
    text(slide, "f(x)：确定性表示函数\nσ：每一个维度实际采样的标准差\nI：各维度使用独立、同方差高斯噪声", 1.08, 3.18, 4.48, 1.34, size=15, fill=INK)
    shape(slide, 1.05, 4.78, 4.52, 1.13, fill=TEAL_LIGHT, line=TEAL)
    text(slide, "总噪声范数约为 σ√d\n但 σ 不能在校准后再除以 √d", 1.22, 4.96, 4.18, 0.73, size=14, fill=TEAL, bold=True, align=PP_ALIGN.CENTER)
    shape(slide, 6.22, 1.47, 6.43, 4.95, fill=WHITE)
    label(slide, "参数关系", 6.5, 1.75, 1.0, fill=BLUE)
    items = [
        ("Δ₂", "由相邻关系和 f 推导的最大 L2 变化；不是普通调参项"),
        ("ε", "允许的隐私损失；越小保护越强"),
        ("δ", "隐私损失超过 ε 的小概率；当前设为 10⁻⁵"),
        ("σ", "真实采样标准差；由 Δ₂、ε、δ 共同校准"),
    ]
    y = 2.3
    for symbol, desc in items:
        shape(slide, 6.52, y, 0.72, 0.55, fill=BLUE_LIGHT, line=BLUE)
        text(slide, symbol, 6.52, y, 0.72, 0.55, size=15, fill=BLUE, bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, margin=0)
        text(slide, desc, 7.48, y + 0.03, 4.78, 0.5, size=13, fill=INK, valign=MSO_ANCHOR.MIDDLE)
        y += 0.82
    text(slide, "核心关系：σ = Δ₂ · u(ε,δ)", 6.55, 5.72, 5.7, 0.42, size=18, fill=CORAL, bold=True, align=PP_ALIGN.CENTER)
    footer(slide)


def gaussian_proof(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6]); set_bg(slide)
    title(slide, "标准高斯机制（二）：为什么它能得到 (ε,δ)-DP？", "03 · Proof Intuition", 4)
    add_card_text(slide, "1  比较相邻输入", "x 与 x′ 的输出分别为同方差高斯：\nN(f(x),σ²I) 与 N(f(x′),σ²I)", 0.7, 1.5, 3.72, 1.55, TEAL, TEAL_LIGHT, 14)
    add_card_text(slide, "2  限制均值距离", "Δ₂ = supₓ~ₓ′ ||f(x)-f(x′)||₂\n均值越近，两个分布越难区分。", 4.8, 1.5, 3.72, 1.55, BLUE, BLUE_LIGHT, 14)
    add_card_text(slide, "3  控制隐私损失", "L(y)=log[p(y|x)/p(y|x′)]\n选择 σ 使 Pr[L>ε]≤δ。", 8.9, 1.5, 3.72, 1.55, GOLD, GOLD_LIGHT, 14)
    arrow(slide, 4.43, 2.26, 4.75, 2.26, MUTED, 1.2)
    arrow(slide, 8.53, 2.26, 8.85, 2.26, MUTED, 1.2)
    shape(slide, 0.7, 3.45, 7.15, 2.45, fill=WHITE)
    label(slide, "解析高斯校准", 0.98, 3.72, 1.3, fill=TEAL)
    text(slide, "g(u;ε) = Φ(1/(2u)-εu)\n          - eᵋ Φ(-1/(2u)-εu) = δ", 1.05, 4.2, 6.4, 0.92, size=19, fill=NAVY, bold=True, align=PP_ALIGN.CENTER)
    text(slide, "先求 u，再令 σ=Δ₂u；证明必须使用真实采样的 σ。", 1.08, 5.3, 6.35, 0.35, size=13, fill=MUTED, align=PP_ALIGN.CENTER)
    shape(slide, 8.15, 3.45, 4.5, 2.45, fill=CORAL_LIGHT, line=CORAL)
    text(slide, "标准定理的三个前提", 8.42, 3.72, 3.95, 0.35, size=16, fill=CORAL, bold=True, align=PP_ALIGN.CENTER)
    text(slide, "① 明确定义 x~x′\n② Δ₂ 是真正的最坏上界\n③ 相邻分布使用校准后的真实 σ", 8.55, 4.3, 3.65, 1.18, size=15, fill=INK)
    footer(slide)


def substitute_current(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6]); set_bg(slide)
    title(slide, "代入当前方案：名义参数是怎样产生的？", "04 · Current Calibration", 5)
    rows = [
        ("chunk 评分", "rᵢ ∈ [0.1,10]", "由 chunk 私有内容计算"),
        ("归一化", "sᵢ=(rᵢ-0.1)/9.9", "sᵢ ∈ [0,1]"),
        ("名义预算", "εᵢ=1.25+8.75(1-sᵢ)¹·⁵", "范围 [1.25,10]"),
        ("名义“敏感度”", "Δ̃ᵢ=0.25+0.25sᵢ", "范围 [0.25,0.5]"),
        ("解析求解", "g(uᵢ;εᵢ)=10⁻⁵", "得到噪声乘子 uᵢ"),
        ("名义标准差", "σnom,i=uᵢΔ̃ᵢ", "若直接采样才对应名义校准"),
    ]
    shape(slide, 0.7, 1.43, 8.25, 5.25, fill=WHITE)
    y = 1.72
    for i, (a, b, c) in enumerate(rows):
        label(slide, str(i + 1), 0.98, y + 0.08, 0.38, fill=TEAL if i < 4 else BLUE)
        text(slide, a, 1.58, y, 1.55, 0.44, size=13, fill=NAVY, bold=True, valign=MSO_ANCHOR.MIDDLE)
        text(slide, b, 3.2, y, 3.18, 0.44, size=14, fill=INK, bold=True, valign=MSO_ANCHOR.MIDDLE)
        text(slide, c, 6.48, y, 2.0, 0.44, size=11, fill=MUTED if i != 3 else CORAL, valign=MSO_ANCHOR.MIDDLE)
        y += 0.78
    shape(slide, 9.25, 1.43, 3.4, 5.25, fill=GOLD_LIGHT, line=GOLD)
    text(slide, "关键判断", 9.62, 1.78, 2.68, 0.4, size=18, fill=GOLD, bold=True, align=PP_ALIGN.CENTER)
    text(slide, "Δ̃ᵢ 不是“区间型敏感度证明”。\n\n它是从评分区间中为每个 chunk 取出的一个具体工程值。\n\n要进入标准高斯定理，必须先证明：\n\n||f(c)-f(c′)||₂ ≤ Δ̃ᵢ", 9.62, 2.48, 2.68, 3.35, size=14, fill=INK, align=PP_ALIGN.CENTER)
    footer(slide)


def actual_mechanism(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6]); set_bg(slide)
    title(slide, "当前实际高斯机制：两个独立差距同时存在", "05 · Actual Mechanism", 6)
    add_card_text(slide, "差距 A：敏感度", "任意 chunk 替换 + 裁剪半径 C=1 时：\n\nΔtrue ≤ 2C = 2\n\n当前 Δ̃ᵢ=0.25～0.5 尚未由相邻关系推导。", 0.7, 1.48, 3.75, 3.22, CORAL, CORAL_LIGHT, 15)
    add_card_text(slide, "差距 B：真实噪声", "No-JL、d=1024 时：\n\nσactual = σnom × 0.01/√1024\n             = σnom / 3200\n\n真实采样远小于解析校准值。", 4.78, 1.48, 3.75, 3.22, CORAL, CORAL_LIGHT, 15)
    add_card_text(slide, "最终实际机制", "Mᵢ(c)=Normalize[\n Clip₁(E(c)) + N(0,σactual,i²I₁₀₂₄)\n]\n\n归一化是后处理；隐私参数由加噪时的真实 σ 决定。", 8.86, 1.48, 3.75, 3.22, BLUE, BLUE_LIGHT, 14)
    shape(slide, 0.7, 5.08, 11.92, 1.25, fill=WHITE, line=LINE)
    text(slide, "例：最高敏感 chunk", 0.98, 5.28, 1.75, 0.34, size=13, fill=NAVY, bold=True)
    text(slide, "εnom=1.25", 2.92, 5.28, 1.35, 0.34, size=14, fill=TEAL, bold=True)
    text(slide, "Δ̃=0.5", 4.42, 5.28, 1.15, 0.34, size=14, fill=TEAL, bold=True)
    text(slide, "σnom≈1.5229", 5.72, 5.28, 1.55, 0.34, size=14, fill=TEAL, bold=True)
    text(slide, "σactual≈0.0004759", 7.45, 5.28, 2.1, 0.34, size=14, fill=CORAL, bold=True)
    text(slide, "⇒ εactual ≠ 1.25", 9.78, 5.28, 2.25, 0.34, size=14, fill=CORAL, bold=True)
    text(slide, "结论：机制仍可分析，但必须用 Δtrue 和 σactual 反求真实 ε；当前名义 ε 不能作为安全结论。", 1.02, 5.78, 11.25, 0.32, size=13, fill=CORAL, bold=True, align=PP_ALIGN.CENTER)
    footer(slide)


def proof_differences(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6]); set_bg(slide)
    title(slide, "标准高斯证明 vs 当前方案：差异究竟在哪里？", "06 · Proof Differences", 7)
    headers = ["证明环节", "标准高斯要求", "当前方案", "需要解决"]
    widths = [2.0, 3.25, 3.35, 3.4]
    rows = [
        ("保护单位", "预先固定相邻关系 x~x′", "代码按 chunk 发布；论文容易表达成文档", "先证明 chunk 级；文档级另做组合"),
        ("敏感度", "Δ₂ 是所有相邻对的确定上界", "Δ̃ᵢ 由内容评分映射，不是距离上界", "取 2C，或重新定义受限邻域"),
        ("噪声方差", "按 σ=Δ₂u(ε,δ) 原样采样", "σ 又乘 0.01/√d", "取消缩放，或反算真实 ε"),
        ("自适应参数", "同一证明内通常比较同方差高斯", "相邻 chunk 可能得到不同 ε 和 σ", "公开分级；或分析异方差隐私损失"),
        ("输出范围", "后续操作只访问 DP 输出", "检索后读取原始 chunk 并进入 Prompt", "定理只覆盖索引，或继续保护内容输出"),
    ]
    x0, y0 = 0.62, 1.42
    x = x0
    for h, w in zip(headers, widths):
        shape(slide, x, y0, w, 0.52, fill=NAVY, line=NAVY, radius=False)
        text(slide, h, x + 0.04, y0 + 0.07, w - 0.08, 0.33, size=12, fill=WHITE, bold=True, align=PP_ALIGN.CENTER)
        x += w
    y = 1.94
    for ridx, row in enumerate(rows):
        x = x0; h = 0.88; bg = WHITE if ridx % 2 == 0 else "EEF2F6"
        for cidx, (value, w) in enumerate(zip(row, widths)):
            shape(slide, x, y, w, h, fill=bg, line=LINE, radius=False)
            text(slide, value, x + 0.08, y + 0.1, w - 0.16, h - 0.16, size=11, fill=NAVY if cidx == 0 else (CORAL if cidx == 2 else INK), bold=(cidx == 0), valign=MSO_ANCHOR.MIDDLE)
            x += w
        y += h
    shape(slide, 0.62, 6.48, 12.0, 0.38, fill=TEAL_LIGHT, line=TEAL)
    text(slide, "难点不在高斯公式本身，而在你的系统能否满足公式的输入条件，并保证代码实际采样与定理参数完全一致。", 0.82, 6.53, 11.6, 0.25, size=12, fill=TEAL, bold=True, align=PP_ALIGN.CENTER)
    footer(slide)


def chunk_document_choice(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6]); set_bg(slide)
    title(slide, "先证明 chunk 级，再研究文档级：为什么这是合理顺序？", "07 · Protection Unit", 8)
    shape(slide, 0.7, 1.45, 5.85, 4.85, fill=TEAL_LIGHT, line=TEAL)
    label(slide, "第一阶段", 1.02, 1.75, 0.95, fill=TEAL)
    text(slide, "固定等级的 chunk 级近似 LDP", 1.02, 2.25, 5.2, 0.44, size=20, fill=NAVY, bold=True, align=PP_ALIGN.CENTER)
    text(slide, "• 与一条索引记录对应一个 chunk 的代码一致\n• 固定等级内采用相同 ε、δ、σ\n• 裁剪半径 C=1，先使用 Δ₂=2\n• FAISS/HNSW 作为后处理\n• 定理只覆盖受保护向量索引", 1.15, 3.0, 4.95, 2.3, size=15, fill=INK)
    shape(slide, 6.8, 1.45, 5.85, 4.85, fill=BLUE_LIGHT, line=BLUE)
    label(slide, "第二阶段", 7.12, 1.75, 0.95, fill=BLUE)
    text(slide, "从 chunk 级提升到文档级", 7.12, 2.25, 5.2, 0.44, size=20, fill=NAVY, bold=True, align=PP_ALIGN.CENTER)
    text(slide, "• 一个文档的多个 chunk 同时改变\n• ε、δ 随发布次数发生组合\n• chunk 数量和边界本身可能泄露\n• 需要固定槽位、联合裁剪或文档级机制\n• 目标是避免简单求和导致效用崩溃", 7.25, 3.0, 4.95, 2.3, size=15, fill=INK)
    text(slide, "这不是降低目标，而是先建立一个真实成立、可复现实验、能够继续扩展的基础定理。", 0.92, 6.55, 11.5, 0.32, size=13, fill=CORAL, bold=True, align=PP_ALIGN.CENTER)
    footer(slide)


def resolution_paths(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6]); set_bg(slide)
    title(slide, "三个可选证明方向：我需要专家确认哪一条？", "08 · Resolution Paths", 9)
    paths = [
        ("A", "标准 chunk-LDP", "Δ₂=2C=2\n敏感评分只决定 εᵢ\nσᵢ=2u(εᵢ,δ)", "最稳、最容易证明；严格噪声可能损害效用", TEAL, TEAL_LIGHT),
        ("B", "邻域受限 LDP", "定义 ||f(c)-f(c′)||≤ρᵢ\n令 Δᵢ=ρᵢ\n仅保护语义邻域内替换", "噪声更小；必须说明保护范围不是任意 chunk", BLUE, BLUE_LIGHT),
        ("C", "异方差自适应机制", "允许相邻 chunk 使用不同 σ\n直接分析高斯分布对的\n最坏隐私损失", "最贴近动态设计；证明和参数审计最困难", GOLD, GOLD_LIGHT),
    ]
    for idx, (mark, head, formula, tradeoff, accent, fill) in enumerate(paths):
        x = 0.7 + idx * 4.08
        shape(slide, x, 1.5, 3.75, 4.95, fill=fill, line=accent)
        shape(slide, x + 0.22, 1.75, 0.55, 0.55, fill=accent, line=accent)
        text(slide, mark, x + 0.22, 1.75, 0.55, 0.55, size=17, fill=WHITE, bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, margin=0)
        text(slide, head, x + 0.92, 1.78, 2.5, 0.45, size=17, fill=NAVY, bold=True)
        shape(slide, x + 0.25, 2.62, 3.25, 1.55, fill=WHITE, line=LINE)
        text(slide, formula, x + 0.42, 2.83, 2.9, 1.14, size=14, fill=INK, bold=True, align=PP_ALIGN.CENTER)
        text(slide, tradeoff, x + 0.42, 4.62, 2.9, 1.02, size=13, fill=accent, bold=True, align=PP_ALIGN.CENTER)
    footer(slide)


def expert_questions_v2(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6]); set_bg(slide, NAVY)
    label(slide, "DECISIONS", 0.78, 0.58, 1.2, fill=TEAL)
    text(slide, "这次讨论希望确定的 5 个技术决策", 0.78, 1.15, 10.7, 0.65, size=30, fill=WHITE, bold=True)
    qs = [
        "第一版定理是否接受固定公开等级下的 chunk 级 LDP？",
        "任意 chunk 替换是否采用 Δ₂=2C，而非评分映射出的 0.25～0.5？",
        "动态敏感度评分应只决定 ε，还是还要定义邻域半径？",
        "是否取消 utility_scale/√d，并以严格校准噪声重新评估效用？",
        "文档级保护采用组合、固定槽位，还是文档级联合裁剪？",
    ]
    y = 2.08
    for i, q in enumerate(qs, 1):
        shape(slide, 0.82, y, 11.65, 0.72, fill="22334F", line="314663")
        shape(slide, 1.02, y + 0.12, 0.46, 0.46, fill=TEAL, line=TEAL)
        text(slide, str(i), 1.02, y + 0.12, 0.46, 0.46, size=14, fill=WHITE, bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, margin=0)
        text(slide, q, 1.72, y + 0.12, 10.2, 0.46, size=16, fill=WHITE, valign=MSO_ANCHOR.MIDDLE)
        y += 0.85
    text(slide, "建议优先路径：A 标准 chunk-LDP → 得到真实定理 → 再扩展文档级与自适应机制。", 0.82, 6.7, 11.3, 0.35, size=14, fill="A9DAD7", bold=True, align=PP_ALIGN.CENTER)


def main():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    cover(prs)
    current_system(prs)
    gaussian_definition(prs)
    gaussian_proof(prs)
    substitute_current(prs)
    actual_mechanism(prs)
    proof_differences(prs)
    chunk_document_choice(prs)
    resolution_paths(prs)
    expert_questions_v2(prs)
    prs.save(OUT)
    print(OUT)


if __name__ == "__main__":
    main()
