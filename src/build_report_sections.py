"""把报告内容拆成若干片段 docx，供 Word 的 InsertFile 插入到实验报告模板的对应位置。

设计原则：
1. 每个片段只对应模板里的一个插入点，插入顺序由 insert_plan.json 描述；
2. 所有文字直接写 run 级格式（宋体 10.5pt），不依赖源文档样式表；
3. 表格统一 Table Grid、9pt、表头加粗、列宽按单元格可用宽度 14cm 分配。
"""
import json
import os

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

FIG = r"D:\自然语言处理大作业\任务一\figures"
OUT = os.path.join(os.environ["TEMP"], "sections")
os.makedirs(OUT, exist_ok=True)

FONT = "宋体"
BODY_PT = 10.5
TABLE_PT = 9


def _set_run(run, size=BODY_PT, bold=False, font=FONT):
    run.font.name = font
    run.font.size = Pt(size)
    run.font.bold = bold
    run._element.rPr.rFonts.set(qn("w:eastAsia"), font)


def new_doc():
    d = Document()
    st = d.styles["Normal"]
    st.font.name = FONT
    st.font.size = Pt(BODY_PT)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
    pf = st.paragraph_format
    pf.space_before = Pt(0)
    pf.space_after = Pt(0)
    pf.line_spacing = 1.0
    return d


def para(d, text, indent=True, bold=False, align="left", size=BODY_PT, after=0, font=FONT):
    p = d.add_paragraph()
    p.alignment = {
        "left": WD_ALIGN_PARAGRAPH.LEFT,
        "justify": WD_ALIGN_PARAGRAPH.JUSTIFY,
        "center": WD_ALIGN_PARAGRAPH.CENTER,
    }[align]
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(after)
    p.paragraph_format.line_spacing = 1.0
    if indent:
        p.paragraph_format.first_line_indent = Pt(21)
    r = p.add_run(text)
    _set_run(r, size=size, bold=bold, font=font)
    return p


def caption(d, text, after=3):
    p = para(d, text, indent=False, bold=True, align="center", after=after)
    return p


def table(d, rows, widths, header=True, size=TABLE_PT):
    t = d.add_table(rows=len(rows), cols=len(rows[0]))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    for ri, row in enumerate(rows):
        for ci, val in enumerate(row):
            cell = t.cell(ri, ci)
            cell.width = Cm(widths[ci])
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.0
            r = p.add_run(str(val))
            _set_run(r, size=size, bold=(header and ri == 0))
    for ci, w in enumerate(widths):
        for cell in t.columns[ci].cells:
            cell.width = Cm(w)
    # 表后留一点空隙
    sp = d.add_paragraph()
    sp.paragraph_format.space_after = Pt(0)
    sp.paragraph_format.line_spacing = 1.0
    for r in sp.runs:
        _set_run(r)
    return t


def figure(d, img, cap, width=12.0, note=None):
    p = d.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(3)
    p.paragraph_format.space_after = Pt(0)
    p.add_run().add_picture(os.path.join(FIG, img), width=Cm(width))
    caption(d, cap, after=3)
    if note:
        para(d, note, indent=True, size=9.5, align="justify", after=6)


# ---------------------------------------------------------------- 片段定义
def sec_labels():
    """插在「细粒度输出」条目之后：标签映射与分布。"""
    d = new_doc()
    para(d, "数据文件中同时提供两层标注：clarity_label 为三档高层标签，evasion_label 为九类细粒度标签，"
            "后者是前者的上层归并。本实验以交叉表核验映射的唯一性（每一行只有一个非零值），"
            "结果如下表。", align="justify")
    para(d, "需要说明一处与课堂讲义的差异：讲义将 Implicit（隐性回答）归入明确回答，"
            "而 QEvasion 原文与数据实际标注均将其归入含糊回避——训练集中 488 条 Implicit "
            "全部标注为 Ambivalent。本实验以数据实际取值为准，并以此作为全部模型训练与评估的依据。",
         align="justify")
    caption(d, "表　三档标签与九类标签的映射关系及训练集分布", after=3)
    table(d, [
        ["高层标签", "对应九类标签", "训练集样本数"],
        ["Clear Reply（明确回答）", "Explicit", "1052（30.5%）"],
        ["Ambivalent（含糊回避）", "Implicit、General、Partial/half-answer、Dodging、Deflection",
         "2040（59.2%）"],
        ["Clear Non-Reply（拒绝回答）", "Clarification、Declining to answer、Claims ignorance",
         "356（10.3%）"],
    ], widths=[3.6, 7.4, 3.0])
    return d


def sec_method():
    """插在「方法、步骤：」之后：建模思路与复现说明。"""
    d = new_doc()
    para(d, "本实验构建四级模型梯队，每一级都在检验上一级缺了什么：M0 为不训练模型的多数类基线，"
            "用于给出参照系；M1 为 TF-IDF + 逻辑回归，检验按词频统计能到什么水平；M2 为冻结句向量 "
            "+ 逻辑回归，检验预训练语义表示的作用；M3 为 RoBERTa 句对微调，检验在任务数据上继续"
            "调整参数的效果。四级的递进关系构成本实验的主线。", align="justify")
    para(d, "需要强调的是，本任务的判断依据不在单个句子内部，而在问句与答句之间：同一句"
            "“我们重视教育质量”，被问及“学费是否上涨”时属回避，被问及“办学理念”时属明确回答。"
            "因此所有模型的输入均为文本对，而非单句。", align="justify")
    para(d, "全部实验固定随机种子（Python、NumPy、PyTorch、CUDA 四层），数据首次读取后缓存为本地文件，"
            "后续实验完全离线运行；每步产出的预测文件、指标文件与图表按模型名归档，互不覆盖。"
            "清空输出目录后依次执行 step0～step5 可完整重建全部结果，复现流程见后文说明。", align="justify")
    return d


def sec_table1():
    d = new_doc()
    table(d, [
        ["数据划分", "样本数", "缺失样本", "空文本", "完全重复", "平均问题长度", "平均回答长度", "最长回答"],
        ["train", "3448", "0", "0", "76", "14.5", "293.6", "2117"],
        ["test", "308", "0", "0", "0", "15.3", "326.3", "1309"],
    ], widths=[1.9, 1.5, 1.6, 1.4, 1.6, 2.0, 2.0, 1.8])
    para(d, "注：长度单位为英文词（word），最长回答以词数计。训练集存在 76 条“问题 + 回答”完全重复的"
            "记录，测试集无重复；为避免改变官方划分，重复样本未予删除，其影响在后文局限中说明。"
            "测试集的 president 与 title 字段全部为空，因此无法自行验证同一场采访是否跨越训练集与"
            "测试集，本实验采用官方划分。", indent=True, size=9.0, align="justify")
    return d


def sec_table2():
    d = new_doc()
    table(d, [
        ["项目", "配置"],
        ["运行环境", "Python 3.13.12；torch 2.11.0+cu128；transformers；scikit-learn 1.7"],
        ["硬件", "NVIDIA RTX 5060 Laptop GPU（sm_120），8.5 GB 显存"],
        ["预训练模型", "roberta-base（12 层 / 768 维 / 1.246 亿参数），替换顶部分类头为三分类"],
        ["随机种子", "42（Python、NumPy、PyTorch、CUDA 全部固定）"],
        ["最大长度", "384 子词（token），超出部分截断，实测截断率约 30.6%"],
        ["Batch size", "16，梯度累积 2（等效 32）"],
        ["优化器 / 学习率", "AdamW（weight decay 0.01），学习率 2e-5，线性预热 10%"],
        ["训练轮数", "6 轮（消融实验另设 3 轮对照组）"],
        ["混合精度", "bf16（torch.cuda.is_bf16_supported() 为 True）"],
        ["类别权重", "balanced（消融实验关闭）"],
        ["验证集划分", "从训练集按 title 分组切出 12%（3269 / 179，两组 title 重叠数为 0）"],
        ["单次训练耗时", "约 5.6 分钟（每轮 204 step，约 3.9 it/s）"],
    ], widths=[3.8, 10.2])
    return d


def sec_table3():
    d = new_doc()
    table(d, [
        ["模型", "Accuracy", "Macro-P", "Macro-R", "Macro-F1", "备注"],
        ["M0 多数类基线", "0.6688", "0.2229", "0.3333", "0.2672", "全部预测 Ambivalent"],
        ["M1 TF-IDF（unigram）", "0.5195", "0.4063", "0.4372", "0.4147", "词袋基线"],
        ["M1 TF-IDF（unigram+bigram）", "0.5097", "0.4479", "0.4633", "0.4505", "加入相邻两词"],
        ["M2 E5 句向量（无标记）", "0.5519", "0.4286", "0.4765", "0.4430", "编码器冻结"],
        ["M2 E5 句向量（带标记）", "0.5682", "0.4522", "0.5258", "0.4715", "冻结基线中最优"],
        ["M3 RoBERTa 微调（3 轮）", "0.5519", "0.5185", "0.6626", "0.5367", "消融对照组"],
        ["M3 RoBERTa 微调（6 轮）", "0.6461", "0.5718", "0.6786", "0.6036", "最终模型"],
    ], widths=[4.3, 1.6, 1.6, 1.6, 1.7, 3.2])
    para(d, "四级台阶的增量分布值得注意：0.2672 → 0.4505（+18.3）→ 0.4715（+2.1）→ 0.6036（+13.2）。"
            "“把词变成数字”贡献了最大的一跳，但天花板明显；“换成语义向量”仅贡献 2.1 点，远低于"
            "一般预期；“让模型自己学”贡献 13.2 点，是拉开差距的关键一步。", align="justify")
    para(d, "这一结果说明：在小规模任务上，“预训练表示是否与任务对齐”比“表示是否语义化”更重要。"
            "冻结的句向量再有语义，其表示空间也是为通用相似度训练的，与本任务的“是否回避”并不对齐；"
            "而微调允许表示向任务偏移。此外，M1 加入相邻两词后 Macro-F1 提升 3.6 点，但提升全部来自"
            "拒绝回答一类（0.3051 → 0.4400），另两类反而略降——因为词组抓到的是 don't know、no comment "
            "这类固定套话，对“明确”与“含糊”的边界没有帮助。", align="justify")
    return d


def sec_table4():
    d = new_doc()
    table(d, [
        ["类别", "样本数", "Precision", "Recall", "F1"],
        ["Clear Reply（明确回答）", "79", "0.4752", "0.6076", "0.5333"],
        ["Ambivalent（含糊回避）", "206", "0.8012", "0.6456", "0.7151"],
        ["Clear Non-Reply（拒绝回答）", "23", "0.4390", "0.7826", "0.5625"],
    ], widths=[4.6, 2.0, 2.6, 2.6, 2.2])
    para(d, "两点观察。第一，最难的仍是明确回答（F1 0.5333），其精确率仅 0.4752——判为明确回答的"
            "样本中约一半其实是含糊。而样本最少的拒绝回答为 0.5625、含糊回避为 0.7151。"
            "与“样本越少越难”的直觉相反，难度并不由样本量决定：拒绝回答只有 23 条，却因长度极短、"
            "套话固定而易识别（召回达 0.7826）；明确回答与含糊回避在字面上高度重叠，才是真正的边界问题。",
         align="justify")
    para(d, "第二，模型的误差高度集中。混淆矩阵如下：明确与含糊之间合计误判 81 条，占全部误判"
            "（109 条）的 74.3%；而“回答”与“拒绝”之间的混淆合计 28 条。说明模型基本能区分"
            "“是否拒答”，主要困难在“明确”与“含糊”的边界上。", align="justify")
    figure(d, "confusion_finetune_bal6r.png",
           "图4　最终模型在测试集上的混淆矩阵（行=真实标签，列=预测标签）",
           width=9.5,
           note="对角线为判对样本，非对角线为误判。左下块（含糊→明确，53 条）与右上块（明确→含糊，28 条）"
                "合计 81 条，占误判的 74.3%，是全表最大的误差来源；右下列（拒绝回答被误判为含糊，20 条）"
                "则说明模型对“长回答式的回避”与“直接拒答”仍有混淆。")
    return d


def sec_ablation():
    d = new_doc()
    para(d, "为检验“类别权重是否真的有作用”，采用 2×2 设计（训练轮数 × 类别权重），四组其余配置完全一致。",
         align="justify")
    caption(d, "表6　消融实验：训练轮数 × 类别权重的 Macro-F1", after=3)
    table(d, [
        ["条件", "3 轮", "6 轮", "轮数效应"],
        ["开权重（balanced）", "0.5367", "0.6036", "+6.70"],
        ["关权重（none）", "0.4598", "0.5736", "+11.38"],
        ["权重效应", "+7.69", "+3.00", "存在交互"],
    ], widths=[3.8, 3.4, 3.4, 3.4])
    para(d, "三条结论。其一，两个因素都真实有效，但训练轮数影响更大：平均而言，多训练 3 轮贡献约 9.0 点，"
            "开启类别权重贡献约 5.3 点。其二，存在交互效应——权重的作用随训练充分度递减（由 +7.7 降至 "
            "+3.0），但并未归零：训练不足时权重起托底作用，防止模型蜷缩到多数类；训练充分后模型自身即可"
            "覆盖三类，权重的边际收益下降。", align="justify")
    para(d, "其三，显著性检验。对 6 轮的两组做配对 bootstrap（2000 次重采样），差值为 +3.01 点，"
            "95% 置信区间 [−3.55, +9.95]，包含 0，开权重更优的抽样占比 81.4%。严格的表述是："
            "倾向更好，但受测试集仅 308 条所限，尚不能断言统计显著。作为参照，同一配置重复运行两次的"
            "波动为 0.38 点，本次差异约为其 8 倍，方向一致且可被逐类结果解释。", align="justify")
    para(d, "权重的实质是移动决策边界，而非整体提升能力。开启权重后，明确回答的 F1 由 0.4317 升至 "
            "0.5333（召回由 0.380 升至 0.608），代价是含糊回避下降 5.56 点；同时最大误判方向由"
            "「明确→含糊」（51 条）翻转为「含糊→明确」（53 条）。同一批数据、同一架构，只是判定"
            "“明确”的门槛降低了。因此不能笼统称“权重提升了性能”，准确说法是“权重把模型推向更难类，"
            "牺牲了一部分多数类的准确率”。", align="justify")
    return d


def sec_figures():
    d = new_doc()
    figure(d, "fig1_label_dist.png",
           "图1　训练集三类标签（上）与九类标签（下）分布",
           width=12.0,
           note="三类呈明显不平衡：含糊回避 2040 条（59.2%）、明确回答 1052 条（30.5%）、拒绝回答 356 条"
                "（10.3%），最大类约为最小类的 5.7 倍。这一分布直接决定了后文必须以 Macro-F1 而非 Accuracy "
                "作为主指标——一个全部预测为含糊回避的模型即可获得 66.9% 的准确率。九类分布中，Dodging（706）"
                "与 Implicit（488）合计占含糊回避的六成以上，说明“绕开问题”在本数据中主要表现为“转移”与"
                "“暗示”，而非直接拒答。")
    figure(d, "fig2_length.png",
           "图2　三类回答的长度分布（直方图与箱线图，横轴为对数刻度）",
           width=12.0,
           note="三类长度中位数差异显著：明确回答 194 词、含糊回避 244 词、拒绝回答仅 40 词。后者不足"
                "前两者的四分之一，且分布明显右偏（均值 138 词），说明“拒绝回答”往往一两句话即可完成，"
                "其长度特征极为鲜明。这一点在后文得到印证：词袋模型恰恰在该类上取得了三类中最好的 F1，"
                "而明确回答与含糊回避因长度接近、语义重叠，成为真正的困难所在。")
    figure(d, "fig3_learning_curve_bal6r.png",
           "图3　最终模型的训练过程运行结果：训练损失与验证集 Macro-F1 随轮数的变化",
           width=11.0,
           note="训练损失单调下降（1.079 → 0.481），验证集 Macro-F1 在前两轮快速爬升（0.171 → 0.433），"
                "第 3 轮达 0.532，第 4～5 轮小幅回落（0.541 / 0.534），第 6 轮回升至 0.573。中段的回落与"
                "回升说明训练已进入平台期，继续增加轮数的边际收益有限且存在过拟合风险。模型按验证集表现"
                "选取第 6 轮权重，测试集仅在此时评估一次，避免以测试集调参。")
    return d


def sec_table5():
    d = new_doc()
    rows = [
        ["序号", "问题摘要", "回答摘要", "真实", "预测", "误差类型/原因"],
        ["1", "对黎巴嫩平民伤亡，美国是否会施压以色列停火？",
         "约 814 词。开篇“we care deeply about the people whose lives have been affected in Lebanon”，"
         "随后转入“也要解决根源问题”的长篇论述，未给出具体行动或承诺（.496/.496/.008）",
         "含糊", "明确", "情感表态被当作明确回答"],
        ["2", "美国是否要求以色列与巴勒斯坦当选领导人谈判？",
         "331 词。以“Yes, actually, I'm asking Israel to negotiate in good faith with an elected leader...”"
         "开头，其后为对“两国方案”的条件性阐述（.638/.356/.006）",
         "含糊", "明确", "“Yes + 表态句”诱导误判"],
        ["3", "你认为她的表态是否意味着政策转向？",
         "仅 4 词：“Oh, she already has—[inaudible].”（.953/.043/.004）",
         "含糊", "明确", "转录残缺，属数据噪声"],
        ["4", "墨西哥金融危机是否会波及贵国金融体系？",
         "725 词。以“Well, to answer the first question, there's the financial problem...”开头，"
         "中段给出“我国金融体系足够稳健”的判断，其余为各国央行举措的铺陈（.391/.594/.015）",
         "明确", "含糊", "明确判断被大量铺垫稀释"],
        ["5", "你是否担心经济衰退？",
         "268 词。反复强调“I'm concerned about the economy because I'm concerned about working Americans”，"
         "并明确表态“I don't think we're headed to a recession”（.354/.636/.009）",
         "明确", "含糊", "重复式表态掩盖实质判断"],
        ["6", "为什么美国人不该认为对朝政策是失败的？",
         "仅 8 词：“Because it takes time to get things done.”（.096/.892/.012）",
         "明确", "含糊", "极简且理由抽象"],
        ["7", "他目前在想什么？",
         "988 词。开篇“It's hard for me to tell you what's on his mind.”，其后转为对该国封闭体制"
         "与社会状况的长篇描述（.015/.094/.891）",
         "含糊", "拒绝", "“无法告知”式开头被判拒答"],
        ["8", "你对他的这番话怎么看？",
         "仅 9 词：“They may be a little too fancy for you.”（.049/.418/.533）",
         "含糊", "拒绝", "答非所问的短句被判拒答"],
        ["9", "评价一下他的工作表现。",
         "143 词。开头为“我没有重新任命他的计划”，随后给出“他在华盛顿处理得很专业”等实质评价"
         "（.024/.066/.911）",
         "明确", "拒绝", "否定式开头劫持"],
        ["10", "对 diplomacy 进程可能持续多久的看法？",
         "80 词。开头“You know, I don't know”，随后展开“我希望外交解决”“多国共同发声”等论述"
         "（.169/.787/.044）",
         "拒绝", "含糊", "声称无知后被后续论述覆盖"],
    ]
    table(d, rows, widths=[0.9, 3.0, 5.6, 1.2, 1.2, 2.0], size=8.5)
    para(d, "注：概率三元组顺序为 明确回答 / 含糊回避 / 拒绝回答。", indent=True, size=9.0)
    para(d, "十条样本可归为四类模式：一、表态淹没实质（样本 1、2）——回答含明确肯定句式或情感表态，"
            "但未回答问题核心；二、长回答中的明确性稀释（样本 4、5）——判断确实存在，却被铺垫、重复"
            "与背景包围；三、信号残缺或过简（样本 3、6）——过短、过抽象或转录不完整，本身不携带"
            "判别信息；四、局部信号劫持（样本 7、8、9、10）——抓住开头几个词或回答长度下判断，"
            "压过整段语义。", align="justify")
    para(d, "第一类与第四类最能说明问题。第一类是开启类别权重后的主要代价：模型提高了“判为明确回答”"
            "的倾向，因而对 Yes, I think…、we care deeply… 这类表态性开头异常敏感，把“态度”误当成了"
            "“信息”，这解释了含糊→明确的 53 条误判。第四类揭示的是更深的问题：微调后的模型在判断"
            "“是否拒答”时，依然高度依赖开头几个词与回答长度，而非比较问题与回答的关系。样本 9 的概率为 "
            "0.024 / 0.066 / 0.911——模型几乎确信它是拒绝回答，而它实际给出了明确评价，只因开头是"
            "“我没有重新任命他的计划”。这一机制与 M1 完全一致：TF-IDF 恰在拒绝回答类上取得三类中"
            "最高的 F1，靠的正是 don't know、no comment 这类固定套话。换用 1.246 亿参数的微调模型，"
            "并未改变这一判断机制。", align="justify")

    p = d.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(os.path.join(FIG, "fig4_length_bucket.png"), width=Cm(11.0))
    caption(d, "图5　准确率随回答长度的变化：整体趋势与分类型趋势", after=3)
    para(d, "整体趋势相当平缓（短 0.63 → 中 0.64 → 长 0.67），初看似乎“长度与错误无关”。但分层后可见"
            "更细的结构：明确回答在短档表现最好（0.704），中档降至 0.500，长档回升至 0.615；含糊回避则"
            "随长度缓慢上升（0.61 → 0.69）。说明“明确而简短”的回答最易识别，而长回答中的明确性一旦被"
            "铺垫淹没，识别率就接近随机。", align="justify")
    para(d, "这里需要说明一个分析方法上的问题：整体统计量是各类样本按占比加权的平均值，当各类在不同"
            "长度档的分布不同时，整体趋势可能与各类型内部的趋势完全相反（辛普森悖论）。本实验前一版本"
            "（关闭权重、3 轮）出现过这种极端情形：整体“越长越准”，而明确回答却随长度由 0.48 跌至 0.15。"
            "若只看整体数字，会得出“模型未被长度带偏”的错误结论，并据此选择完全错误的改进方向。"
            "在最终模型中同一指标为 0.615，与短档（0.704）接近，这一变化本身也侧面验证了提高最难类"
            "召回的效果。", align="justify")

    para(d, "围绕模板要求的六个问题，结论如下。（1）哪个类别最难：明确回答最难（F1 0.5333），"
            "其精确率仅 0.4752；样本最少的拒绝回答反而最易（0.5625），难度取决于该类语言特征是否"
            "与其他类重叠。（2）提升来自哪个类别：相对冻结基线（0.4715），最终模型三类全面提升，"
            "明确回答 +22.4、含糊回避 +1.6、拒绝回答 +15.7，提升最大的是原本最难的明确回答。"
            "（3）是否牺牲少数类：相对基线未牺牲任何一类；但在同一模型中开启类别权重时存在权衡——"
            "明确回答 +10.2、拒绝回答 +4.4，代价是含糊回避 −5.6，属有意设计的取舍。"
            "（4）误差与长度的关系：整体平缓，分层后呈结构性差异，且存在辛普森悖论风险，"
            "必须分类别观察。（5）是否依赖人物或主题：无法验证，测试集的 president 与 title 字段"
            "全部为空，本实验不作推测性结论。（6）最典型错误与改进方向：“表态淹没实质”（含糊→明确 "
            "53 条）与“局部信号劫持”（23 条）合计占误判七成，前者指向模型对表态句过度敏感，"
            "后者指向模型仍以关键词替代语义比较。", align="justify")

    para(d, "据此提出两条可验证的改进假设。假设一（引入九类细粒度标签作为中间监督）：现象为上表"
            "第一类错误占 48.6%，机制是直接学习三分类时“是否存在明确句式”成为最强判别特征，而该特征"
            "与“是否真正提供信息”并不等价，干预为用 evasion_label 训练九类分类器并按映射归并，"
            "判据为 Macro-F1 高于 0.6036 且含糊→明确误判由 53 条降至 45 条以下。"
            "假设二（类别权重按难度而非样本量分配）：现象为权重仅 1.11 的明确回答获益最大（+10.2），"
            "权重最高的拒绝回答仅 +4.4，机制是 balanced 隐含“样本越少越困难”的假设在本任务中不成立，"
            "干预为按类别间重叠程度重新分配权重，判据为明确回答 F1 升至 0.56 以上且 Macro-F1 不低于 0.6036。",
         align="justify")
    return d


def sec_migration():
    d = new_doc()
    para(d, "迁移目标为 WildGuardMix（prompt + response → 是否拒答）。选择理由是两者同构：原任务判断"
            "“回答是否提供了问题所要求的信息”，迁移任务判断“回答是否拒绝执行要求”，后者是前者的子集，"
            "构成“回避 ⊃ 拒答”的语义层级关系。", align="justify")
    table(d, [
        ["对比维度", "原任务 QEvasion", "迁移任务 WildGuardMix", "复用情况"],
        ["任务形式", "问题 + 完整回答 → 回答清晰度", "指令 + 回复 → 是否拒答", "同构，输入均为文本对"],
        ["字段名", "text_a / text_b / clarity_label", "prompt / response / response_refusal_label",
         "由字段适配器映射，不改代码"],
        ["标签体系", "三分类（明确 / 含糊 / 拒绝）", "二分类（拒答 / 非拒答）",
         "需重新定义映射：拒答 → 拒绝回答"],
        ["数据规模", "3448 / 308", "需按类别抽样（建议 1 万条）", "读取与缓存流程复用"],
        ["模型与训练", "roberta-base 微调 6 轮", "同架构，仅改标签数", "全部超参数复用"],
        ["评估与产物", "Macro-F1 + 类别级 P/R/F1 + 混淆矩阵", "同左", "评估脚本与产物格式复用"],
        ["错误分析", "结构 → 分组 → 个案三步法", "同左", "脚本复用，模式名需重定义"],
    ], widths=[2.6, 4.2, 4.4, 2.8], size=8.5)
    para(d, "按复用程度可分为三类：字段适配器（text_a_column / text_b_column / label_column / "
            "label_mapping）与评估、产物、错误分析脚本属完全复用，迁移时只改配置文件；训练超参数"
            "（最大长度、学习率、batch、轮数）属参数复用，需在验证集上重新确认；标签映射与错误模式"
            "命名属必须修改项——原任务的三分类边界（明确 / 含糊 / 拒答）在二分类场景下只剩一条边界，"
            "“明确”与“含糊”的区别消失，因此原任务中占七成误判的“明确↔含糊”问题不会直接复现，"
            "可复用的是“局部信号劫持”这一机制假设。", align="justify")
    para(d, "需要说明的是，迁移实验的实测结果尚未纳入本报告：本节目前给出的是迁移设计与复用性分析，"
            "对应的量化对比（迁移后的 Macro-F1、拒答类的精确率与召回率、错误模式是否复现）将在完成"
            "数据抽样与训练后补入。此处不作未经实验支持的推断。", align="justify")
    return d


def sec_conclusion():
    d = new_doc()
    paras = [
        "本实验围绕“回答清晰度”这一任务，完成了从数据核查、四级模型梯队、消融实验到错误分析的完整"
        "流程，最终模型在 308 条测试集上取得 Macro-F1 0.6036（准确率 0.6461），三类 F1 分别为 "
        "0.5333、0.7151、0.5625。",

        "与普通情感分类相比，本任务的建模难点不在单句理解，而在文本对之间的关系判断。同一句表态在"
        "不同问题下可能分别是“明确回答”与“含糊回避”，判断依据完全落在问句与答句的对应关系上；"
        "而这种对应关系往往被冗长的铺垫、转述与条件句包裹，长度与语篇基调又会形成强干扰。实验中"
        "反复出现的“表态淹没实质”与“局部信号劫持”，本质上都是模型用局部特征替代了关系比较。",

        "传统基线与预训练模型的差异也验证了这一点。词袋模型仅得 0.4505，冻结句向量只提升到 0.4715"
        "（+2.1），而允许参数在任务数据上微调则达到 0.6036（+13.2）。可见“语义化”并不等于“任务对齐”："
        "冻结表示的语义质量再高，其表示空间也是为通用相似度训练的，与“是否回避”并不天然对齐。",

        "消融实验给出两个方法论层面的收获。第一，训练轮数的影响大于类别权重，且两者存在交互：权重在"
        "训练不足时起托底作用（+7.69），训练充分后边际收益降至 +3.00 但未归零。第二，3 轮时出现的"
        "“明确回答 79 条无一判对”曾被误读为任务特性，补足轮数后完全消失，说明欠拟合极易被误读为"
        "类别固有难度。因此在报告类别级差异前，必须先确认训练是否充分。",

        "错误分析中最值得记录的是两点：其一，82.7% 以上的误判集中在“明确”与“含糊”之间，说明模型对"
        "“是否拒答”的判断相对可靠，真正的难点是“是否真的答了”；其二，长度与准确率的关系在整体与"
        "分层后可能方向相反（辛普森悖论），只看整体统计量会指向完全错误的改进方向。",

        "工程上遇到的困难主要有三类：Python 解释器与 pip 不属于同一环境导致依赖安装“成功却无法导入”，"
        "改用项目虚拟环境的绝对路径调用解决；50 系显卡需 CUDA 12.8 版本的 torch，换用 cu128 轮子并"
        "验证 torch.cuda.is_available() 后解决；transformers 6.x 默认联网下载编译内核，导致 model.train() "
        "直接崩溃，通过设置 USE_HUB_KERNELS=NO 与缓存命中后设 HF_HUB_OFFLINE=1 完全离线解决。"
        "此外还有一次消融实验因终端环境变量残留而使类别权重未生效，该问题通过核对指标文件中记录的"
        "配置发现，此后每组实验均在日志首行打印实际生效配置——实验配置必须落到文件里，而不能只存在"
        "于终端会话中。",

        "迁移方面，本实验已抽出统一的字段适配器与评估流程，并以 WildGuardMix 为例完成迁移设计："
        "字段映射、评估指标与错误分析脚本可完全复用，标签映射与错误模式命名需重新定义。"
        "局限方面，主体结果为单次运行（seed=42），三条改进假设与迁移实验的量化结果尚未验证，"
        "后续应补充多种子重复、九类中间监督实验与迁移实测。",
    ]
    for t in paras:
        para(d, t, align="justify")
    return d


BUILDERS = {
    "labels": sec_labels,
    "method": sec_method,
    "table1": sec_table1,
    "table2": sec_table2,
    "table3": sec_table3,
    "table4": sec_table4,
    "ablation": sec_ablation,
    "figures": sec_figures,
    "table5": sec_table5,
    "migration": sec_migration,
    "conclusion": sec_conclusion,
}

# 插入计划：锚点文本 -> 片段名（anchor 为该段的开头文本，Word 侧按段落前缀匹配）
PLAN = [
    {"anchor": "细粒度输出", "file": "labels", "skip": 1},
    {"anchor": "方法、步骤：", "file": "method", "skip": 0},
    {"anchor": "表1  数据统计记录", "file": "table1", "skip": 0},
    {"anchor": "表2  训练配置记录", "file": "table2", "skip": 0},
    {"anchor": "表3  模型总体性能", "file": "table3", "skip": 0},
    {"anchor": "表4  最佳模型类别级结果", "file": "table4", "skip": 0},
    {"anchor": "请在此插入：标签分布图", "file": "figures", "skip": 0},
    {"anchor": "图3：", "file": "ablation", "skip": 0},
    {"anchor": "表5  典型误判样本", "file": "table5", "skip": 0},
    {"anchor": "表7  原任务与迁移任务对比", "file": "migration", "skip": 0},
    {"anchor": "请围绕以下内容完成不少于300字的总结", "file": "conclusion", "skip": 0},
]

if __name__ == "__main__":
    for name, fn in BUILDERS.items():
        path = os.path.join(OUT, f"{name}.docx")
        fn().save(path)
        print("生成", name, os.path.getsize(path), "bytes")
    with open(os.path.join(OUT, "plan.json"), "w", encoding="utf-8") as f:
        json.dump(PLAN, f, ensure_ascii=False, indent=2)
    print("plan.json 已写出")
