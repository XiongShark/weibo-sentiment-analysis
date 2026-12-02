from html import escape

from .case_analysis import METHODS
from .data import LABELS


LABEL_CLASSES = dict(zip(LABELS, ("positive", "neutral", "negative")))


def table(headers, rows, classes=""):
    head = "".join(f'<th scope="col">{escape(label)}</th>' for label in headers)
    body = "".join(
        f'<tr><th scope="row">{escape(str(first))}</th>'
        + "".join(f"<td>{cell}</td>" for cell in cells) + "</tr>"
        for first, *cells in rows
    )
    return f'<div class="table-scroll"><table class="{classes}"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def page(title, body, nav):
    title = escape(title)
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{title}</title>
  <link rel="stylesheet" href="assets/case.css">
</head>
<body>
<header class="site-header">
  <div class="wrap site-bar">
    <span class="brand">微博情感分析</span>
    <nav aria-label="报告导航">{nav}</nav>
  </div>
</header>
<main>{body}</main>
</body>
</html>
"""


def distribution_section(summary):
    rows = []
    for method, name in METHODS.items():
        counts = summary["distributions"][method]
        total = sum(counts.values())
        rows.append([name, *(f"{counts[label]} 条 <small>{counts[label] / total:.1%}</small>"
                             if method != "bayes" or label != "中性" else "—"
                             for label in LABELS)])
    details = table(("方法", *LABELS), rows)
    key = "".join(
        f'<span><i class="{LABEL_CLASSES[label]}"></i>{label}</span>' for label in LABELS
    )
    return f"""<section id="distribution" class="panel">
  <h2>情感分布</h2>
  <p>三套方法使用同一批评论。朴素贝叶斯输出积极与消极，词典和逻辑回归同时考虑中性。</p>
  <div class="key">{key}</div>
  <img class="chart" src="assets/distribution.png" width="1440" height="488" alt="三套方法的情感标签占比，具体条数见下表">
  {details}
</section>"""


def trend_section(summary):
    daily = summary["daily"]
    peak = max(daily, key=lambda row: row["total"])
    concentration = peak["total"] / summary["cleaning"]["usable"]
    trend_rows = [[row["date"], row["total"], *(row["labels"][label] for label in LABELS)] for row in daily]
    trend_table = table(("日期", "评论数", *LABELS), trend_rows)
    return f"""<section id="timeline" class="panel">
  <h2>每日评论量与情感趋势</h2>
  <p><strong>{peak["date"]}</strong> 有 <strong>{peak["total"]} 条</strong>评论，占整批样本的 <strong>{concentration:.1%}</strong>。每日情感占比来自逻辑回归预测，无评论日留空。</p>
  <img class="chart" src="assets/timeline.png" width="1440" height="816" alt="上图为每日样本条数，下图为逻辑回归的每日情感预测占比">
  <details><summary>查看每日样本数和标签条数</summary>{trend_table}</details>
</section>"""


def terms_section(terms):
    if not terms:
        return """<section class="panel" id="terms"><h2>评论词云</h2><p>样本中可展示的高频词不足。</p></section>"""
    rankings = table(("高频词", "出现次数", "评论数"), [
        (row["term"], row["count"], row["documents"]) for row in terms[:12]
    ], "rankings")
    return f"""<section id="terms" class="panel">
  <h2>评论词云</h2>
  <p>字号反映词频。每个词至少出现在两条评论中，展示词项经过停用词过滤和筛选，最多收录 120 个。</p>
  <div class="word-layout">
    <figure>
      <img class="chart" src="assets/wordcloud.png" width="1440" height="720" alt="评论中的中文高频词词云，具体排行在旁边">
      <figcaption>本图从 {len(terms)} 个符合条件的词项生成</figcaption>
    </figure>
    {rankings}
  </div>
</section>"""


def evaluation_rows(scores):
    return [
        [METHODS[method], result["total"], f'{result["agreement"]:.1%}', f'{result["macro_f1"]:.3f}']
        for method, result in scores.items()
    ]


def confusion_table(result):
    labels = result["predicted_labels"]
    rows = []
    for actual, values in result["matrix"].items():
        support = result["scores"][actual]["support"]
        rows.append([
            f"{actual}（{support}）",
            *(f'<span class="matrix-cell" style="--weight:{values[predicted] / max(1, support):.2f}">'
              f"{values[predicted]}</span>" for predicted in labels),
        ])
    return table(("参考标签 ↓ / 预测 →", *labels), rows, "matrix")


def mistakes(result):
    return sorted(
        ((actual, predicted, count)
         for actual, observed in result["matrix"].items()
         for predicted, count in observed.items()
         if actual != predicted and count > 0),
        key=lambda row: (-row[2], row[0], row[1]),
    )


def evaluation_section(summary, private_examples):
    evaluation = summary["evaluation"]
    three = evaluation["three_class"]
    logistic = three["logistic"]
    binary = evaluation["binary_subset"]
    reference = summary["reference"]
    headings = ("方法", "样本数", "参考标签一致率", "Macro‑F1")
    supports = table(
        ("分组", *LABELS, "合计"),
        [[name, *(counts[label] for label in LABELS), sum(counts.values())]
         for name, counts in (("参考标签", reference["sample"]),
                              ("训练", reference["train"]), ("留出评估", reference["test"]))],
    )
    matrices = "".join(
        f"<article><h4>{METHODS[method]}</h4>{confusion_table(result)}</article>"
        for method, result in three.items()
    )
    errors = mistakes(logistic)
    error_rows = "".join(
        f"<li>参考为<strong>{actual}</strong>、预测为<strong>{predicted}</strong>的有 {count} 条。</li>"
        for actual, predicted, count in errors[:3]
    )
    error_text = f"<ul>{error_rows}</ul>" if errors else "<p>这组留出样本在两套标签间一致。</p>"
    positive = logistic["scores"]["积极"]["support"]
    correct_positive = logistic["matrix"]["积极"]["积极"]
    positive_note = f"<p>逻辑回归在留出集中识别出 {correct_positive}/{positive} 条积极参考样本。</p>"
    return f"""<section id="evaluation" class="panel">
  <h2>留出评估</h2>
  {supports}
  <h3>三分类对照</h3>
  {table(headings, evaluation_rows(three))}
  {positive_note}
  <div class="matrix-grid">{matrices}</div>
  <h3>正负样本上的对照</h3>
  <p>评估使用积极和消极的留出样本，预测为中性计作不一致。</p>
  {table(headings, evaluation_rows(binary))}
  <h3>逻辑回归中最常见的标签分歧</h3>
  {error_text}{private_examples}
</section>"""


def private_sections(comments, predictions, split, references, result):
    overview = []
    for comment in comments:
        labels = predictions[comment.key]
        overview.append([
            comment.date.isoformat(), escape(comment.raw_text),
            *(f'<span class="label {LABEL_CLASSES[labels[method]]}">{labels[method]}</span>' for method in METHODS),
            references.get(comment.key, "—"), {"train": "训练", "test": "留出"}.get(split.get(comment.key), "—"),
        ])
    details = (
        '<section id="details" class="panel"><h2>逐条预测</h2>'
        '<p>本地分析视图，包含评论原文。按日期和输入顺序展示。</p><details>'
        f'<summary>展开全部 {len(overview)} 条结果</summary>'
        + table(("日期", "原文", "逻辑回归", "词典", "贝叶斯", "参考标签", "分组"),
                overview, "private-rows") + "</details></section>"
    )
    error_rows = []
    for actual, predicted, _ in mistakes(result)[:5]:
        example = next(
            comment for comment in comments
            if split.get(comment.key) == "test" and references[comment.key] == actual
            and predictions[comment.key]["logistic"] == predicted
        )
        error_rows.append([example.date.isoformat(), escape(example.raw_text), actual, predicted])
    examples = (
        '<details><summary>查看逐条分歧示例</summary>'
        + table(("日期", "原文", "参考", "逻辑回归"), error_rows, "private-rows") + "</details>"
        if error_rows else ""
    )
    return details, examples


def methods_section(summary, docs):
    source = summary["source"]
    cleaning = summary["cleaning"]
    rows = [
        ("读入的评论", cleaning["input"]),
        ("清洗后无文本", cleaning["empty"]),
        ("日期无法解析", cleaning["invalid_date"]),
        ("重复文本", cleaning["duplicate"]),
        ("最终进入分析", cleaning["usable"]),
    ]
    collected = ""
    if source["kind"] == "recent":
        access = {"approved_api": "获批接口", "authorized_export": "获准使用的导出"}[source["access"]]
        collected = f'<p>采样日期为 {source["collected_on"]}，通过{access}获得，有效来源微博 {source["posts"]} 条。</p>'
        rows.insert(3, ("来源缺失或超出采样窗口", cleaning["out_of_window"]))
    return f"""<section id="method" class="panel">
  <h2>数据来源与分析方法</h2>
  <p>{escape(source["description"])}。统计日期统一为北京时间。</p>{collected}
  {table(("清洗步骤", "条数"), rows)}
  <p>统一 Unicode 和空白，移除 HTML 标记、链接和提及。去重时忽略剩余空白，保留每组首条有效记录。</p>
  <p>{escape(source["annotation_method"])} 随机种子为 {summary["seed"]}。按参考类别分别约 70% 训练、30% 留出。字符 TF-IDF 仅在训练分区学习 2–4 字符片段，逻辑回归使用类别平衡权重。</p>
  <p>情感词典按情感词、程度词、否定词和转折打分。这里使用演示词表作为规则基线。贝叶斯沿用 Jieba 分词和词频评分，并用训练分区的正负子集重新训练。</p>
  <p>标签描述评论对当前调休安排的态度。没有明确态度的提问、陈述或无关内容标为中性。</p>
  {docs}
</section>"""


def render_case(summary, *, public, comments=(), predictions=None, split=None, references=None, legacy_link=None):
    source = summary["source"]
    title = source["title"]
    coverage = summary["coverage"]
    total = summary["cleaning"]["usable"]
    leading_counts = summary["distributions"]["logistic"]
    leading_label = max(LABELS, key=leading_counts.get)
    test_size = sum(summary["reference"]["test"].values())
    nav = '<a href="#distribution">情感分布</a><a href="#evaluation">模型评估</a>'
    if legacy_link:
        nav += f'<a href="{escape(legacy_link, quote=True)}">项目沿革</a>'
    details, examples = "", ""
    if not public:
        details, examples = private_sections(
            comments, predictions, split, references, summary["evaluation"]["three_class"]["logistic"],
        )
        nav += '<a href="#details">逐条预测</a>'
    docs = '<p><a href="summary.json">查看汇总数据 JSON</a></p>' if public else ""
    body = f"""<div class="hero">
  <div class="wrap">
    <p class="coverage">{coverage["from"]} 至 {coverage["to"]}</p>
    <h1>{escape(title)}</h1>
    <p class="deck">用三套方法分析同一批评论，观察情感分布、讨论高峰与模型分歧。</p>
    <dl class="metrics">
      <div><dt>有效评论</dt><dd>{total} <span>条</span></dd></div>
      <div><dt>逻辑回归预测最多的标签</dt><dd>{leading_label} <span>{leading_counts[leading_label] / total:.1%}</span></dd></div>
      <div><dt>留出评估</dt><dd>{test_size} <span>条</span></dd></div>
    </dl>
  </div>
</div>
<div class="wrap report">
  {distribution_section(summary)}
  {trend_section(summary)}
  {terms_section(summary["terms"])}
  {evaluation_section(summary, examples)}
  {methods_section(summary, docs)}
  {details}
</div>"""
    return page(title, body, nav)
