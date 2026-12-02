from collections import Counter, defaultdict
from html import escape
from pathlib import Path

from .data import LABELS, NEGATIVE, NEUTRAL, POSITIVE
from .text import words


COLORS = {POSITIVE: "positive", NEUTRAL: "neutral", NEGATIVE: "negative"}
CLOUD_STOPWORDS = {"真的", "可以", "还是", "虽然", "但是", "一个", "这回", "这次", "终于", "感觉"}


def color(label):
    return f"var(--{COLORS[label]})"


def distribution(name, counts, total):
    position = 0
    stops = []
    figures = []
    for label in LABELS:
        count = counts[label]
        end = position + count
        if count:
            stops.append(f"{color(label)} {100 * position / total:.6f}% {100 * end / total:.6f}%")
        position = end
        figures.append(
            f'<div><dt><i class="{COLORS[label]}"></i>{label}</dt>'
            f'<dd>{count} 条 <small>{count / total:.1%}</small></dd></div>'
        )
    ring_background = f"conic-gradient({', '.join(stops)})" if len(stops) > 1 else stops[0].split()[0]
    stats = ''.join(figures)
    return f"""<article class="distribution">
  <h3>{name}</h3>
  <div class="distribution-body">
    <div class="ring" style="background: {ring_background}" aria-hidden="true"></div>
    <dl>{stats}</dl>
  </div>
</article>"""


def trend_cell(counts, peak):
    bars = ''.join(
        f'<i class="{COLORS[label]}" style="width:{counts[label] / peak:.6%}"></i>'
        for label in LABELS if counts[label]
    )
    summary = ' / '.join(f'{label} {counts[label]}' for label in LABELS)
    return f'<td><div class="bar" aria-hidden="true">{bars}</div><small>{summary}</small></td>'


def word_cloud(predictions):
    counts = Counter(
        token for row in predictions for token in words(row.comment.text)
        if len(token) > 1 and token not in CLOUD_STOPWORDS and not token.isdecimal()
    )
    if not counts:
        return '<p class="muted">没有满足展示条件的词项。</p>'
    top = sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:30]
    peak = top[0][1]
    return '<ul class="cloud">' + ''.join(
        f'<li style="font-size:{0.88 + 0.95 * ((count - 1) / max(1, peak - 1)):.2f}rem">'
        f'{escape(token)} <small>{count}</small></li>'
        for token, count in top
    ) + '</ul>'


def render_report(predictions, title):
    bayes = Counter(row.bayes for row in predictions)
    lexicon = Counter(row.lexicon for row in predictions)
    disagreements = sum(row.bayes != row.lexicon for row in predictions)
    dates = defaultdict(lambda: (Counter(), Counter()))
    for row in predictions:
        daily_bayes, daily_lexicon = dates[row.comment.date]
        daily_bayes[row.bayes] += 1
        daily_lexicon[row.lexicon] += 1
    total = len(predictions)
    peak = max(sum(first.values()) for first, _ in dates.values())
    trend = '\n'.join(
        f'<tr><th scope="row">{date}</th>{trend_cell(first, peak)}{trend_cell(second, peak)}</tr>'
        for date, (first, second) in sorted(dates.items())
    )
    detail = '\n'.join(
        f'<tr><td>{escape(row.comment.id)}</td><td>{row.comment.date}</td>'
        f'<td class="comment">{escape(row.comment.text)}</td>'
        f'<td><span class="pill {COLORS[row.bayes]}">{row.bayes}</span></td>'
        f'<td><span class="pill {COLORS[row.lexicon]}">{row.lexicon}</span></td></tr>'
        for row in predictions
    )
    css = Path(__file__).with_name("report.css").read_text(encoding="utf-8")
    safe_title = escape(title)
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{safe_title}</title>
  <style>{css}</style>
</head>
<body>
<main>
  <header>
    <h1>{safe_title}</h1>
    <p class="coverage"><time>{min(dates)}</time> 至 <time>{max(dates)}</time></p>
    <dl class="summary">
      <div><dt>评论</dt><dd>{total} 条</dd></div>
      <div><dt>分析天数</dt><dd>{len(dates)} 天</dd></div>
      <div><dt>两套方法标签不同</dt><dd>{disagreements} 条</dd></div>
    </dl>
  </header>
  <section>
    <h2>情感分布</h2>
    <p class="muted">朴素贝叶斯输出积极和消极。情感词典另有中性标签。</p>
    <div class="distributions">{distribution("朴素贝叶斯", bayes, total)}{distribution("情感词典", lexicon, total)}</div>
  </section>
  <section>
    <h2>每日情感趋势</h2>
    <p class="muted">按日期统计评论条数。每行的条形使用同一尺度。</p>
    <div class="scroll"><table class="trend">
      <thead><tr><th scope="col">日期</th><th scope="col">朴素贝叶斯</th><th scope="col">情感词典</th></tr></thead>
      <tbody>{trend}</tbody>
    </table></div>
  </section>
  <section>
    <h2>评论词云</h2>
    <p class="muted">按分词后的出现次数排序，最多展示 30 个词。</p>
    {word_cloud(predictions)}
  </section>
  <section>
    <h2>逐条预测</h2>
    <div class="scroll"><table class="details">
      <thead><tr><th scope="col">编号</th><th scope="col">日期</th><th scope="col">评论</th><th scope="col">朴素贝叶斯</th><th scope="col">情感词典</th></tr></thead>
      <tbody>{detail}</tbody>
    </table></div>
  </section>
</main>
</body>
</html>
"""
