from datetime import date, timedelta
from io import BytesIO
from pathlib import Path

from .case_analysis import METHODS
from .data import LABELS


COLORS = dict(zip(LABELS, ("#187857", "#aa7432", "#963d61")))
INK = "#182b28"
MUTED = "#536561"
SURFACE = "#fcfbf7"


def chinese_font(value):
    if value:
        if not value.is_file():
            raise ValueError(f"无法读取中文字体 {value}")
        return value
    for candidate in (
        "/System/Library/Fonts/STHeiti Medium.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        "C:/Windows/Fonts/msyh.ttc",
    ):
        path = Path(candidate)
        if path.is_file():
            return path
    raise ValueError("请用 --font 指定一份支持简体中文的本地字体")


def png(figure):
    stream = BytesIO()
    figure.savefig(stream, format="png", dpi=160, facecolor=SURFACE, metadata={"Software": "weibo-sentiment"})
    return stream.getvalue()


def distribution_png(distributions, font):
    from matplotlib.figure import Figure
    from matplotlib.font_manager import FontProperties
    from matplotlib.ticker import PercentFormatter

    chinese = FontProperties(fname=font)
    fig = Figure(figsize=(9, 3.05), facecolor=SURFACE, layout="constrained")
    ax = fig.subplots()
    ax.set_facecolor(SURFACE)
    for y, (method, counts) in enumerate(distributions.items()):
        total = sum(counts.values())
        start = 0.0
        for label in LABELS:
            share = counts[label] / total
            if not share:
                continue
            ax.barh(y, share, left=start, height=0.55, color=COLORS[label])
            if share >= 0.085:
                ax.text(start + share / 2, y, f"{share:.1%}", va="center", ha="center",
                        color="white", fontsize=10, fontweight="bold")
            start += share
    ax.set_yticks(list(range(len(distributions))),
                  [METHODS[method] for method in distributions], fontproperties=chinese, fontsize=11)
    ax.set_xlim(0, 1)
    ax.set_xticks([0, .25, .5, .75, 1])
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xlabel("预测占比", fontproperties=chinese, color=MUTED)
    ax.invert_yaxis()
    ax.tick_params(length=0, colors=INK)
    for spine in ax.spines.values():
        spine.set_visible(False)
    return png(fig)


def timeline_png(daily, font):
    import matplotlib.dates as mdates
    from matplotlib.figure import Figure
    from matplotlib.font_manager import FontProperties
    from matplotlib.ticker import MaxNLocator, PercentFormatter

    chinese = FontProperties(fname=font)
    fig = Figure(figsize=(9, 5.1), facecolor=SURFACE, layout="constrained")
    volume, shares = fig.subplots(2, 1, sharex=True, height_ratios=(1, 1.4))
    by_day = {date.fromisoformat(row["date"]): row for row in daily}
    start, end = min(by_day), max(by_day)
    if (end - start).days <= 366:
        dates = [start + timedelta(days=offset) for offset in range((end - start).days + 1)]
    else:
        dates = sorted(by_day)
    volume.bar(dates, [by_day[day]["total"] if day in by_day else 0 for day in dates],
               color="#317085", width=0.68)
    peak_day = max(by_day, key=lambda day: by_day[day]["total"])
    peak = by_day[peak_day]["total"]
    volume.set_ylim(0, peak * 1.2)
    volume.annotate(str(peak), (peak_day, peak), xytext=(0, 3), textcoords="offset points",
                    ha="center", va="bottom", color=INK)
    volume.set_ylabel("评论条数", fontproperties=chinese, color=INK)
    volume.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
    for label in LABELS:
        values = [
            by_day[day]["labels"][label] / by_day[day]["total"] if day in by_day else float("nan")
            for day in dates
        ]
        shares.plot(dates, values, color=COLORS[label], label=label,
                    marker="o", markersize=3, linewidth=1.6)
    shares.set_ylim(-0.04, 1.05)
    shares.set_yticks([0, .5, 1])
    shares.set_ylabel("预测占比", fontproperties=chinese, color=INK)
    shares.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    shares.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=3, maxticks=8))
    shares.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    shares.set_xlim(mdates.date2num(start) - 0.6, mdates.date2num(end) + 0.6)
    shares.legend(loc="upper right", ncol=3, prop=chinese, frameon=False)
    for ax in (volume, shares):
        ax.set_axisbelow(True)
        ax.set_facecolor(SURFACE)
        ax.grid(axis="y", color="#dce4df", linewidth=0.7)
        ax.tick_params(length=0, colors=MUTED)
        for spine in ax.spines.values():
            spine.set_visible(False)
    return png(fig)


def wordcloud_png(terms, font):
    from wordcloud import WordCloud

    def choose_color(*args, random_state=None, **kwargs):
        return random_state.choice(("#204d45", "#287286", "#825569", "#8d632b", "#406859"))

    stream = BytesIO()
    if not terms:
        from PIL import Image

        Image.new("RGB", (1440, 720), SURFACE).save(stream, format="PNG")
        return stream.getvalue()
    cloud = WordCloud(
        font_path=str(font), width=1440, height=720, background_color=SURFACE,
        max_words=120, prefer_horizontal=0.94, random_state=42,
        margin=8, min_font_size=11, max_font_size=162, color_func=choose_color,
    )
    cloud.generate_from_frequencies({row["term"]: row["count"] for row in terms})
    cloud.to_image().save(stream, format="PNG")
    return stream.getvalue()
