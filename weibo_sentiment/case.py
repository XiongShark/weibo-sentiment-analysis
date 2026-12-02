import json
from pathlib import Path

from .artifacts import publish
from .case_analysis import METHODS, analyze, frequent_terms
from .case_charts import chinese_font, distribution_png, timeline_png, wordcloud_png
from .case_data import CaseMetadata, SAMPLE_SEED, csv_text, read_case, read_references, reference_sample
from .case_report import render_case
from .lexicon import SentimentLexicon


def sample_case(args):
    if args.output.resolve() in {args.input.resolve(), args.metadata.resolve()}:
        raise ValueError("标注模板的输出路径必须与案例输入不同")
    if args.output.exists():
        raise ValueError("标注模板的输出文件已存在，请使用新路径")
    metadata = CaseMetadata.load(args.metadata)
    dataset = read_case(args.input, metadata)
    sample = reference_sample(dataset.comments, args.sample_size)
    contents = csv_text(("sample_key", "text", "label"),
                        ((comment.key, private_csv_cell(comment.text), "") for comment in sample))
    publish(args.output.parent, {args.output.name: (contents, "utf-8-sig")})
    print(f"有效评论 {len(dataset.comments)} 条，固定抽取 {len(sample)} 条，标注模板位于 {args.output}")


def private_csv_cell(text):
    if text.startswith(("=", "+", "-", "@")):
        return "'" + text
    return text


def check_destinations(args):
    if bool(args.public_output) != bool(args.public_terms):
        raise ValueError("生成公开报告时须同时提供 --public-output 和 --public-terms")
    private_root = args.output.resolve()
    if args.public_output:
        public_root = args.public_output.resolve()
        if private_root.is_relative_to(public_root) or public_root.is_relative_to(private_root):
            raise ValueError("本地详版和公开版须写入互不包含的目录")
    inputs = {path.resolve() for path in
              (args.input, args.metadata, args.annotations, args.lexicon, args.public_terms, args.font) if path}
    outputs = {args.output / name for name in ("report.html", "predictions.csv", "word-frequencies.csv", "summary.json")}
    if args.public_output:
        outputs.update(args.public_output / name for name in ("index.html", "summary.json"))
    for directory in (args.output, args.public_output):
        if directory:
            outputs.update(directory / "assets" / name
                           for name in ("case.css", "distribution.png", "timeline.png", "wordcloud.png"))
    if inputs & {path.resolve() for path in outputs}:
        raise ValueError("分析输出路径必须与输入文件不同")


def run_case(args):
    check_destinations(args)
    metadata = CaseMetadata.load(args.metadata)
    dataset = read_case(args.input, metadata)
    sample = reference_sample(dataset.comments, args.sample_size)
    references = read_references(args.annotations, sample)
    try:
        predictions, split, analysis = analyze(
            dataset.comments, sample, references, SentimentLexicon.load(args.lexicon),
        )
    except ModuleNotFoundError as error:
        raise ValueError("请先安装 requirements-analysis.txt 中的分析依赖") from error

    first_date = analysis["daily"][0]["date"]
    last_date = analysis["daily"][-1]["date"]
    summary = {
        "source": {
            "title": metadata.title,
            "kind": metadata.kind,
            "description": metadata.source,
            "collected_on": metadata.collected_on.isoformat() if metadata.collected_on else None,
            "posts": dataset.post_count if metadata.kind == "recent" else None,
            "access": metadata.access,
            "annotation_method": metadata.annotation_method,
        },
        "coverage": {"from": first_date, "to": last_date},
        "cleaning": dataset.counts,
        "seed": SAMPLE_SEED,
        **analysis,
    }
    font = chinese_font(args.font)
    css = Path(__file__).with_name("case.css").read_text(encoding="utf-8")
    try:
        assets = {
            "assets/case.css": (css, "utf-8"),
            "assets/distribution.png": (distribution_png(summary["distributions"], font), None),
            "assets/timeline.png": (timeline_png(summary["daily"], font), None),
        }
        terms = frequent_terms(dataset.comments)
        local_cloud = wordcloud_png(terms, font)
        public_files = {}
        if args.public_output:
            allowed = set(args.public_terms.read_text(encoding="utf-8").split())
            public_terms = frequent_terms(dataset.comments, allowed)
            public_summary = {**summary, "terms": public_terms}
            legacy_link = "legacy.html" if (args.public_output / "legacy.html").is_file() else None
            public_files = {
                **assets,
                "assets/wordcloud.png": (wordcloud_png(public_terms, font), None),
                "index.html": (render_case(public_summary, public=True, legacy_link=legacy_link), "utf-8"),
                "summary.json": (json.dumps(public_summary, ensure_ascii=False, indent=2) + "\n", "utf-8"),
            }
    except ModuleNotFoundError as error:
        raise ValueError("请先安装 requirements-analysis.txt 中的绘图依赖") from error

    comments = sorted(dataset.comments, key=lambda comment: comment.date)
    detail_rows = (
        (comment.key, comment.date.isoformat(), private_csv_cell(comment.raw_text),
         *(predictions[comment.key][method] for method in METHODS),
         references.get(comment.key, ""), split.get(comment.key, ""))
        for comment in comments
    )
    detail = csv_text(("sample_key", "date", "text", *METHODS, "reference", "split"), detail_rows)
    frequencies = csv_text(("term", "count", "documents"),
                           ((row["term"], row["count"], row["documents"]) for row in terms))
    local_summary = {**summary, "terms": terms}
    local_report = render_case(
        local_summary, public=False, comments=comments, predictions=predictions, split=split, references=references,
    )
    publish(args.output, {
        **assets,
        "assets/wordcloud.png": (local_cloud, None),
        "report.html": (local_report, "utf-8"),
        "predictions.csv": (detail, "utf-8-sig"),
        "word-frequencies.csv": (frequencies, "utf-8-sig"),
        "summary.json": (json.dumps(local_summary, ensure_ascii=False, indent=2) + "\n", "utf-8"),
    })
    print(f"分析完成，清洗后 {len(comments)} 条评论，本地详版位于 {args.output}")
    if public_files:
        publish(args.public_output, public_files)
        print(f"公开版预览位于 {args.public_output}")


def add_case_commands(commands):
    sampling = commands.add_parser("case-sample", help="清洗案例 CSV 并生成固定抽样的标注模板")
    running = commands.add_parser("case", help="运行三套方法并生成批量案例报告")
    for command in (sampling, running):
        command.add_argument("--input", type=Path, required=True, help="私有评论 CSV")
        command.add_argument("--metadata", type=Path, required=True, help="案例元数据 JSON")
        command.add_argument("--sample-size", type=int, default=120, help="抽样标注的条数")
        command.add_argument("--output", type=Path, required=True, help="输出位置")
    sampling.set_defaults(run=sample_case)
    running.set_defaults(run=run_case)
    running.add_argument("--annotations", type=Path, required=True, help="标注完成的私有 CSV")
    running.add_argument("--lexicon", type=Path, required=True, help="情感词典 JSON")
    running.add_argument("--font", type=Path, help="简体中文字库路径")
    running.add_argument("--public-output", type=Path, help="公开汇总报告输出目录")
    running.add_argument("--public-terms", type=Path, help="已复核、可进入公开词云的词项")
