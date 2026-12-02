import argparse
import csv
import io
import sys
from pathlib import Path

from .artifacts import publish
from .bayes import NaiveBayes
from .case import add_case_commands
from .data import BINARY_LABELS, NEUTRAL, Prediction, read_comments, read_labeled
from .lexicon import SentimentLexicon
from .report import render_report


def train(args):
    if args.input.resolve() == args.model.resolve():
        raise ValueError("模型输出路径必须与训练 CSV 不同")
    model = NaiveBayes.train(read_labeled(args.input))
    publish(args.model.parent, {args.model.name: (model.to_json(), "utf-8")})
    print(f"训练完成，模型位于 {args.model}")


def predict(args):
    destinations = {args.output / "predictions.csv", args.output / "report.html"}
    inputs = {path.resolve() for path in (args.input, args.model, args.lexicon)}
    if inputs & {destination.resolve() for destination in destinations}:
        raise ValueError("预测输出路径必须与输入文件不同")

    bayes = NaiveBayes.load(args.model)
    lexicon = SentimentLexicon.load(args.lexicon)
    predictions = [
        Prediction(comment, bayes.predict(comment.text), lexicon.predict(comment.text))
        for comment in read_comments(args.input)
    ]
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer)
    writer.writerow(("id", "date", "text", "bayes", "lexicon"))
    writer.writerows(
        (row.comment.id, row.comment.date, row.comment.text, row.bayes, row.lexicon)
        for row in predictions
    )
    publish(args.output, {
        "predictions.csv": (buffer.getvalue(), "utf-8-sig"),
        "report.html": (render_report(predictions, args.title), "utf-8"),
    })
    print(f"分析了 {len(predictions)} 条评论，结果位于 {args.output}")


def evaluate(args):
    bayes = NaiveBayes.load(args.model)
    lexicon = SentimentLexicon.load(args.lexicon)
    examples = list(read_labeled(args.input))
    binary = [(text, label) for text, label in examples if label in BINARY_LABELS]
    neutral = [text for text, label in examples if label == NEUTRAL]
    if not examples:
        raise ValueError("评估集为空")
    if binary:
        print(f"积极或消极的样本共 {len(binary)} 条")
        for name, method in (("朴素贝叶斯", bayes), ("情感词典", lexicon)):
            correct = sum(method.predict(text) == label for text, label in binary)
            print(f"{name}正确 {correct}/{len(binary)}")
    if neutral:
        correct = sum(lexicon.predict(text) == NEUTRAL for text in neutral)
        print(f"中性样本共 {len(neutral)} 条，情感词典识别 {correct}/{len(neutral)}")


def main():
    parser = argparse.ArgumentParser(description="微博评论情感分析")
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train", help="训练朴素贝叶斯")
    prediction = commands.add_parser("predict", help="运行两套方法并生成报告")
    evaluation = commands.add_parser("evaluate", help="用带标签的独立数据评估")

    for command in (training, prediction, evaluation):
        command.add_argument("--input", type=Path, required=True, help="输入 CSV")
        command.add_argument("--model", type=Path, required=True, help="朴素贝叶斯模型 JSON")
    for command in (prediction, evaluation):
        command.add_argument("--lexicon", type=Path, required=True, help="情感词典 JSON")
    prediction.add_argument("--output", type=Path, required=True, help="预测 CSV 和 HTML 报告的输出目录")
    prediction.add_argument("--title", default="微博评论情感分析", help="HTML 报告标题")
    training.set_defaults(run=train)
    prediction.set_defaults(run=predict)
    evaluation.set_defaults(run=evaluate)
    add_case_commands(commands)

    args = parser.parse_args()
    try:
        args.run(args)
    except (OSError, ValueError, KeyError, TypeError, csv.Error) as error:
        print(f"处理失败：{error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
