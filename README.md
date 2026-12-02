# 微博评论情感分析

这个项目分析微博评论中的情感倾向，比较朴素贝叶斯、情感词典和基于字符级 TF‑IDF 的逻辑回归。数据集来自 2023 年 4 月的微博调休话题，共有 370 条有效评论。

[分析报告](https://xiongshark.github.io/weibo-sentiment-analysis/) · [系统设计](docs/legacy.html) · [汇总数据](docs/summary.json)

![朴素贝叶斯、情感词典和逻辑回归对同批微博评论给出的预测占比](docs/assets/distribution.png)

## 数据与分析

- **数据清洗。** 383 条评论中有 8 条清洗后为空，5 条重复。有效评论分布在 4 月 10 日至 29 日之间的 13 天。
- **模型评估。** 120 条带参考标签的评论分为 84 条训练样本和 36 条留出样本。三分类留出集上的逻辑回归 Macro‑F1 为 0.410。
- **可视化。** 报告展示三种方法的情感分布、每日评论量、情感趋势、词云与模型评估结果。

## 快速开始

使用 Python 3.9 或以上版本运行自编样本。

```sh
python -m pip install -r requirements.txt
python -m weibo_sentiment train --input examples/train.csv --model build/model.json
python -m weibo_sentiment predict --input examples/comments.csv --model build/model.json --lexicon examples/lexicon.json --output build/demo --title "调休话题 · 自编样本"
python -m weibo_sentiment evaluate --input examples/comments.csv --model build/model.json --lexicon examples/lexicon.json
```

示例报告位于 `build/demo/report.html`。`preview/` 提供 12 条评论的演示结果。训练和评估使用 `text,label`，其中 `1` 为积极，`0` 为消极。预测使用 `text,date` 和可选的 `id`。

## 批量分析

使用 Python 3.11 或以上版本。将评论 CSV 放入 `data/private/comments.csv`。文本列可用 `text`、`content` 或 `评论内容`，日期列可用 `date` 或 `发布时间`。

```sh
python -m pip install -r requirements-analysis.txt
python -m weibo_sentiment case-sample --input data/private/comments.csv --metadata cases/holiday-adjustment-2023.json --output build/cases/holiday-adjustment-2023/annotation-template.csv
```

标注模板使用固定种子抽取 120 条评论。保留 `sample_key`，按下表填写 `label`，并保存为 `build/cases/holiday-adjustment-2023/references.csv`。

| 标签 | 判定规则 |
| --- | --- |
| 积极 | 支持这次调休或连休安排，或明确期待安排带来的休息、探亲和出行机会。 |
| 中性 | 查询时间、陈述计划或事实、讨论无关内容，或语境不足以判断态度。 |
| 消极 | 反对这次安排，或明确表达对补班、连续工作和假期计算方式的不满。对指向清楚的反讽按实际态度标注。 |

```sh
python -m weibo_sentiment case --input data/private/comments.csv --metadata cases/holiday-adjustment-2023.json --annotations build/cases/holiday-adjustment-2023/references.csv --lexicon examples/lexicon.json --output build/cases/holiday-adjustment-2023 --public-output docs --public-terms cases/holiday-adjustment-2023-terms.txt
```

报告和逐条预测保存在 `--output` 指定的目录，汇总报告写入 `--public-output` 指定的目录。绘图会查找系统中文字体，也可以通过 `--font /path/to/chinese-font.ttc` 指定。
