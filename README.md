# 微博评论情感分析

**真实案例覆盖 370 条有效评论，三套方法使用同一批数据，另留出 36 条用于评估。**

这个项目来自 2023 年的桌面情感分析系统。本次用当年留档的「调休话题」评论重跑分析，保留朴素贝叶斯与情感词典，并加入字符级 TF‑IDF 和逻辑回归。采样集中在 2023 年 4 月 10 日，当天的 299 条评论占整个样本的 80.8%。

[打开案例报告](docs/index.html) · [查看项目沿革](docs/legacy.html) · [查看汇总数据](docs/summary.json)

![朴素贝叶斯、情感词典和逻辑回归对同批微博评论给出的预测占比](docs/assets/distribution.png)

## 实跑内容

- **清洗与统计。** 读入 383 行，清洗后无文本 8 行，重复 5 行。最终 370 条覆盖北京时间 2023 年 4 月 10–29 日，评论分布在 13 天。
- **模型对比。** 在 120 条固定抽样上使用独立参考标签，84 条训练、36 条留出。三分类展示 Macro‑F1、混淆矩阵和各类样本数。贝叶斯另在同一留出集的正负子集比较。
- **评估中的主要发现。** 逻辑回归在三分类留出集的 Macro‑F1 为 0.410，3 条参考为积极的样本均被预测为消极。两套旧方法在全量样本上给出的分布也差异很大，说明模型选择会直接影响案例结论。
- **可视化。** 报告包含三种方法的情感分布、每日评论量与情感占比、高频词词云与计数，以及典型标签分歧。

## 用自编样本快速运行

这一流程支持 Python 3.9 及以上版本。建议在虚拟环境中安装依赖。

```sh
python -m pip install -r requirements.txt
python -m weibo_sentiment train --input examples/train.csv --model build/model.json
python -m weibo_sentiment predict --input examples/comments.csv --model build/model.json --lexicon examples/lexicon.json --output build/demo --title "调休话题 · 自编样本"
python -m weibo_sentiment evaluate --input examples/comments.csv --model build/model.json --lexicon examples/lexicon.json
```

`build/demo/report.html` 可离线打开。`preview/` 保存了原来的 12 条样本演示。训练和评估使用 `text,label`，其中 `1` 为积极、`0` 为消极。预测使用 `text,date` 和可选的 `id`。CSV 兼容 UTF‑8 BOM 和旧版列名 `content`、`评论内容`、`发布时间`、`评论id`。

## 复跑 2023 年案例

批量案例需要 Python 3.11 或以上版本。以下命令读取与 repo/ 同级的 original/，公开仓库提供代码、汇总结果和自编样本。

```sh
python -m pip install -r requirements-analysis.txt
python -m weibo_sentiment case-sample --input '../original/pythonProject/情感分析/#调休话题#.csv' --metadata cases/holiday-adjustment-2023.json --output build/cases/holiday-adjustment-2023/annotation-template.csv
```

标注模板固定抽取 120 条。保留 `sample_key`，依据下列规则填写 `label`。运行时，标注文件可只保留 `sample_key,label` 两列。本次实跑的标注文件随本地详版保存在 `build/cases/holiday-adjustment-2023/`。

| 标签 | 判定规则 |
| --- | --- |
| 积极 | 支持这次调休或连休安排，或明确期待安排带来的休息、探亲和出行机会。 |
| 中性 | 查询时间、陈述计划或事实、讨论无关内容，或语境不足以判断态度。 |
| 消极 | 反对这次安排，或明确表达对补班、连续工作和假期计算方式的不满。对指向清楚的反讽按实际态度标注。 |

```sh
python -m weibo_sentiment case --input '../original/pythonProject/情感分析/#调休话题#.csv' --metadata cases/holiday-adjustment-2023.json --annotations build/cases/holiday-adjustment-2023/references.csv --lexicon examples/lexicon.json --output build/cases/holiday-adjustment-2023 --public-output docs --public-terms cases/holiday-adjustment-2023-terms.txt
```

- 批量命令在清洗时统一 Unicode 和空白，移除 HTML 标记、链接和提及，以忽略空白的清洗文本去重。保留每组首条有效记录。数据日期归到北京时间。相同语料、标签和参数使用种子 42 复跑。
- 逻辑回归在训练分区拟合 TF‑IDF 和模型。贝叶斯用同一训练分区的正负样本训练。词典以随仓库提供的自编词表作为规则基线。
- `build/cases/` 中的详版 HTML、逐条 CSV、参考标注和词频用来核验结果，留在本地。CSV 的疑似公式文本使用单引号转义，详版 HTML 保留原文。公开报告只消费聚合结果，以及人工筛选后在至少两条评论出现的词项。
- 绘图需要中文字体。工具会查找常见的系统字体，也可以加 `--font /path/to/chinese-font.ttc` 显式指定。字体只参与本地渲染。

## 后续案例与发布

近期案例优先分析「2027 年春节放假调休」。获准后，可把接口结果或授权导出统一为 `text,date,post_id,post_date` 四列。案例元数据沿用当前 JSON 结构，另填 `kind: recent`、`collected_on`（北京时间采样日期）及 `access: approved_api` 或 `authorized_export`。近期模式取含采样日在内的 30 天窗口，按至少 3 条来源微博、100 条有效评论验收。为第二个案例指定独立的本地输出和公开子目录。来源帖子 ID 用于核验和汇总，公开报告展示来源描述、采样日期与来源微博数。

`docs/` 是公开预览的完整静态目录。审核预览后，GitHub Pages 由 `main` 分支的 `/docs` 发布。原始评论、账号字段和技术文档原件保留于本地。

