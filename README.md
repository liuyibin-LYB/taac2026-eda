# TAAC2026 EDA

本项目用于对 `https://huggingface.co/datasets/TAAC2026/second_round_sample_1000` 做探索性数据分析（EDA），覆盖两个维度：

- 样本维度：样本总量、正负样本比例、类别不平衡情况、时间戳跨度、标签延迟分布。
- 特征维度：非序列特征数量、类型分布、稀疏特征基数、序列特征 channel 构成、序列长度分布、缺失 / 空值情况，并据此总结可能与转化相关的字段或序列模式。

## 环境要求

项目使用 [uv](https://docs.astral.sh/uv/) 管理 Python 环境，Python 版本要求见 `.python-version` 和 `pyproject.toml`。

首次运行前安装依赖，执行：

```powershell
uv sync
```

## 如何复现

在仓库根目录运行：

```powershell
uv run main.py
```

`main.py` 会在终端打印 EDA 所需的核心统计，并生成报告中使用的可视化图片。

## 交付物

| 路径 | 说明 |
|---|---|
| `main.py` | 可复现分析脚本，含必要图表代码 |
| `eda_report.md` | 最终 EDA 报告，包含统计和可视化 |
| `eda_outputs/figures/` | 报告中使用的可视化图片 |

## 图表输出

运行脚本后会生成以下图片：

| 图片 | 说明 |
|---|---|
| `eda_outputs/figures/label_distribution.png` | label 分布 |
| `eda_outputs/figures/delay_by_label.png` | 正负样本 label 时间延迟分布 |
| `eda_outputs/figures/domain_length_by_label.png` | 正负样本下不同 domain 的平均序列长度 |
| `eda_outputs/figures/top_missing_features.png` | 缺失率最高的字段 |
| `eda_outputs/figures/top_sparse_cardinality.png` | cardinality 最高的稀疏特征 |

## 脚本结构

`main.py` 的核心流程是：

1. 读取 parquet 数据。
2. 生成 `categories` 字段分组对象。
3. 打印样本维度统计：行列数、label 分布、时间跨度、label 延迟。
4. 打印非序列特征统计：数量、类型分布、稀疏特征 cardinality、缺失率。
5. 打印序列特征统计：domain channel、序列长度、正负样本长度差异。
6. 打印转化相关观察候选：scalar 差异、缺失率差异、list 长度差异、value lift。
7. 生成报告使用的可视化图片。
