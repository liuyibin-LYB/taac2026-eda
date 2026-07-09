# TAAC2026 Demo 数据 EDA 报告

本报告基于 `main.py` 的运行结果整理，报告中的可视化图片由脚本保存到 `eda_outputs/figures/`。
样本量为 1000，转化相关观察属于探索性结论，后续需要在更大数据上复核。

## 1. 数据概览

- 行数：1000
- 列数：142

### 字段类别统计
`group` 是按字段名前缀和业务含义整理出来的字段组：`user_*` 表示用户侧特征，`item_*` 表示物品侧特征，`domain_*` 表示不同 domain 下的序列特征，`id_label` 是样本 ID、标签和时间字段。

| group | column_count |
| --- | --- |
| id_label | 5 |
| user_int | 54 |
| user_dense | 17 |
| item_int | 17 |
| item_dense | 4 |
| domain_a | 9 |
| domain_b | 14 |
| domain_c | 12 |
| domain_d | 10 |

### 数据类型统计
下面分两种口径看字段类型。`pandas dtype` 是 parquet 读入 DataFrame 后 pandas 看到的物理类型。本报告使用 `dtype_backend="numpy_nullable"` 读取 parquet，因此带缺失值的整数标量列会保留为 pandas 可空整数类型 `Int64` / `Int32`，但其中很多 list 字段仍会被 pandas 识别成 `object`。因此脚本又额外做了一层逻辑类型识别，把 list 字段单独标出来。

pandas dtype：

| pandas_dtype | column_count |
| --- | --- |
| object | 85 |
| Int64 | 56 |
| Int32 | 1 |

脚本识别后的逻辑类型：

| logical_type | column_count |
| --- | --- |
| list\<int64\> | 64 |
| Int64 | 56 |
| list\<float32\> | 21 |
| Int32 | 1 |

## 2. 样本维度分析

### label_type 分布
| label_type | count | rate |
| --- | --- | --- |
| 1 | 931 | 93.10% |
| 2 | 69 | 6.90% |

![label distribution](eda_outputs/figures/label_distribution.png)

### 正负样本比例与类别不平衡
- 正样本定义：`label_type=2`
- 负样本定义：`label_type=1`
- 正样本数：69，占比 6.90%
- 负样本数：931，占比 93.10%
- 负正样本比约为 `13.49:1`，类别不平衡明显。

### timestamp / label_time 时间跨度
| field | count | mean | min | q25 | median | q75 | max |
| --- | --- | --- | --- | --- | --- | --- | --- |
| timestamp | 1000 | 2026-04-14 23:46:58 | 2026-04-09 16:08:20 | 2026-04-12 09:55:20 | 2026-04-15 03:18:51 | 2026-04-17 13:26:28 | 2026-04-19 15:46:37 |
| label_time | 1000 | 2026-04-15 00:06:18 | 2026-04-09 16:08:34 | 2026-04-12 10:09:48 | 2026-04-15 03:39:37 | 2026-04-17 13:39:53 | 2026-04-20 06:32:16 |

### label_time - timestamp 延迟分布
| sample | count | mean | std | min | q25 | median | q75 | max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all | 1000 | 00:19:19 | 02:12:45 | 00:00:01 | 00:01:58 | 00:05:15 | 00:11:53 | 2 days 10:23:28 |
| label_type=1 | 931 | 00:10:02 | 00:17:39 | 00:00:01 | 00:01:51 | 00:05:01 | 00:11:26 | 04:22:42 |
| label_type=2 | 69 | 02:24:42 | 08:07:22 | 00:00:11 | 00:04:00 | 00:09:02 | 00:19:19 | 2 days 10:23:28 |

![delay by label](eda_outputs/figures/delay_by_label.png)

上图是按分钟区间分桶后的延迟分布直方图，横轴为 `label_time - timestamp` 的时间桶，纵轴为每个 `label_type` 内部归一化后的占比。正样本的延迟均值和中位数都高于负样本，但均值受少数长延迟样本影响较大。`label_time` 和延迟特征是标签产生后才知道的信息，建模时要防止时间泄漏。

## 3. 非序列特征分析

### user_int / user_dense / item_int / item_dense 数量
这里的 `scalar` 表示每个样本只有一个值的字段，例如一个整数或浮点数；`list` 表示每个样本是一组值的字段，例如 ID 列表或 dense 向量。

| group | total | scalar | list | type_distribution |
| --- | --- | --- | --- | --- |
| user_int | 54 | 36 | 18 | Int64: 36, list\<int64\>: 18 |
| user_dense | 17 | 0 | 17 | list\<float32\>: 17 |
| item_int | 17 | 16 | 1 | Int64: 16, list\<int64\>: 1 |
| item_dense | 4 | 0 | 4 | list\<float32\>: 4 |

### 稀疏特征 cardinality
这里的 `cardinality` 指字段的基数，也就是该字段中不同取值的数量。对于 list 字段，会先把所有样本中的 list 展平，再统计其中出现过多少种不同取值。

| group | column | logical_type | cardinality |
| --- | --- | --- | --- |
| user_int | user_int_feats_116 | list\<int64\> | 14484 |
| user_int | user_int_feats_121 | list\<int64\> | 2338 |
| user_int | user_int_feats_117 | list\<int64\> | 1738 |
| item_int | item_int_feats_11 | list\<int64\> | 990 |
| user_int | user_int_feats_122 | list\<int64\> | 858 |
| user_int | user_int_feats_111 | list\<int64\> | 811 |
| item_int | item_int_feats_16 | Int64 | 789 |
| item_int | item_int_feats_119 | Int64 | 642 |
| user_int | user_int_feats_54 | Int64 | 550 |
| user_int | user_int_feats_66 | list\<int64\> | 455 |

![top sparse cardinality](eda_outputs/figures/top_sparse_cardinality.png)

高 cardinality 字段主要来自多值 user_int 和部分 item_int。建模时不能简单 one-hot，否则维度会非常高。常见处理方式包括：用 embedding 学习 ID 的低维向量表示；用 hash bucket 把大量 ID 映射到固定数量的桶；用频次截断过滤极低频取值；或只保留出现次数最高的 top-N 取值，其余归为“其他”。

### 缺失率 / null 率 / 空 list 比例
第一张表按字段组汇总缺失情况。`mean_missing` 是该组字段的平均缺失率，`max_missing` 是该组里缺失最严重字段的缺失率。`mean_empty` 和 `max_empty` 只对 list 字段有意义，表示非缺失 list 中空数组的比例；如果字段不是 list，则记为 `N/A`。

| group | columns | mean_missing | max_missing | mean_empty | max_empty |
| --- | --- | --- | --- | --- | --- |
| id_label | 5 | 0.00% | 0.00% | N/A | N/A |
| user_int | 54 | 25.92% | 92.00% | 0.00% | 0.00% |
| user_dense | 17 | 7.49% | 47.00% | 0.00% | 0.00% |
| item_int | 17 | 18.79% | 88.10% | 0.00% | 0.00% |
| item_dense | 4 | 4.42% | 7.80% | 0.00% | 0.00% |
| domain_a | 9 | 0.00% | 0.00% | 0.00% | 0.00% |
| domain_b | 14 | 0.80% | 0.80% | 0.00% | 0.00% |
| domain_c | 12 | 0.00% | 0.00% | 0.00% | 0.00% |
| domain_d | 10 | 2.80% | 2.80% | 0.00% | 0.00% |

第二张表列出缺失率最高的字段。这里 `missing_rate` 和 `null_rate` 在当前数据里含义基本一致，都是字段值为空的比例；`empty_list_rate` 只用于 list 字段。

| group | column | kind | logical_type | missing_rate | empty_list_rate |
| --- | --- | --- | --- | --- | --- |
| user_int | user_int_feats_101 | scalar | Int64 | 92.00% | N/A |
| user_int | user_int_feats_102 | scalar | Int64 | 90.60% | N/A |
| user_int | user_int_feats_103 | scalar | Int64 | 89.00% | N/A |
| item_int | item_int_feats_84 | scalar | Int64 | 88.10% | N/A |
| item_int | item_int_feats_83 | scalar | Int64 | 88.10% | N/A |
| item_int | item_int_feats_85 | scalar | Int64 | 88.10% | N/A |
| user_int | user_int_feats_109 | scalar | Int64 | 87.00% | N/A |
| user_int | user_int_feats_100 | scalar | Int64 | 84.40% | N/A |
| user_int | user_int_feats_99 | scalar | Int64 | 82.90% | N/A |
| user_int | user_int_feats_86 | scalar | Int64 | 70.60% | N/A |

![top missing features](eda_outputs/figures/top_missing_features.png)

`N/A` 表示该字段不是 list，因此没有“空 list 比例”这个概念。所有 list 字段在非缺失时空 list 比例为 0，缺失主要表现为整列值为 null/NA，而不是空数组。

## 4. 序列特征分析

### domain_a/b/c/d channel 构成
| domain | channel_count | channel_ids |
| --- | --- | --- |
| domain_a | 9 | 38, 39, 40, 41, 42, 43, 44, 45, 46 |
| domain_b | 14 | 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 88 |
| domain_c | 12 | 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 47 |
| domain_d | 10 | 17, 18, 19, 20, 21, 22, 23, 24, 25, 26 |

### 每个 channel 的长度分布与 domain 差异
同一 domain 内各 channel 长度一致，意思是同一个样本中，某个 domain 下的多个序列列长度相同。例如 `domain_a_seq_38`、`domain_a_seq_39`、...、`domain_a_seq_46` 对同一个样本都有相同的 list 长度。这样可以认为这些 channel 是同一条行为序列的不同属性列，后续能按相同下标对齐：第 `k` 个位置上的多个 channel 值共同描述第 `k` 次行为事件。因此下表用每个 domain 的代表 channel 汇总长度；完整逐 channel 统计可由 `main.py` 中的 `get_seq_len_dist()` 复现。

长度统计里的 `p25_len`、`median_len`、`p75_len` 分别表示 25 分位数、中位数和 75 分位数。

| domain | channel_count | missing_rate | empty_list_rate | min_len | p25_len | mean_len | median_len | p75_len | max_len |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| domain_a | 9 | 0.00% | 0.00% | 3 | 172.75 | 556.71 | 394.50 | 792.75 | 1922 |
| domain_b | 14 | 0.80% | 0.00% | 1 | 66.75 | 431.06 | 230.50 | 670.25 | 1964 |
| domain_c | 12 | 0.00% | 0.00% | 1 | 143.00 | 373.39 | 259.50 | 457.25 | 3918 |
| domain_d | 10 | 2.80% | 0.00% | 1 | 462.00 | 1214.30 | 1087.50 | 1857.75 | 3924 |

### 空序列比例与 channel 对齐
`all_na_count` 表示该 domain 下所有 channel 都缺失的样本数；`any_na_count` 表示该 domain 下至少一个 channel 缺失的样本数。当前 `domain_b` 和 `domain_d` 的 `all_na_count` 等于 `any_na_count`，说明它们一旦缺失，就是整个 domain 的所有 channel 一起缺失，而不是只缺某一个 channel。`length_mismatch_count` 表示同一样本中该 domain 内不同 channel 的 list 长度不一致的样本数。表中的 `N/A` 表示没有发现对应样本。

| domain | all_na_count | any_na_count | length_mismatch_count | all_na_rows | length_mismatch_rows |
| --- | --- | --- | --- | --- | --- |
| domain_a | 0 | 0 | 0 | N/A | N/A |
| domain_b | 8 | 8 | 0 | 354, 380, 436, 498, 648, 733, 799, 984 | N/A |
| domain_c | 0 | 0 | 0 | N/A | N/A |
| domain_d | 28 | 28 | 0 | 20, 35, 39, 67, 102, 108, 130, 141, 162, 339, 354, 370, 431, 464, 501, 579, 586, 591, 675, 678, 711, 738, 745, 774, 816, 861, 964, 989 | N/A |

脚本未发现同一 domain 内 channel 长度不一致的样本，说明 domain 内 channel 可以按相同 index 对齐成行为事件。

### 正负样本下序列长度差异
这里额外观察“长序列样本”是否更容易转化。具体做法是：对每个 domain，取序列长度排名前 25% 的样本作为长序列样本，也就是 `long_q75`。然后计算这部分样本的正样本率，并与全体样本正样本率比较。如果 `long_q75_lift > 1`，说明长序列样本中的正样本占比高于整体平均水平，序列长度可能对转化有区分能力。

表中的 `neg_*` 表示负样本统计，`pos_*` 表示正样本统计，`pos_minus_neg_*` 表示正样本减去负样本。这个差值为正，说明正样本序列更长；为负，说明正样本序列更短。

| domain | neg_mean_len | pos_mean_len | pos_minus_neg_mean_len | neg_median_len | pos_median_len | pos_minus_neg_median_len | long_q75_pos_rate | long_q75_lift |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| domain_a | 547.23 | 684.51 | 137.27 | 388 | 520 | 132 | 9.60% | 1.39 |
| domain_b | 424.96 | 512.65 | 87.69 | 227 | 305 | 78 | 9.68% | 1.40 |
| domain_c | 369.68 | 423.54 | 53.86 | 254 | 298 | 44 | 8.00% | 1.16 |
| domain_d | 1217.20 | 1173.78 | -43.41 | 1088 | 1035 | -53 | 6.17% | 0.89 |

![domain length by label](eda_outputs/figures/domain_length_by_label.png)

`domain_a/b/c` 中正样本序列整体更长，`domain_d` 则略短，说明不同 domain 的行为语义可能不同，不宜简单合并为一个总序列长度。

## 5. 转化相关观察

### 正负样本差异最大的字段
这里先只看 scalar 数值字段，比较正样本和负样本的均值差异。`pos_mean` 是正样本均值，`neg_mean` 是负样本均值，`mean_diff = pos_mean - neg_mean`。

`abs_smd` 是标准化均值差的绝对值，不是 min-max 归一化。脚本里的计算方式是：

```text
smd = (pos_mean - neg_mean) / sqrt((pos_var + neg_var) / 2)
abs_smd = abs(smd)
```

其中 `pos_var` 和 `neg_var` 分别是正负样本在该字段上的方差，计算前会先去掉缺失值。直观理解：`abs_smd` 表示正负样本均值差相当于多少个“合并后的标准差”。这样可以把不同量纲的字段放在一起排序；数值越大，说明正负样本在该字段上的均值差异越明显。该表只是 EDA 观察，不等同于最终模型的特征重要性。

| group | column | pos_mean | neg_mean | mean_diff | abs_smd | pos_missing_rate | neg_missing_rate | missing_rate_diff |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| item_int | item_int_feats_85 | 338.2000 | 642.5872 | -304.3872 | 0.7234 | 85.51% | 88.29% | -2.78% |
| item_int | item_int_feats_84 | 70 | 105.3303 | -35.3303 | 0.6076 | 85.51% | 88.29% | -2.78% |
| user_int | user_int_feats_103 | 2.1250 | 2.5490 | -0.4240 | 0.5175 | 88.41% | 89.04% | -0.64% |
| item_int | item_int_feats_83 | 12 | 16.3394 | -4.3394 | 0.5081 | 85.51% | 88.29% | -2.78% |
| user_int | user_int_feats_109 | 3.7857 | 2.8103 | 0.9754 | 0.4073 | 79.71% | 87.54% | -7.83% |
| item_int | item_int_feats_114 | 12.7826 | 10.5951 | 2.1875 | 0.3254 | 0.00% | 0.00% | 0.00% |
| item_int | item_int_feats_13 | 3.9855 | 4.4984 | -0.5129 | 0.2997 | 0.00% | 0.00% | 0.00% |
| user_int | user_int_feats_102 | 3 | 2.9639 | 0.0361 | 0.2722 | 84.06% | 91.08% | -7.03% |
| user_int | user_int_feats_96 | 3.8889 | 3.7978 | 0.0911 | 0.2438 | 60.87% | 70.78% | -9.91% |
| user_int | user_int_feats_101 | 3 | 2.9733 | 0.0267 | 0.2325 | 92.75% | 91.94% | 0.81% |

下面单独看“字段是否缺失”在正负样本之间是否不同。`missing_rate_diff = pos_missing_rate - neg_missing_rate`，如果是负数，表示正样本中这个字段更少缺失。缺失率差异较大的字段，后续可以考虑增加 `is_null` 指示特征，让模型显式知道这个字段是否缺失。

| group | column | pos_missing_rate | neg_missing_rate | missing_rate_diff |
| --- | --- | --- | --- | --- |
| user_int | user_int_feats_108 | 39.13% | 54.99% | -15.86% |
| user_int | user_int_feats_86 | 56.52% | 71.64% | -15.12% |
| user_int | user_int_feats_94 | 42.03% | 55.53% | -13.50% |
| user_int | user_int_feats_97 | 21.74% | 33.94% | -12.20% |
| user_int | user_int_feats_104 | 30.43% | 41.78% | -11.35% |
| user_int | user_int_feats_96 | 60.87% | 70.78% | -9.91% |
| user_int | user_int_feats_107 | 28.99% | 37.16% | -8.18% |
| user_int | user_int_feats_99 | 75.36% | 83.46% | -8.10% |
| user_int | user_int_feats_109 | 79.71% | 87.54% | -7.83% |
| user_int | user_int_feats_102 | 84.06% | 91.08% | -7.03% |

这些字段的缺失状态可能本身含有信息，后续建议加入 `is_null` 指示特征，而不是只做简单填充。

### 正负样本的 list/序列长度差异
本节比较正负样本在 list/序列长度上的差异。从当前样例看，`domain_a/b/c` 的正样本序列整体更长；其中 `domain_a/b` 最长 25% 样本的正样本率约为整体平均正样本率的 1.4 倍。这里的 `lift` 指“某一组样本的正样本率 / 全体样本正样本率”。

下面这张表来自 `main.py` 中的 `get_list_len_diff_by_label()`。脚本会遍历所有 list 字段，先把每个样本的 list 转成长度，再分别计算正样本和负样本的平均长度。`mean_len_diff = pos_mean_len - neg_mean_len`，如果为正，表示正样本对应的 list 更长。原始结果按 `abs_smd_len` 从大到小排序。`abs_smd_len` 的计算方式和前面的 `abs_smd` 类似。

由于同一个 domain 内各 channel 长度一致，多个 `domain_a_seq_*` 会出现相同结果。报告中把这些重复 channel 合并成代表行，解读时应把它们看成同一个 domain 的序列长度信号，而不是多个独立结论。

| group | representative_column | pos_mean_len | neg_mean_len | mean_len_diff | abs_smd_len |
| --- | --- | --- | --- | --- | --- |
| user_dense | user_dense_feats_64 | 4.0317 | 3.3402 | 0.6915 | 0.2996 |
| user_int | user_int_feats_64 | 4.0317 | 3.3402 | 0.6915 | 0.2996 |
| domain_a | domain_a_seq_38 等 | 684.5072 | 547.2342 | 137.2731 | 0.2687 |
| user_int | user_int_feats_63 | 2.9048 | 2.5439 | 0.3609 | 0.2407 |
| user_dense | user_dense_feats_63 | 2.9048 | 2.5439 | 0.3609 | 0.2407 |
| user_int | user_int_feats_122 | 11.3623 | 10.0938 | 1.2685 | 0.1889 |
| domain_b | domain_b_seq_67 等 | 512.6522 | 424.9621 | 87.6901 | 0.1784 |

### 高正样本率的具体取值
这张表关注具体取值对应的正样本率，而不是整个字段的均值。`count` 是该取值出现的样本数，`pos_count` 是其中正样本数，`pos_rate = pos_count / count`。`lift = pos_rate / 全局正样本率`，大于 1 表示该取值对应的正样本率高于整体平均水平。

| column | value | count | pos_count | pos_rate | lift |
| --- | --- | --- | --- | --- | --- |
| item_int_feats_119 | 17288 | 21 | 8 | 38.10% | 5.52 |
| item_int_feats_6 | 62 | 11 | 4 | 36.36% | 5.27 |
| item_int_feats_7 | 165 | 11 | 4 | 36.36% | 5.27 |
| item_int_feats_12 | 165 | 11 | 4 | 36.36% | 5.27 |
| item_int_feats_10 | 171 | 18 | 5 | 27.78% | 4.03 |
| item_int_feats_5 | 292 | 11 | 3 | 27.27% | 3.95 |
| user_int_feats_56 | 275 | 11 | 3 | 27.27% | 3.95 |
| user_int_feats_109 | 6 | 15 | 4 | 26.67% | 3.86 |
| item_int_feats_9 | 20 | 23 | 6 | 26.09% | 3.78 |
| user_int_feats_57 | 25 | 13 | 3 | 23.08% | 3.34 |

这些高 lift 取值的样本数仍然偏小，只能作为候选信号，不能直接作为稳定结论。

### 可能对模型有帮助的特征工程方向
- 序列长度特征：为每个 domain 增加 `seq_len`、`log_seq_len`、是否超过 p75、是否整个 domain 缺失等特征，用来捕捉“行为序列长短”与转化的关系。
- 分 domain 处理序列：`domain_a/b/c` 的长序列更偏正样本，`domain_d` 方向不同，因此建议分别建特征，不要只合成一个总序列长度。
- 缺失指示特征：对高缺失字段，在填充值之外增加 `is_null` 特征，因为“是否缺失”本身可能和转化有关。
- 高 cardinality 稀疏特征：对取值很多的 ID 类字段，用 embedding、hash bucket、频次截断或 top-N 保留，避免 one-hot 维度过高。
- 多值 list 特征：对于 list 字段，除了保留原始序列外，还可以提取长度、去重后的取值数量、是否包含高正样本率取值、最近 K 个取值等统计特征。
- 对齐序列 channel：同一 domain 内相同 index 的多个 channel 可以拼成一次行为事件，再做最近 K 截断、池化统计或 attention 序列模型。

## 6. 总结

### 类别是否严重不平衡
是。正样本率为 6.90%，负正样本比约 `13.49:1`。在这种情况下，即使模型大部分时候预测负样本，accuracy 也可能很高，因此后续评价应重点看 AUC、PR-AUC、Recall@K、NDCG 等更关注排序和少数类识别能力的指标。

### 哪些特征可能重要
下面这些是 EDA 阶段观察到的候选信号，不是最终模型重要性结论：

- `domain_a/b/c` 的序列长度，尤其 `domain_a`，正样本平均序列更长。
- 部分 item_int 字段，例如 `item_int_feats_85/84/83/114/13`，正负样本均值差异较明显。
- 部分 user_int 字段，例如 `user_int_feats_103/109`，以及缺失率差异明显的 `user_int_feats_108/86/94/97/104`。
- 高 cardinality 稀疏字段，例如 `user_int_feats_116/121/117`、`item_int_feats_11/16/119`，可能需要专门的 ID 类特征处理。

### 后续建模要注意什么
- 防止时间泄漏：`label_time` 和延迟特征需要确认线上预测时是否可用。
- 高缺失字段不要简单丢弃，建议同时验证缺失指示特征。
- 长序列最大长度超过 3000，直接入模成本高，需要截断、采样、池化或最近 K 策略。
- 小样本 lift 波动较大，具体取值的结论需要在全量数据上复核。
