import re
import sys
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


FIGURE_DIR = Path('eda_outputs/figures')


def load_data():
    """读取数据；使用 pandas 可空 dtype，避免含缺失值的整数列被读成 float。"""
    df = pd.read_parquet(
        "hf://datasets/TAAC2026/second_round_sample_1000/demo_1000.parquet",
        engine="pyarrow",
        dtype_backend="numpy_nullable",
    )
    return df


def print_data_overview(df):
    """1. 数据概览：行列数、pandas dtype 分布。"""
    print(df.shape)
    print(df.dtypes.value_counts())


def print_label_time_summary(df):
    """2. 样本维度分析：label 分布、时间跨度、label 延迟。"""
    counter = df['label_type'].value_counts()
    print(counter)

    for key, count in counter.items():
        percentage = (count / df.shape[0]) * 100
        print(f"label_type={key}: 数量为{count}, 百分比为{percentage:.2f}%")

    timestamp = pd.to_datetime(df['timestamp'], unit='s')
    print(timestamp.describe())

    label_time = pd.to_datetime(df['label_time'], unit='s')
    print(label_time.describe())

    # label_time - timestamp 可以理解为从曝光/行为时间到打标时间的延迟。
    print((label_time - timestamp).describe())


def detect_actual_type(i, series):
    """检测列的真实类型，区分标量和 list。

    dtype_backend="numpy_nullable" 会保留标量整数列的 Int64 / Int32 类型；
    但 list 列仍经常会显示成 object，
    所以这里会取第一个非空值，进一步判断它到底是 list<int64> 还是 list<float32>。
    """
    dtype_str = str(series.dtype)

    if dtype_str == 'object':
        non_null = series.dropna()
        if non_null.empty:
            return dtype_str

        first_val = non_null.iloc[0]
        if isinstance(first_val, np.ndarray):
            if len(first_val) == 0:
                return f'list<{first_val.dtype.name}>'
            if isinstance(first_val[0], np.floating) and first_val.dtype.name == 'float32':
                return 'list<float32>'
            elif isinstance(first_val[0], np.integer) and first_val.dtype.name == 'int64':
                return 'list<int64>'
            else:
                print(type(first_val[0]))

    return dtype_str


def generate_data_dictionary(df):
    """把所有字段按比赛数据里的命名规则分组。

    categories 是后面所有统计共同使用的标准对象：
    - 第一层：字段大类，例如 user_int / item_dense / domain_seq
    - 第二层：真实类型，例如 Int64 / Int32 / list<int64>
    - 最里层：特征编号，例如 user_int_feats_62 里的 62
    这里只保存编号而不是完整列名，后面需要时再按统一前缀拼回原字段名。
    """
    columns = df.columns
    categories = {
        "id_label": [],
        "user_int": {},
        "user_dense": {},
        "item_int": {},
        "item_dense": {},
        "domain_seq": {'a': {}, 'b': {}, 'c': {}, 'd': {}}
    }

    for i, col in enumerate(columns):
        actual_type = detect_actual_type(i, df[col])

        if col in ['user_id', 'item_id', 'label_type', 'label_time', 'timestamp']:
            categories["id_label"].append((col, actual_type))
            continue

        # 比赛字段名本身带有大类和编号，正则解析后可以避免手工维护字段清单。
        match_user_int = re.match(r"user_int_feats_(\d+)", col)
        match_user_dense = re.match(r"user_dense_feats_(\d+)", col)
        match_item_int = re.match(r"item_int_feats_(\d+)", col)
        match_item_dense = re.match(r"item_dense_feats_(\d+)", col)
        match_domain = re.match(r"domain_([a-z])_seq_(\d+)", col)

        if match_user_int:
            categories["user_int"].setdefault(actual_type, []).append(int(match_user_int.group(1)))
        elif match_user_dense:
            categories["user_dense"].setdefault(actual_type, []).append(int(match_user_dense.group(1)))
        elif match_item_int:
            categories["item_int"].setdefault(actual_type, []).append(int(match_item_int.group(1)))
        elif match_item_dense:
            categories["item_dense"].setdefault(actual_type, []).append(int(match_item_dense.group(1)))
        elif match_domain:
            domain_letter = match_domain.group(1)
            categories["domain_seq"][domain_letter].setdefault(actual_type, []).append(int(match_domain.group(2)))

    return categories


def extract_ids(item):
    """递归提取所有的数字 ID。"""
    ids = []

    if isinstance(item, dict):
        # 如果是字典，遍历它的值继续往下找。
        for value in item.values():
            ids.extend(extract_ids(value))
    elif isinstance(item, (list, tuple)):
        # 如果是列表或元组，遍历里面的元素往下找。
        for element in item:
            ids.extend(extract_ids(element))
    elif isinstance(item, (int, float)):
        # 如果到底层了且是数字，抓取出来。
        ids.append(item)

    return ids


def print_feature_id_summary(categories):
    """统计所有特征编号，主要用来看编号是否有复用。"""
    all_ids = extract_ids(categories)
    unique_ids = Counter(all_ids)

    print(unique_ids)
    print(f"总编号数量（含重复）: {len(all_ids)}")
    print(f"唯一编号数量（已去重）: {len(unique_ids)}")


def get_field_category_counts(categories):
    """字段类别统计，和报告第 1 部分保持同一口径。

    这里统计的是“列数量”，不会把一个 list 字段内部的序列元素展开计数。
    """
    rows = [{'group': 'id_label', 'column_count': len(categories['id_label'])}]

    for group in ['user_int', 'user_dense', 'item_int', 'item_dense']:
        rows.append({
            'group': group,
            'column_count': sum(len(ids) for ids in categories[group].values()),
        })

    for domain, type_map in categories['domain_seq'].items():
        rows.append({
            'group': f'domain_{domain}',
            'column_count': sum(len(ids) for ids in type_map.values()),
        })

    return pd.DataFrame(rows).sort_values('group')


def get_logical_type_counts(categories):
    """脚本识别后的逻辑类型统计，例如 list<int64> / list<float32>。"""
    type_counter = Counter()

    for _, dtype in categories['id_label']:
        type_counter[dtype] += 1
    for group in ['user_int', 'user_dense', 'item_int', 'item_dense']:
        for dtype, ids in categories[group].items():
            type_counter[dtype] += len(ids)
    for type_map in categories['domain_seq'].values():
        for dtype, ids in type_map.items():
            type_counter[dtype] += len(ids)

    return (
        pd.DataFrame(type_counter.items(), columns=['logical_type', 'column_count'])
        .sort_values('column_count', ascending=False)
        .reset_index(drop=True)
    )


def print_non_seq_group_summary(categories):
    """3. 非序列特征分析：各组特征数量、类型分布。"""
    non_seq_groups = {
        'user_int': 'user_int_feats',
        'user_dense': 'user_dense_feats',
        'item_int': 'item_int_feats',
        'item_dense': 'item_dense_feats',
    }

    for group in non_seq_groups:
        total = sum(len(ids) for ids in categories[group].values())
        type_dist = {dtype: len(ids) for dtype, ids in categories[group].items()}
        print(f'{group}: 特征数={total}, 类型分布={type_dist}')


def flatten_values(series):
    """把标量列 / list 列都摊平成一个普通列表，方便算 cardinality。

    对 list 列，cardinality 统计的是所有序列元素合并后的不同取值数，
    不是“每一行有多少种序列模式”。
    """
    values = []

    for x in series:
        if isinstance(x, np.ndarray):
            values.extend(x.tolist())
        elif isinstance(x, (list, tuple)):
            values.extend(x)
        elif pd.notna(x):
            values.append(x)

    return values


def get_sparse_cardinality(df, categories):
    """计算稀疏特征的 cardinality。

    这里先只统计 user_int 和 item_int，因为它们是离散 ID 类特征；
    dense 特征通常是连续值或 embedding，不适合用 cardinality 理解。
    """
    cardinality_rows = []

    for group, prefix in {'user_int': 'user_int_feats', 'item_int': 'item_int_feats'}.items():
        for dtype, ids in categories[group].items():
            for i in ids:
                col = f'{prefix}_{i}'
                values = flatten_values(df[col])
                cardinality_rows.append({
                    'group': group,
                    'column': col,
                    'type': dtype,
                    'cardinality': len(set(values)),
                })

    sparse_cardinality = pd.DataFrame(cardinality_rows).sort_values('cardinality', ascending=False)
    return sparse_cardinality


def print_domain_channels(categories):
    """4. 序列特征分析：每个 domain 有多少 channel。"""
    for domain, type_map in categories['domain_seq'].items():
        ids = []
        for dtype, feature_ids in type_map.items():
            ids.extend(feature_ids)
        print(f'domain_{domain}: 通道数={len(ids)}, 通道={sorted(ids)}')


def get_list_len(x):
    """取 list / ndarray 的长度；标量和缺失值返回 NaN。"""
    if isinstance(x, np.ndarray):
        return len(x)
    if isinstance(x, (list, tuple)):
        return len(x)
    return np.nan


def get_seq_len_dist(df, categories):
    """计算每个序列 channel 的长度分布。

    每个 domain 下会有多个 channel，这里先逐 channel 看缺失率和长度分位数，
    后面的 get_domain_len_by_label 再把同一个 domain 聚合到样本维度比较。
    """
    seq_len_rows = []

    for domain, type_map in categories['domain_seq'].items():
        for dtype, ids in type_map.items():
            for i in ids:
                col = f'domain_{domain}_seq_{i}'

                non_na_series = df[col].dropna()
                lengths = non_na_series.apply(len)

                seq_len_rows.append({
                    'domain': domain,
                    'column': col,
                    'type': dtype,
                    # 有效数据数量：非 NA 的样本数。
                    'valid_count': non_na_series.shape[0],
                    # 总样本数。
                    'total_count': df.shape[0],
                    # 缺失数量与缺失率。
                    'missing_count': df[col].isna().sum(),
                    'missing_rate': df[col].isna().mean(),
                    # 空 list 比例。当前样例里主要是 NA，不是空 list。
                    'empty_list_rate': (df[col].apply(get_list_len) == 0).mean(),
                    # 序列长度统计。
                    'min_len': lengths.min(),
                    'p25_len': lengths.quantile(0.25),
                    'mean_len': lengths.mean(),
                    'median_len': lengths.median(),
                    'p75_len': lengths.quantile(0.75),
                    'max_len': lengths.max(),
                })

    seq_len_dist = pd.DataFrame(seq_len_rows)
    return seq_len_dist


def iter_feature_columns(categories):
    """按 categories 逐个吐出字段信息，给缺失统计和画图复用。

    返回值统一成 group / column / dtype / kind 四元组；
    kind 用来区分 scalar 和 list，避免每个统计函数重复判断字段名前缀。
    """
    for col, dtype in categories['id_label']:
        yield 'id_label', col, dtype, 'scalar'

    for group, prefix in {
        'user_int': 'user_int_feats',
        'user_dense': 'user_dense_feats',
        'item_int': 'item_int_feats',
        'item_dense': 'item_dense_feats',
    }.items():
        for dtype, ids in categories[group].items():
            for i in ids:
                kind = 'list' if dtype.startswith('list') else 'scalar'
                yield group, f'{prefix}_{i}', dtype, kind

    for domain, type_map in categories['domain_seq'].items():
        for dtype, ids in type_map.items():
            for i in ids:
                yield f'domain_{domain}', f'domain_{domain}_seq_{i}', dtype, 'list'


def get_missing_stats(df, categories):
    """缺失率 / null 率 / 空 list 比例。

    报告里关于缺失情况的数字都从这里出来，避免手工补算。
    在当前 parquet 读取结果里 missing_rate 和 null_rate 都来自 pandas isna()；
    empty_list_rate 单独统计，是为了区分“没有记录”和“有记录但长度为 0”。
    """
    rows = []

    for group, col, dtype, kind in iter_feature_columns(categories):
        lengths = df[col].apply(get_list_len) if kind == 'list' else pd.Series(np.nan, index=df.index)
        rows.append({
            'group': group,
            'column': col,
            'kind': kind,
            'type': dtype,
            'missing_rate': df[col].isna().mean(),
            'null_rate': df[col].isna().mean(),
            'empty_list_rate': (lengths == 0).mean() if kind == 'list' else np.nan,
        })

    missing_by_column = pd.DataFrame(rows).sort_values('missing_rate', ascending=False)
    missing_by_group = (
        missing_by_column
        .groupby('group')
        .agg(
            columns=('column', 'count'),
            mean_missing=('missing_rate', 'mean'),
            max_missing=('missing_rate', 'max'),
            mean_empty=('empty_list_rate', 'mean'),
            max_empty=('empty_list_rate', 'max'),
        )
        .reset_index()
    )
    return missing_by_column, missing_by_group


def get_domain_len_by_label(df, categories):
    """按 domain 汇总序列长度，并比较正负样本。

    同一个 domain 内多个 channel 是对齐的，所以用该 domain 第一个 channel
    代表这个 domain 的长度分布。
    long_q75_* 指标用于观察“序列较长的样本”是否有更高的正样本率。
    """
    rows = []
    global_pos_rate = (df['label_type'] == 2).mean()

    for domain, type_map in categories['domain_seq'].items():
        ids = []
        for feature_ids in type_map.values():
            ids.extend(feature_ids)

        col = f'domain_{domain}_seq_{sorted(ids)[0]}'
        lengths = df[col].apply(get_list_len)
        neg_lengths = lengths[df['label_type'] == 1]
        pos_lengths = lengths[df['label_type'] == 2]
        q75 = lengths.quantile(0.75)
        long_mask = lengths >= q75

        rows.append({
            'domain': f'domain_{domain}',
            'channel_count': len(ids),
            'column': col,
            'missing_rate': df[col].isna().mean(),
            'empty_list_rate': (lengths == 0).mean(),
            'min_len': lengths.min(),
            'p25_len': lengths.quantile(0.25),
            'mean_len': lengths.mean(),
            'median_len': lengths.median(),
            'p75_len': q75,
            'max_len': lengths.max(),
            'neg_mean_len': neg_lengths.mean(),
            'pos_mean_len': pos_lengths.mean(),
            'mean_len_diff': pos_lengths.mean() - neg_lengths.mean(),
            'neg_median_len': neg_lengths.median(),
            'pos_median_len': pos_lengths.median(),
            'median_len_diff': pos_lengths.median() - neg_lengths.median(),
            'long_q75_pos_rate': (df.loc[long_mask, 'label_type'] == 2).mean(),
            'long_q75_lift': (df.loc[long_mask, 'label_type'] == 2).mean() / global_pos_rate,
        })

    return pd.DataFrame(rows)


def get_domain_alignment(df, categories):
    """检查同一个 domain 下，不同 channel 的缺失和长度是否对齐。

    all_na_count：该 domain 的所有 channel 同时缺失的行数。
    any_na_count：至少一个 channel 缺失的行数，用来发现部分 channel 缺失。
    length_mismatch_count：同一行内 channel 长度不一致的行数。
    """
    rows = []

    for domain, type_map in categories['domain_seq'].items():
        ids = []
        for feature_ids in type_map.values():
            ids.extend(feature_ids)

        cols = [f'domain_{domain}_seq_{i}' for i in sorted(ids)]
        all_na = df[cols].isna().all(axis=1)
        any_na = df[cols].isna().any(axis=1)
        mismatch_rows = []

        # 只比较非缺失 channel 的长度；全缺失行由 all_na_count 单独统计。
        for row_i in range(df.shape[0]):
            len_list = []
            for col in cols:
                value = df.iloc[row_i][col]
                if isinstance(value, (np.ndarray, list, tuple)):
                    len_list.append(len(value))

            if len_list and len(Counter(len_list)) != 1:
                mismatch_rows.append(row_i)

        rows.append({
            'domain': f'domain_{domain}',
            'all_na_count': int(all_na.sum()),
            'any_na_count': int(any_na.sum()),
            'length_mismatch_count': len(mismatch_rows),
            'all_na_rows': list(np.where(all_na)[0]),
            'length_mismatch_rows': mismatch_rows,
        })

    return pd.DataFrame(rows)


def pooled_smd(pos, neg):
    """标准化均值差；只作为 EDA 排序用，不代表因果或最终模型重要性。

    SMD 把均值差除以两组 pooled std，便于把量纲不同的字段放在一起排序。
    """
    pos = pd.Series(pos).dropna().astype(float)
    neg = pd.Series(neg).dropna().astype(float)

    if len(pos) < 2 or len(neg) < 2:
        return np.nan

    pooled_std = np.sqrt((pos.var(ddof=1) + neg.var(ddof=1)) / 2)
    if pooled_std == 0:
        return np.nan
    return (pos.mean() - neg.mean()) / pooled_std


def get_scalar_diff_by_label(df, categories):
    """找正负样本差异较大的 scalar 字段。

    id/label/time 这类基础字段不参与比较；结果按 abs_smd 排序，
    优先暴露“均值差相对波动更明显”的数值特征。
    """
    rows = []
    pos_mask = df['label_type'] == 2

    for group, col, dtype, kind in iter_feature_columns(categories):
        if group == 'id_label' or kind != 'scalar':
            continue
        if not pd.api.types.is_numeric_dtype(df[col]):
            continue

        pos = df.loc[pos_mask, col]
        neg = df.loc[~pos_mask, col]
        rows.append({
            'group': group,
            'column': col,
            'type': dtype,
            'pos_mean': pos.mean(),
            'neg_mean': neg.mean(),
            'mean_diff': pos.mean() - neg.mean(),
            'abs_smd': abs(pooled_smd(pos, neg)),
            'pos_missing_rate': pos.isna().mean(),
            'neg_missing_rate': neg.isna().mean(),
            'missing_rate_diff': pos.isna().mean() - neg.isna().mean(),
            'cardinality': df[col].nunique(dropna=True),
        })

    return pd.DataFrame(rows).sort_values('abs_smd', ascending=False)


def get_list_len_diff_by_label(df, categories):
    """找正负样本 list 长度差异较大的字段。

    这里比较的是序列长度，不比较序列里的具体 ID 或 dense 数值，
    适合先判断“行为多少”本身是否和 label 有关系。
    """
    rows = []
    pos_mask = df['label_type'] == 2

    for group, col, dtype, kind in iter_feature_columns(categories):
        if kind != 'list':
            continue

        lengths = df[col].apply(get_list_len)
        pos = lengths[pos_mask]
        neg = lengths[~pos_mask]
        rows.append({
            'group': group,
            'column': col,
            'type': dtype,
            'pos_mean_len': pos.mean(),
            'neg_mean_len': neg.mean(),
            'mean_len_diff': pos.mean() - neg.mean(),
            'abs_smd_len': abs(pooled_smd(pos, neg)),
            'pos_missing_rate': df.loc[pos_mask, col].isna().mean(),
            'neg_missing_rate': df.loc[~pos_mask, col].isna().mean(),
        })

    return pd.DataFrame(rows).sort_values('abs_smd_len', ascending=False)


def get_scalar_value_lift(df, scalar_diff, min_count=10):
    """找正样本更集中的 scalar 取值。

    lift = 该取值下正样本率 / 全局正样本率。
    由于 demo 只有 69 个正样本，所以这里设置最小出现次数，避免太小样本乱跳。
    """
    rows = []
    pos_mask = df['label_type'] == 2
    base_rate = pos_mask.mean()

    for _, r in scalar_diff.iterrows():
        col = r['column']
        if r['cardinality'] > 1000:
            continue

        tab = pd.crosstab(df[col], pos_mask, dropna=True)
        # 某些字段可能只出现在正样本或负样本里，补齐列后才能统一计算 lift。
        for need_col in [False, True]:
            if need_col not in tab.columns:
                tab[need_col] = 0
        tab = tab.rename(columns={False: 'neg_count', True: 'pos_count'})
        tab['count'] = tab['neg_count'] + tab['pos_count']
        tab = tab[tab['count'] >= min_count]
        if tab.empty:
            continue

        tab['pos_rate'] = tab['pos_count'] / tab['count']
        tab['lift'] = tab['pos_rate'] / base_rate
        best = tab.sort_values(['lift', 'count'], ascending=[False, False]).head(1)

        rows.append({
            'column': col,
            'value': best.index[0],
            'count': int(best['count'].iloc[0]),
            'pos_count': int(best['pos_count'].iloc[0]),
            'pos_rate': best['pos_rate'].iloc[0],
            'lift': best['lift'].iloc[0],
        })

    return pd.DataFrame(rows).sort_values(['lift', 'count'], ascending=[False, False])


def plot_figures(df, sparse_cardinality, missing_by_column, domain_len_by_label):
    """画报告里用到的 5 张图。

    这部分只是可视化，不改变前面统计逻辑；图片会保存到 eda_outputs/figures。
    """
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style='whitegrid')

    label_counts = df['label_type'].value_counts().sort_index().reset_index()
    label_counts.columns = ['label_type', 'count']
    label_counts['rate'] = label_counts['count'] / len(df)

    plt.figure(figsize=(6, 4))
    ax = sns.barplot(data=label_counts, x='label_type', y='count', color='#4C78A8')
    ax.set_title('Label Distribution')
    ax.set_xlabel('label_type')
    ax.set_ylabel('count')
    for idx, row in label_counts.iterrows():
        ax.text(idx, row['count'], f"{row['count']} ({row['rate']:.1%})", ha='center', va='bottom')
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / 'label_distribution.png', dpi=160)
    plt.close()

    timestamp = pd.to_datetime(df['timestamp'], unit='s')
    label_time = pd.to_datetime(df['label_time'], unit='s')
    delay_seconds = (label_time - timestamp).dt.total_seconds()
    delay_minutes = delay_seconds / 60
    delay_bins = [0, 1, 5, 10, 30, 60, 240, 1440, np.inf]
    delay_labels = ['0-1m', '1-5m', '5-10m', '10-30m', '30-60m', '1-4h', '4-24h', '>24h']
    delay_plot = pd.DataFrame({
        'label_type': df['label_type'].astype(str),
        'delay_bucket': pd.cut(delay_minutes, bins=delay_bins, labels=delay_labels, include_lowest=True),
    })
    delay_bucket_count = (
        delay_plot
        .groupby(['delay_bucket', 'label_type'], observed=False)
        .size()
        .reset_index(name='count')
    )
    delay_bucket_count['rate'] = (
        delay_bucket_count['count']
        / delay_bucket_count.groupby('label_type')['count'].transform('sum')
    )

    plt.figure(figsize=(9, 4))
    ax = sns.barplot(data=delay_bucket_count, x='delay_bucket', y='rate', hue='label_type')
    ax.set_title('Label Delay Bucket Distribution (Normalized by Label)')
    ax.set_xlabel('label_time - timestamp')
    ax.set_ylabel('proportion within label_type')
    ax.yaxis.set_major_formatter(lambda y, _: f'{y:.0%}')
    ax.tick_params(axis='x', rotation=30)
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / 'delay_by_label.png', dpi=160)
    plt.close()

    domain_plot = domain_len_by_label.melt(
        id_vars='domain',
        value_vars=['neg_mean_len', 'pos_mean_len'],
        var_name='sample',
        value_name='label_mean_len',
    )
    domain_plot['sample'] = domain_plot['sample'].map({
        'neg_mean_len': 'label_type=1',
        'pos_mean_len': 'label_type=2',
    })

    plt.figure(figsize=(7, 4))
    ax = sns.barplot(data=domain_plot, x='domain', y='label_mean_len', hue='sample')
    ax.set_title('Mean Sequence Length by Domain and Label')
    ax.set_xlabel('domain')
    ax.set_ylabel('mean length')
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / 'domain_length_by_label.png', dpi=160)
    plt.close()

    top_missing = missing_by_column.head(20).sort_values('missing_rate')
    plt.figure(figsize=(8, 6))
    ax = sns.barplot(data=top_missing, x='missing_rate', y='column', color='#F58518')
    ax.set_title('Top 20 Missing Rate Features')
    ax.set_xlabel('missing rate')
    ax.set_ylabel('')
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / 'top_missing_features.png', dpi=160)
    plt.close()

    top_card = sparse_cardinality.head(15).sort_values('cardinality')
    plt.figure(figsize=(8, 5))
    ax = sns.barplot(data=top_card, x='cardinality', y='column', color='#54A24B')
    ax.set_title('Top Sparse Feature Cardinality')
    ax.set_xlabel('cardinality')
    ax.set_ylabel('')
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / 'top_sparse_cardinality.png', dpi=160)
    plt.close()


def main():
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    pd.set_option('display.max_columns', 30)
    pd.set_option('display.width', 180)

    df = load_data()

    print('========== 1. 数据概览 ==========')
    print_data_overview(df)

    print('========== 2. 样本维度分析 ==========')
    print_label_time_summary(df)

    # categories 是整份 EDA 的核心索引，后面所有统计都尽量从它出发。
    categories = generate_data_dictionary(df)
    print(categories)
    print(get_field_category_counts(categories))
    print(get_logical_type_counts(categories))

    print_feature_id_summary(categories)

    print('========== 3. 非序列特征分析 ==========')
    print_non_seq_group_summary(categories)

    sparse_cardinality = get_sparse_cardinality(df, categories)
    print(sparse_cardinality)

    missing_by_column, missing_by_group = get_missing_stats(df, categories)
    print(missing_by_group)
    print(missing_by_column.head(20))

    print('========== 4. 序列特征分析 ==========')
    print_domain_channels(categories)

    seq_len_dist = get_seq_len_dist(df, categories)
    print(seq_len_dist)

    domain_len_by_label = get_domain_len_by_label(df, categories)
    print(domain_len_by_label)

    domain_alignment = get_domain_alignment(df, categories)
    print(domain_alignment)

    print('========== 5. 转化相关观察 ==========')
    scalar_diff = get_scalar_diff_by_label(df, categories)
    print(scalar_diff.head(15))

    scalar_missing_diff = scalar_diff.assign(
        abs_missing_rate_diff=scalar_diff['missing_rate_diff'].abs()
    ).sort_values('abs_missing_rate_diff', ascending=False)
    print(scalar_missing_diff.head(15))

    list_len_diff = get_list_len_diff_by_label(df, categories)
    print(list_len_diff.head(20))

    scalar_value_lift = get_scalar_value_lift(df, scalar_diff)
    print(scalar_value_lift.head(15))

    print('========== 6. 画图 ==========')
    plot_figures(df, sparse_cardinality, missing_by_column, domain_len_by_label)
    print(f'图表已保存到: {FIGURE_DIR}')

    return {
        'df': df,
        'categories': categories,
        'sparse_cardinality': sparse_cardinality,
        'missing_by_column': missing_by_column,
        'missing_by_group': missing_by_group,
        'seq_len_dist': seq_len_dist,
        'domain_len_by_label': domain_len_by_label,
        'domain_alignment': domain_alignment,
        'scalar_diff': scalar_diff,
        'list_len_diff': list_len_diff,
        'scalar_value_lift': scalar_value_lift,
    }


if __name__ == '__main__':
    main()
