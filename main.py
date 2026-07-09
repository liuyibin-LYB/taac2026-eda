import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib_venn import venn3

plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
fig, axes = plt.subplots(2, 3, figsize=(30,20))
df=pd.read_parquet('demo_1000.parquet')#读取文件
time_cols = ['label_time', 'timestamp']
for col in time_cols:
    df[col] = pd.to_datetime(df[col], unit='s', errors='coerce')

label_counts = df['label_type'].value_counts()
pos_count = label_counts.get(2, 0)
neg_count = label_counts.get(1, 0)    
ax1 = axes[0, 0]
ax1.pie([pos_count,neg_count], labels=[f"正样本({pos_count})",f"负样本({neg_count})"], autopct="%0.2f%%")
ax1.set_title(f"  正负样本比例: 1:{neg_count/pos_count:.2f}", fontsize=20)

#时间戳分析
time_cols = ['label_time', 'timestamp']
ax=axes[0,1]
for col in time_cols:
    valid_dates = df[col].dropna()
    min_date = valid_dates.min()
    max_date = valid_dates.max()
    span_days = (max_date - min_date).days
    daily_counts = df[col].dt.date.value_counts().sort_index()
    ax.plot(daily_counts.index, daily_counts.values)
    ax.set_title(f"  {col}:范围: {min_date} 至 {max_date},跨度: {span_days} 天",fontsize=20)
    ax.set_xlabel('日期')
    ax.set_ylabel('样本数')
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
    ax=axes[0,2]

#特征数量与类型分布
int_cols = [c for c in df.columns if c.endswith('_feats_') or '_feats_' in c]
dense_cols = [c for c in df.columns if 'dense' in c.lower()]
sequence_cols = []
for col in df.columns:
    if df[col].dtype == 'object':
        sample = df[col].dropna()
        if len(sample) > 0 and isinstance(sample.iloc[0], np.ndarray):
            sequence_cols.append(col)
other_cols = [c for c in df.columns if c not in int_cols + dense_cols + sequence_cols]
venn3(subsets=(set(int_cols), set(dense_cols), set(sequence_cols)), set_labels=(
    f'整型特征,{len(int_cols)}({len(int_cols)/len(df.columns)*100:.2f}%)',
    f'稠密特征,{len(dense_cols)}({len(dense_cols)/len(df.columns)*100:.2f}%)',
    f'序列特征,{len(sequence_cols)}({len(sequence_cols)/len(df.columns)*100:.2f}%)'),ax=axes[1,0])
axes[1,0].set_title(f'特征数量与类型分布:其他基础列,{len(other_cols)}({len(other_cols)/len(df.columns)*100:.2f}%),总列数: {len(df.columns)}', fontsize=24)

#特征基数分析
sparse_cols = [c for c in int_cols if c not in dense_cols]
cardinalities = {}
for col in df.columns:
    cardinalities[col]= df[col].dropna().apply(lambda x: tuple(x)).nunique() if col in sequence_cols else df[col].nunique()
card=pd.Series(cardinalities)
card.to_csv('cardinalities.csv')
card=card.sort_values(ascending=True)
ax5=axes[1,1]
ax5.barh(card.index, card.values)
ax5.set_title('特征基数分析', fontsize=24)
ax5.set_xlabel('特征基数')
ax5.tick_params(axis='y', labelsize=8)


#序列特征通道构成与长度分布
seq_stats = []
for col in sequence_cols:
    lengths = df[col].dropna().apply(lambda x: len(x))
    seq_stats.append({'channel': col,'non_empty': len(lengths),'avg_len': lengths.mean(),'max_len': lengths.max(),'min_len': lengths.min()})
pd.DataFrame(seq_stats).to_csv('sequence_features_stats.csv', index=False)


#缺失/空值情况
missing_stats = []
for col in df.columns:
    missing = df[col].isna().sum()
    if missing > 0:
        missing_stats.append({
            'column': col,
            'missing': missing,
            'ratio': missing / len(df) * 100
        })
pd.DataFrame(missing_stats).to_csv('missing_stats.csv', index=False)

ax6 = axes[1, 2]
missing_ratio = df.isna().mean() * 100
missing_ratio = missing_ratio[missing_ratio > 0].sort_values(ascending=False)
ax6.barh(missing_ratio.index, missing_ratio.values)
ax6.set_title('特征缺失率', fontsize=24)
ax6.set_xlabel('缺失率 (%)')
ax6.tick_params(axis='y', labelsize=8)
plt.tight_layout()
plt.savefig('eda_analysis_results.png', dpi=300, bbox_inches='tight')


seq_lengths = []
seq_names = []
for col in sequence_cols:
    lengths = df[col].dropna().apply(
        lambda x: len(x)
    )
    seq_lengths.append(lengths[lengths > 0])
    seq_names.append(col)
fig, ax = plt.subplots(figsize=(40, 40) )#layout='constrained')
ax.boxplot(seq_lengths, label=seq_names)
ax.set_title('序列特征长度分布', fontsize=24)
ax.set_ylabel('序列长度')
ax.tick_params(axis='x', labelsize=8)
plt.savefig('seq_lengths.png', dpi=300, bbox_inches='tight')

