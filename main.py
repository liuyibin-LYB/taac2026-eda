import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import scipy
from pathlib import Path
import sys

df = pd.read_parquet('')#还没填
scalar_cols, array_cols = [], []
for c in df.columns:
    s = df[c].dropna()
    if len(s) == 0:
        scalar_cols.append(c)
        continue
    if isinstance(s.iloc[0], (list, np.ndarray)):
        array_cols.append(c)
    else:
        scalar_cols.append(c)

# scalar: nunique + dtype
scalar_info = {}
for c in scalar_cols:
    miss = int(df[c].isna().sum())
    s = df[c].dropna()
    uniq = s.nunique()
    scalar_info[c] = {'nunique': uniq, 'dtype': str(df[c].dtype), 'missing': miss}

# array: fixed vs variable + element type
def arr_len(x):
    try: return len(x)
    except: return 0

array_info = {}
for c in array_cols:
    miss = int(df[c].isna().sum())
    s = df[c].dropna()
    lengths = s.map(arr_len)
    uniq_lens = sorted(set(int(x) for x in lengths))
    tag = 'FIXED' if len(uniq_lens) == 1 else 'VARIABLE'
    el0 = np.asarray(s.iloc[0])
    el_type = 'float' if el0.dtype.kind == 'f' else 'int'
    array_info[c] = {
        'tag': tag, 'len_min': int(lengths.min()), 'len_max': int(lengths.max()),
        'fixed_dim': uniq_lens[0] if len(uniq_lens) == 1 else None,
        'el_type': el_type, 'missing': miss
    }

# ============================================================
# Exclude keys + labels + time
# ============================================================
EXCLUDE = {'user_id', 'item_id', 'label_type', 'label_time', 'timestamp'}

# ============================================================
# Exclude known placeholders (FINDINGS §9)
# ============================================================
PLACEHOLDER = {
    # §9.1 nunique=1, value=(0..9) — placeholder fill
    'user_int_feats_89', 'user_int_feats_90', 'user_int_feats_91',
    # §9.2 nunique≤3, dominant >80%, extreme missing — placeholder scalar
    'user_int_feats_99', 'user_int_feats_100', 'user_int_feats_101',
    'user_int_feats_102', 'user_int_feats_96', 'user_int_feats_98',
}

ALL_EXCLUDE = EXCLUDE | PLACEHOLDER

# also exclude the corresponding dense variants of placeholders
# user_dense_feats_89/90/91 are the dense analogs of user_int_feats_89/90/91
DENSE_PLACEHOLDER = {'user_dense_feats_89', 'user_dense_feats_90', 'user_dense_feats_91'}
ALL_EXCLUDE |= DENSE_PLACEHOLDER

# ============================================================
# BUILD LISTS
# ============================================================

# Naming convention (from data provider):
#   *_int_feats_*   → discrete (categorical IDs, hashed IDs, counts)
#   *_dense_feats_* → continuous dense arrays (embeddings)
#   *_seq_*         → variable-length sequences
#
# Classification:
#   Ch1  (MWU continuous scalar)     → EMPTY — no continuous scalars exist
#   Ch2.1 (Fisher exact)             → *_int_feats_* scalars, nunique ≤ 10, miss_rate < 30%
#   Ch2.2 (Chi² + merge rare cats)   → *_int_feats_* scalars, nunique > 10, miss_rate < 30%
#   Ch3  (missing as signal)         → any column with missing > 0
#   Ch4  (fixed dense arrays)        → fixed-length *_dense_feats_*
#   Ch5a (int sets)                  → variable-length int arrays (embed + pooling)
#   Ch5b (float heavy-tail)          → variable-length float arrays (log + pooling)
#   Ch5c (ordered seqs)              → *_seq_* ordered sequences (padding + attention)

ch1_scalar_continuous = []
ch2_1_low_cardinality = []
ch2_2_high_cardinality = []
ch3_missing = []
ch4_fixed_dense = []
ch5_int_sets = []
ch5_float_heavy = []
ch5_ordered_seqs = []

N = len(df)

for c in df.columns:
    if c in ALL_EXCLUDE:
        continue

    miss = int(df[c].isna().sum())
    miss_rate = miss / N

    # Ch3: missing as signal — any column with missing > 0
    if miss > 0:
        ch3_missing.append(c)

    if c in array_info:
        info = array_info[c]
        if info['tag'] == 'FIXED':
            ch4_fixed_dense.append(c)
        elif 'seq' in c:
            ch5_ordered_seqs.append(c)
        elif info['el_type'] == 'int':
            ch5_int_sets.append(c)
        else:
            ch5_float_heavy.append(c)
    else:
        # All scalar features are *_int_feats_* (integer-encoded discrete).
        # *_dense_feats_* are all arrays → handled by Ch4/Ch5 above.
        # There are no continuous scalar features in this dataset → Ch1 empty.
        #
        # Naming convention (from data provider):
        #   int_feats   → discrete (categorical IDs, hashed values, counts)
        #   dense_feats → continuous (embeddings, always arrays)

        info = scalar_info[c]
        uniq = info['nunique']

        if uniq <= 10:
            ch2_1_low_cardinality.append(c)
        else:
            ch2_2_high_cardinality.append(c)

# ============================================================
# PRINT RESULTS
# ============================================================
def print_list(name, lst):
    print(f'\n# --- {name} ({len(lst)} columns) ---')
    print(f'{name} = [')
    for col in lst:
        # annotate with dtype/nunique or array info
        if col in scalar_info:
            si = scalar_info[col]
            annot = f'nunique={si["nunique"]}, miss={si["missing"]}'
        elif col in array_info:
            ai = array_info[col]
            if ai['tag'] == 'FIXED':
                annot = f'fixed dim={ai["fixed_dim"]}, miss={ai["missing"]}'
            else:
                annot = f'len {ai["len_min"]}-{ai["len_max"]}, el={ai["el_type"]}, miss={ai["missing"]}'
        else:
            annot = ''
        print(f'    "{col}",  # {annot}')
    print(']')

print_list('ch1_scalar_continuous', ch1_scalar_continuous)
print_list('ch2_1_low_cardinality', ch2_1_low_cardinality)
print_list('ch2_2_high_cardinality', ch2_2_high_cardinality)
print_list('ch3_missing', ch3_missing)
print_list('ch4_fixed_dense', ch4_fixed_dense)
print_list('ch5_int_sets', ch5_int_sets)
print_list('ch5_float_heavy', ch5_float_heavy)
print_list('ch5_ordered_seqs', ch5_ordered_seqs)

# ============================================================
# Cross-tab: which columns appear in 2+ lists
# ============================================================
all_lists = {
    'ch1': ch1_scalar_continuous,
    'ch2_1': ch2_1_low_cardinality,
    'ch2_2': ch2_2_high_cardinality,
    'ch3': ch3_missing,
    'ch4': ch4_fixed_dense,
    'ch5_int_sets': ch5_int_sets,
    'ch5_float_heavy': ch5_float_heavy,
    'ch5_ordered_seqs': ch5_ordered_seqs,
}
col_to_lists = {}
for name, lst in all_lists.items():
    for c in lst:
        col_to_lists.setdefault(c, []).append(name)

multi = {c: ls for c, ls in col_to_lists.items() if len(ls) >= 2}
print(f'\n# --- multi-path columns ({len(multi)} columns) ---')
for c, ls in sorted(multi.items(), key=lambda x: x[0]):
    print(f'# {c}: {ls}')

# ============================================================
# Save as Python module
# ============================================================
out_path = './column_lists.py'
with open(out_path, 'w', encoding='utf-8') as f:
    f.write('"""Column classification for label correlation analysis.\n')
    f.write('Each list contains column name strings applicable to that methodology chapter.\n')
    f.write('Generated by _classify_cols.py — rerun to update after data changes.\n')
    f.write('"""\n\n')
    for name in ['ch1_scalar_continuous', 'ch2_1_low_cardinality', 'ch2_2_high_cardinality',
                 'ch3_missing', 'ch4_fixed_dense',
                 'ch5_int_sets', 'ch5_float_heavy', 'ch5_ordered_seqs']:
        lst = locals()[name]
        f.write(f'# {len(lst)} columns\n')
        f.write(f'{name} = [\n')
        for col in lst:
            f.write(f'    "{col}",\n')
        f.write(']\n\n')

print(f'\nSaved to {out_path}')

# %%
here = Path(__file__).resolve().parent
if str(here) not in sys.path:
    sys.path.insert(0, str(here))
from column_lists import ch1_scalar_continuous,ch2_1_low_cardinality,ch2_2_high_cardinality,ch3_missing,ch4_fixed_dense,ch5_int_sets,ch5_float_heavy,ch5_ordered_seqs
df = pd.read_parquet(
    r"D:\cloud_code\tcamp_course\eda_demo\data\demo_1000.parquet"
)
pd.set_option('display.max_rows', None)
print("loaded:", df.shape)   # 期望 (1000, 142)
df.head()

# %%
def show_label_dist(c,bins1=10,bins2=10):
    t1 = df[df['label_type'] == 1][c].dropna()
    t2 = df[df['label_type'] == 2][c].dropna()
    fig, (ax1, ax2) = plt.subplots(1, 2)
    ax1.hist(t1,bins=bins1, alpha=0.5, label='label=1')
    ax1.hist(t2,bins=bins1, alpha=0.5, label='label=2')
    ax1.legend()
    ax1.set_title(c)
    n1,bins=np.histogram(t1,bins=bins2)
    n2,_=np.histogram(t2,bins=bins)
    rat=n2/(n1+n2)
    ax2.bar((bins[:-1] + bins[1:]) / 2,rat,width=(bins[1]-bins[0])*0.8)
    ax2.axhline(t2.count()/(t1.count()+t2.count()))
    plt.tight_layout()
    plt.show()

def correlation1(c, df=df):
    t1 = df[df['label_type'] == 1][c].dropna()
    t2 = df[df['label_type'] == 2][c].dropna()
    c1 = len(t1)
    c2 = len(t2)
    u,p =scipy.stats.mannwhitneyu(t2, t1, alternative='two-sided')
    r = 1-2*u/(c1*c2)
    return p,r

def _perm_fisher_p(table, n_perm=10000, rng=None):
    """置换检验：打乱标签 B 次，χ² 置换分布中原始 χ² 的分位数 = p 值。

    用于 K > 2 时 Fisher-Freeman-Halton 的实用替代（scipy 无原生 FFH）。
    预计算期望频数（置换中不变），手算 χ² 替代逐轮调 chi2_contingency。
    """
    if rng is None:
        rng = np.random.default_rng(42)

    n1 = int(table[0].sum())
    n2 = int(table[1].sum())
    N = n1 + n2
    K = table.shape[1]
    col_totals = table.sum(axis=0).astype(np.float64)

    exp0 = n1 * col_totals / N
    exp1 = n2 * col_totals / N
    valid0 = exp0 > 0
    valid1 = exp1 > 0

    labels = np.concatenate([np.zeros(n1, dtype=np.int8),
                             np.ones(n2, dtype=np.int8)])
    feats = np.concatenate([
        np.repeat(np.arange(K), table[0].astype(int)),
        np.repeat(np.arange(K), table[1].astype(int)),
    ])

    # 观测 χ²
    t0 = np.bincount(feats[labels == 0], minlength=K).astype(np.float64)
    t1 = np.bincount(feats[labels == 1], minlength=K).astype(np.float64)
    chi2_obs = (np.sum((t0[valid0] - exp0[valid0]) ** 2 / exp0[valid0]) +
                np.sum((t1[valid1] - exp1[valid1]) ** 2 / exp1[valid1]))

    count = 0
    for _ in range(n_perm):
        rng.shuffle(labels)
        t0 = np.bincount(feats[labels == 0], minlength=K).astype(np.float64)
        t1 = np.bincount(feats[labels == 1], minlength=K).astype(np.float64)
        chi2 = (np.sum((t0[valid0] - exp0[valid0]) ** 2 / exp0[valid0]) +
                np.sum((t1[valid1] - exp1[valid1]) ** 2 / exp1[valid1]))
        if chi2 >= chi2_obs:
            count += 1

    return (count + 1) / (n_perm + 1)

def correlation2_1(c):
    sub = df[['label_type', c]].dropna()
    table = pd.crosstab(sub['label_type'], sub[c]).values
    n1= int(table[0].sum())
    n2= int(table[1].sum())
    n= n1+n2
    k= table.shape[1] 
    if k == 2:
        _,p= scipy.stats.fisher_exact(table)
    else:
        p = _perm_fisher_p(table)
    chi2 = scipy.stats.chi2_contingency(table, correction=False)[0]
    # 直接取行数为2
    v = np.sqrt(max(0,chi2*(n-1)/n-(k-1))/(n-2))
    return p,v

def correlation2_2(c):
    sub = df[['label_type', c]].dropna()
    table = pd.crosstab(sub['label_type'], sub[c])
    zero_mask = table.loc[2] == 0
    if zero_mask.any():
        merged = table.loc[:, ~zero_mask].copy()
        merged['bin0'] = [table.loc[1, zero_mask].sum(), 0]
        table = merged
    table = table.values
    n1= int(table[0].sum())
    n2= int(table[1].sum())
    n= n1+n2
    k= table.shape[1] 
    if k == 2:
        _,p= scipy.stats.fisher_exact(table)
    else:
        p = _perm_fisher_p(table,n_perm = 100000)
    chi2 = scipy.stats.chi2_contingency(table, correction=False)[0]
    # 直接取行数为2
    v = np.sqrt(max(0,chi2*(n-1)/n-(k-1))/(n-2))
    return p,v

def correlation3(c):
    table= pd.crosstab(df['label_type'],df[c].isna()).values
    n1= int(table[0].sum())
    n2= int(table[1].sum())
    n= n1+n2 
    _,p= scipy.stats.fisher_exact(table)
    chi2 = scipy.stats.chi2_contingency(table, correction=False)[0]
    # 直接取行数为2
    v = np.sqrt(max(0,chi2*(n-1)/n-1)/(n-2))
    return p,v

def correlation4(c):
    sub = df[['label_type', c]].dropna().copy().reset_index(drop=True)
    arr = np.array(sub[c].tolist())
    del sub[c]
    arr_std = (arr - arr.mean(axis=0)) / np.where(arr.std(axis=0) == 0, 1, arr.std(axis=0))
    sub['L2'] = np.sqrt((arr_std ** 2).sum(axis=1))
    sub['mean'] =  arr_std.sum(axis=1)
    sub['L1'] = np.abs(arr_std).sum(axis=1)
    q,w = correlation1('L2',sub)
    e,r = correlation1('L1',sub)
    t,y = correlation1('mean',sub)
    return {
        'L2_p':q,
        'L2_r':w,
        'L1_p':e,
        'L1_r':r,
        'mean_p':t,
        'mean_r':y
    }

def correlation4(c):
    sub = df[['label_type', c]].dropna().copy().reset_index(drop=True)
    arr = np.array(sub[c].tolist())
    del sub[c]
    const_col = (arr.std(axis=0) == 0).sum()
    if const_col:
        q = const_col
        w = e = r = t = y = 0
    else:
        arr_std = (arr - arr.mean(axis=0)) / arr.std(axis=0)
        sub['L2'] = np.sqrt((arr_std ** 2).sum(axis=1))
        sub['mean'] =  arr_std.sum(axis=1)
        sub['L1'] = np.abs(arr_std).sum(axis=1)
        q,w = correlation1('L2',sub)
        e,r = correlation1('L1',sub)
        t,y = correlation1('mean',sub)
    return {
        'L2_p':q,
        'L2_r':w,
        'L1_p':e,
        'L1_r':r,
        'mean_p':t,
        'mean_r':y
    }

def correlation5_1_val(c):
    sub = df[[c, 'label_type']].dropna().explode(c)
    sub[c] = pd.to_numeric(sub[c])
    n1= (df['label_type'] == 1).sum()
    n2= (df['label_type'] == 2).sum()
    rows = []
    for v, grp in sub.groupby(c):
        nv= df.loc[grp.index.unique(),'label_type'].value_counts()
        nv1= nv.get(1,0)
        nv2= nv.get(2,0)
        non_nv1= n1-nv1
        non_nv2= n2-nv2
        _, p = scipy.stats.fisher_exact([[nv1,non_nv1],[nv2,non_nv2]])
        rows.append({'value': v, 'label1_num': nv1,'label2_num': nv2, 'ratio_2': nv2/(nv1+nv2), 'p': p})
    return pd.DataFrame(rows).sort_values('p')

def correlation5_1_len(c):
    sub = df[[c,'label_type']].copy()
    sub['len'] = sub[c].map(lambda x: len(x) if isinstance(x, np.ndarray) else 0)
    n1= (df['label_type'] == 1).sum()
    n2= (df['label_type'] == 2).sum()
    rows = []
    for v, grp in sub.groupby('len'):
        nv= df.loc[grp.index.unique(),'label_type'].value_counts()
        nv1= nv.get(1,0)
        nv2= nv.get(2,0)
        non_nv1= n1-nv1
        non_nv2= n2-nv2
        _, p = scipy.stats.fisher_exact([[nv1,non_nv1],[nv2,non_nv2]])
        rows.append({'value': v, 'label1_num': nv1,'label2_num': nv2, 'ratio_2': nv2/(nv1+nv2), 'p': p})
    return pd.DataFrame(rows).sort_values('p')

def correlation5_2(c,df=df):
    subl = df[[c,'label_type']]
    sub = subl.dropna()
    sub[c] = sub[c].map(np.log)
    subl['len'] = subl[c].map(lambda x: len(x) if isinstance(x, np.ndarray) else 0)
    sub['mean'] = sub[c].map(lambda x: x.mean())
    sub['std'] = sub[c].map(lambda x: x.std())
    sub['max'] = sub[c].map(lambda x: x.max())
    sub['skew'] = sub[c].map(scipy.stats.skew)
    sub['kurt'] = sub[c].map(scipy.stats.kurtosis)
    p_len,r_len = correlation1('len',df= subl)
    p_mean,r_mean = correlation1('mean',df= sub)
    p_std,r_std = correlation1('std',df= sub)
    p_max,r_max = correlation1('max',df= sub)
    p_skew,r_skew = correlation1('skew',df= sub)
    p_kurt,r_kurt = correlation1('kurt',df= sub)
    return {'p_len':p_len,'r_len':r_len,
    'p_mean':p_mean,'r_mean':r_mean,
    'p_std':p_std,'r_std':r_std,
    'p_max':p_max,'r_max':r_max,
    'p_skew':p_skew,'r_skew':r_skew,
    'p_kurt':p_kurt,'r_kurt':r_kurt}

def k_set(x,y,sigma=1):
    dist2 = scipy.spatial.distance.cdist(x,y,metric='sqeuclidean')
    K_elem = np.exp(-dist2 / (2 * sigma ** 2))
    return K_elem.mean()
def compute_kernel_matrix_rff(seqs, sigma=1.0, D=1024, seed=42):
    """RFF 近似核矩阵——O(N·total_L·D + N²·D)。

    替代关系：
        k_set(A,B) = mean_{a,b} exp(-||a-b||²/(2σ²))     ← 精确
                   ≈ μ_A^T μ_B                             ← RFF
        μ_A = mean(φ(A)), φ(x)=√(2/D)·cos(Wx+b), W~N(0,1/σ²)

    复杂度从 O(N²·avg_L²·d) 降为 O(N·total_L·D + N²·D)。
    """
    rng = np.random.RandomState(seed)
    d = seqs[0].shape[1]
    W = rng.randn(D, d) / sigma
    b = rng.uniform(0, 2 * np.pi, D)

    E = np.zeros((len(seqs), D))
    for i, seq in enumerate(seqs):
        if len(seq) == 0:
            continue
        A = seq.astype(np.float64)
        proj = np.einsum('ld,Dd->lD', A, W)          # (L, D)
        phi = np.sqrt(2.0 / D) * np.cos(proj + b)     # (L, D)
        E[i] = phi.mean(axis=0)                        # (D,)

    return np.einsum('id,jd->ij', E, E)
def mmd2_from_K(K, labels, idx_shuffle=None):
    labels = np.asarray(labels)
    if idx_shuffle is not None:
        labels = labels[idx_shuffle]

    pos = np.where(labels == 1)[0]
    neg = np.where(labels == 2)[0]

    aa = K[np.ix_(pos, pos)].mean()
    bb = K[np.ix_(neg, neg)].mean()
    ab = K[np.ix_(pos, neg)].mean()

    return aa + bb - 2 * ab
def mmd2_test_from_K(K, labels, n_perm=5000):
    mmd_true = mmd2_from_K(K, labels)
    count = 0
    N = len(labels)
    for _ in range(n_perm):
        idx = np.random.permutation(N)
        mmd_perm = mmd2_from_K(K, labels, idx_shuffle=idx)
        if mmd_perm >= mmd_true:
            count += 1
    p = (count + 1) / (n_perm + 1)  # +1 防 p=0
    return p,mmd_true
def correlation5_3_rff(domain_letter, df=df, sigma=1, n_perm=10000,rff_D=1024):
    prefix = f'domain_{domain_letter}_seq_'
    cols = [c for c in df.columns if c.startswith(prefix)]
    sub = df[cols + ['label_type']].dropna()
    seqs = [np.column_stack([row[c] for c in cols]) for _, row in sub.iterrows()]
    K = compute_kernel_matrix_rff(seqs, sigma=sigma, D=rff_D)
    return mmd2_test_from_K(K, sub['label_type'].values, n_perm=n_perm)

def bh_sig(p_vals, alpha=0.05):
    """BH-FDR: 返回显著性标记数组。"""
    m = len(p_vals)
    k = np.argsort(np.argsort(p_vals))          # 0-indexed rank per position
    cond = m * p_vals <= alpha * (k + 1)
    if not cond.any():
        return np.full(m, False)
    k_max = k[cond].max()
    return k <= k_max

def bh_adjusted(p_vals):
    """BH 校正后 p 值。"""
    m = len(p_vals)
    order = np.argsort(p_vals)
    adj = np.minimum(p_vals[order] * m / np.arange(1, m + 1), 1.0)
    for i in range(m - 2, -1, -1):
        adj[i] = min(adj[i], adj[i + 1])
    result = np.zeros(m)
    for i, idx in enumerate(order):
        result[idx] = adj[i]
    return result

# ── 汇总各章 p 值 ──
rows = []

# Ch1
for c in ch1_scalar_continuous:
    p, r = correlation1(c)
    rows.append(('Ch1', c, 'MWU', p, r))

# Ch2.1
for c in ch2_1_low_cardinality:
    p, v = correlation2_1(c)
    rows.append(('Ch2.1', c, 'Fisher', p, v))

# Ch2.2
for c in ch2_2_high_cardinality:
    p, r = correlation2_2(c)
    rows.append(('Ch2.2', c, 'Fisher', p, r))

# Ch3
for c in ch3_missing:
    p, v = correlation3(c)
    rows.append(('Ch3', c, 'missing_Fisher', p, v))

# Ch4 — 每列 3 个聚合器各算一次检验
for c in ch4_fixed_dense:
    d = correlation4(c)
    rows.append(('Ch4', c, 'L2',   d['L2_p'],   d['L2_r']))
    rows.append(('Ch4', c, 'L1',   d['L1_p'],   d['L1_r']))
    rows.append(('Ch4', c, 'mean', d['mean_p'], d['mean_r']))

# Ch5.1 — 长度 MWU + 逐值 Fisher + 逐长度 Fisher
for c in ch5_int_sets:
    sub = df[[c, 'label_type']].copy()
    sub['len'] = sub[c].map(lambda x: len(x) if isinstance(x, np.ndarray) else 0)
    p, r = correlation1('len', df=sub)
    rows.append(('Ch5.1', c, 'length_MWU', p, r))
    # 逐值 Fisher，只纳入 count >= 10 的值
    df_val = correlation5_1_val(c)
    for _, row in df_val.iterrows():
        total = row['label1_num'] + row['label2_num']
        if total >= 10:
            rows.append(('Ch5.1_val', c, f'val={row["value"]}', row['p'], row['ratio_2']))
    # 逐长度 Fisher，只纳入 count >= 10 的长度
    df_len = correlation5_1_len(c)
    for _, row in df_len.iterrows():
        total = row['label1_num'] + row['label2_num']
        if total >= 10:
            rows.append(('Ch5.1_len', c, f'len={row["value"]}', row['p'], row['ratio_2']))

# Ch5.2 — 每列 6 个聚合器各算一次检验
for c in ch5_float_heavy:
    d = correlation5_2(c)
    rows.append(('Ch5.2', c, 'p_len',  d['p_len'],  d['r_len']))
    rows.append(('Ch5.2', c, 'p_mean', d['p_mean'], d['r_mean']))
    rows.append(('Ch5.2', c, 'p_std',  d['p_std'],  d['r_std']))
    rows.append(('Ch5.2', c, 'p_max',  d['p_max'],  d['r_max']))
    rows.append(('Ch5.2', c, 'p_skew', d['p_skew'], d['r_skew']))
    rows.append(('Ch5.2', c, 'p_kurt', d['p_kurt'], d['r_kurt']))

# Ch5.3 — 4 个 domain
for letter in ['a', 'b', 'c', 'd']:
    columns = [c for c in df.columns if c.startswith(f'domain_{letter}_seq_')]
    if columns:
        p, mmd2 = correlation5_3_rff(letter, n_perm=1000)
        rows.append(('Ch5.3', f'domain_{letter}', 'MMD', p, mmd2))

# ── BH-FDR（分章独立做，避免跨检验方法 p 值地板不同造成的偏差）──
rdf = pd.DataFrame(rows, columns=['chapter', 'column', 'aggregator', 'p_raw', 'effect'])
rdf['p_bh'] = np.nan
rdf['sig_bh'] = False

for chapter, grp in rdf.groupby('chapter'):
    p = grp['p_raw'].values
    rdf.loc[grp.index, 'p_bh'] = bh_adjusted(p)
    rdf.loc[grp.index, 'sig_bh'] = bh_sig(p)

rdf = rdf.sort_values(['chapter', 'p_bh'])

print(f'BH-FDR α=0.05（分章）\n')
for chapter, grp in rdf.groupby('chapter', sort=False):
    m = len(grp)
    k = grp['sig_bh'].sum()
    print(f'  {chapter:<12s} m={m:>4d}  显著 {k}/{m}')
    if k > 0:
        sig = grp[grp['sig_bh']]
        for _, row in sig.iterrows():
            print(f'    {row["column"]:<35s} {row["aggregator"]:<15s} '
                  f'p_raw={row["p_raw"]:.2e}  p_bh={row["p_bh"]:.4f}')
    print()

rdf.to_csv('_output_ch7_bh_fdr.csv', index=False)
print('→ _output_ch7_bh_fdr.csv')

# %%
