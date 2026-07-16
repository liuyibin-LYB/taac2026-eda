# 标签相关性分析：混合数据类型的统计方法体系

> Label-vs-Feature Correlation Analysis across Mixed Data Types — a Methodology Keensight
>
> v1.7 · 二〇二六年七月
>
> 北京大学物理学院 · Rise-AGI

> **怎么读**：只想"对这列数据该用什么检验"，直接看卷首[决策树](#卷首决策树一列数据该走哪条路)；想知道"为什么是这个检验而不是别的"，下潜到对应章的推演。两轨严谨度相同，推演只是把同一件事讲全。

---

## 脉络依赖图

```mermaid
graph TD
    R["起点:demo_1000.parquet 混合数据类型<br/>标量/数组/序列 × 连续/离散/缺失"]
    R --> T["卷首:类型→方法决策树"]
    T --> C1["Ch1:标量连续<br/>MWU + rank-biserial r"]
    T --> C2["Ch2:标量离散<br/>2.1 低基数 Fisher + Cramér's V<br/>2.2 高基数 Chi² + 合并稀有种类的 Cramér's V"]
    T --> C3["Ch3:缺失作为信号<br/>Fisher + Δ% + Plancade combined"]
    T --> C4["Ch4:数组/对象<br/>聚合统计 + MWU"]
    T --> C5a["Ch5.1:变长int集合<br/>explode→逐值Fisher富集"]
    T --> C5b["Ch5.2:变长float重尾<br/>log+pooling→MWU"]
    T --> C5c["Ch5.3:有序行为序列<br/>padding+attention / MMD"]
    T --> C6["Ch6:混合互信息 MMI<br/>KSG mixed estimator"]
    C1 --> C7["Ch7:多重检验校正<br/>Bonferroni / BH-FDR"]
    C2 --> C7
    C3 --> C7
    C4 --> C7
    C5a --> C7
    C5b --> C7
    C5c --> C7
    C6 --> C7
```

> **图怎么读**：从起点出发，按列的数据类型落入决策树对应分支，每支独立计算效应量与 p 值，最后在 [Ch7](#ch7--多重检验校正从-p-值到可信结论) 统一做多重检验校正。Ch1–Ch6 相互独立，可按需跳读。

---

## 起点：问题、约定与到达判据

**约定 1**（读者起点）

默认你：已通过 demo_1000.parquet 的 EDA（见 `eda_demo/FINDINGS.md`），熟悉数据的两根轴（稀疏 vs 稠密 × 定长 vs 变长）、列分类（7 桶：`*_int_feats_*` 离散标量 / `*_dense_feats_*` 定长稠密数组 / `*_seq_*` 行为序列 / 变长 `*_int_feats_*` / 变长 `*_dense_feats_*` / 主键 / 时间戳）、以及 label_type ∈ {1,2}（93:7）的基本事实。具备本科统计基础（假设检验、置信区间），但 p 值与效应量本文就地定义，不做预设。

**约定 2**（全局记号）

- 样本总行数 $N$；正例（label=2）行数 $N_{+}$，负例（label=1）行数 $N_{-}$
- 某特征列取值记为 $\{x_{i}\}_{i=1}^{N}$，正例组 $\{x_{i}^{+}\}$，负例组 $\{x_{i}^{-}\}$
- $p$ 值（p-value）：在原假设 $H_{0}$（标签与特征无关）下，观察到当前统计量或更极端值的概率。$p$ 越小 = 数据与 $H_{0}$ 越不一致；$p < 0.05$ 仅表示"纯随机很难产生这个结果"，不等于"效应很大"——效应量另报
- **效应量（effect size）**：与 $p$ 值并列——$p$ 值回答"差异是否可能由随机产生"，效应量回答"差异有多大"。大样本下极小的实质性差异也能 $p<0.001$，故**效应量与 $p$ 值必须同报**

**约定 3**（到达判据）

读完本文，你应能：
1. 面对任意一个混合类型的数据表，对每一列独立给出：该用什么检验、该报什么效应量、为什么；
2. 区分"统计显著"与"实质显著"——能解释为什么仅靠 $p$ 值不够；
3. 在多重检验场景下正确应用 Bonferroni 或 BH-FDR 校正，知道何时该用哪个。

**本文要回答的真问题**——它不是罗列统计检验目录，而是从 demo_1000 的实际情况出发：

一张工业推荐日志表里，142 列包含标量连续值、二值/低基数离散值、变长数组、行为序列、以及大比例缺失。你要比较 label=1 与 label=2 两组在这些特征上有无差异——但**不同数据类型的分布假设、检验功效、效应量尺度完全不同**。若对所有列统一用 t 检验 + Cohen's d，那就犯了教科书级别的误用。本文给出一个按类型分路径、每条路径配备最优检验 + 效应量的方法论框架。

---

## 卷首决策树：一列数据该走哪条路

以下决策树覆盖 demo_1000 的全部列类型。运行时对每列依次判断：

```
列 X 的数据类型是？
├─ 标量（每行单个值）
│  │  命名规则：*_int_feats_* = 离散（类别 ID/哈希值/计数），*_dense_feats_* = 稠密（但全为数组，见下）
│  ├─ 连续标量（如价格、时长、分数）→ Ch1（MWU + rank-biserial r）
│  │  │  注：本数据集中没有连续标量列——所有 *_int_feats_* 均为离散，Ch1 保留供含真正连续标量的数据集使用
│  ├─ 离散标量（*_int_feats_*，nunique 从 2 到 789 不等）→ Ch2
│  │  ├─ 低基数（nunique ≤ 10）→ Fisher exact + Cramér's V（Ch2.1）
│  │  └─ 高基数（nunique > 10）→ Chi² + 合并稀有种类的 Cramér's V（Ch2.2）
│  └─ 缺失率 > 0 → 同时走 Ch3（缺失作为独立信号）
├─ 数组/对象（每行是 list/array）
│  │  命名规则：*_dense_feats_* = 稠密 embedding，*_seq_* = 行为序列
│  ├─ 定长浮点向量（*_dense_feats_*，fixed dim）→ Ch4：逐维标准化→L2/L1→MWU
│  ├─ 变长 int 数组（变长 *_int_feats_*）→ Ch5.1：explode→逐值 Fisher 富集
│  ├─ 变长 float 数组（变长 *_dense_feats_*，重尾）→ Ch5.2：log + pooling → MWU
│  ├─ 有序行为序列（*_seq_*）→ Ch5.3：padding + attention / MMD
│  └─ 缺失率 > 0 → 同时走 Ch3
└─ 以上各支均不适用（如混合型值 / 无清晰分布假设）→ Ch6（互信息作为备用通道）
```

> **一个列可以走多条路径**：例如 `user_int_feats_82`（离散标量 + 缺失 20.6%），应同时走 [Ch2](#ch21--标量离散低基数k-le-10fisher-exact--cramérs-v)（离散值差异）+ [Ch3](#ch3--缺失作为信号两阶段检验)（缺失率差异），两条路径独立计算、独立报告，最后在 [Ch7](#ch7--多重检验校正从-p-值到可信结论) 一并校正。

**快速对照表**（demo_1000 列 → 方法）：

| 列类型 | demo 实例 | 检验方法 | 效应量 | 章 |
|---|---|---|---|---|
| 连续标量 | **本数据集无** | MWU | Rank-Biserial $r$ | [Ch1](#ch1--标量连续特征mann-whitney-u--rank-biserial-correlation) |
| 离散标量 int（低基数 ≤10） | `user_int_feats_1`（nunique=4） | Fisher exact | Bias-corrected Cramér's $\tilde{V}$ | [Ch2.1](#ch21--标量离散低基数k-le-10fisher-exact--cramérs-v) |
| 离散标量 int（高基数 >10） | `item_int_feats_16`（nunique=789） | Chi² + 合并稀有种类的 Cramér's $\tilde{V}$ | Bias-corrected Cramér's $\tilde{V}$ | [Ch2.2](#ch22--标量离散高基数k--10chi²--合并稀有种类的-cramérs-v) |
| 二值（nunique=2） | `item_int_feats_126`（{0,1}） | Fisher exact | Odds Ratio | [Ch2.1](#ch21--标量离散低基数k-le-10fisher-exact--cramérs-v) |
| 有缺失的列 | `user_int_feats_86`（缺 70.6%） | Fisher exact（缺失指示矩阵） | $\Delta$缺失率% + Combined p | [Ch3](#ch3--缺失作为信号两阶段检验) |
| 定长稠密向量 | `user_dense_feats_61`（dim=256） | 逐维标准化→L2/L1/mean→MWU | Rank-Biserial $r$ | [Ch4](#ch4--定长稠密向量逐维标准化l2l1mwu) |
| 变长 int 集合 | `user_int_feats_15` | explode→逐值 Fisher 富集 | $\text{ratio}_{2}$ vs baseline + Fisher p | [Ch5.1](#ch51--变长-int-集合explode逐值-fisher-富集) |
| 变长 float 重尾 | `user_dense_feats_62` | log1p + 聚合统计 → MWU | Rank-Biserial $r$ | [Ch5.2](#ch52--变长-float-重尾序列log--pooling--mwu) |
| 有序行为序列 | `domain_a_seq_*` | padding + attention / MMD | MMD 统计量 / Rank-Biserial $r$ | [Ch5.3](#ch53--有序行为序列padding--attention--mmd) |

---

## Ch1 · 标量连续特征：Mann-Whitney U + Rank-Biserial Correlation

> **适用本数据集？** 否。demo_1000 的所有标量列均为 `*_int_feats_*`（整数编码的离散特征），不存在真正的连续标量。`*_dense_feats_*` 均为数组/向量，定长走 [Ch4](#ch4--定长稠密向量逐维标准化l2l1mwu)、变长走 [Ch5](#ch5--变长数组特征三类分治)。本章方法保留供含连续标量（如价格、时长、分数）的数据集使用。

### 规格

**适用条件**：列 X 是标量数值型，取值有连续尺度（值域宽、分布稀疏、大小有意义）。对 label=1 与 label=2 两组，要检验"两组的 X 分布是否来自同一总体"。

**定义 1.1（Mann-Whitney U 检验）** 不假设正态性、不假设方差齐性。将所有样本按 X 值排序、赋予秩（rank），检验两组秩的分布是否有系统性差异。原假设 $H_{0}$：两组来自同一分布（严格说是"从两组各随机抽一个值，$P(X_{+} > X_{-}) = P(X_{-} > X_{+})$"）。

设 $n_{1} = N_{-}$（label=1 组）、$n_{2} = N_{+}$（label=2 组）为两组样本量，$R_{1}$ 为 label=1 组的秩和。U 统计量：

$$
U = R_{1} - \frac{n_{1}(n_{1}+1)}{2}
$$

$U$ 的直观含义：在所有 $n_{1} \times n_{2}$ 对 $(x_{\text{label=1}}, x_{\text{label=2}})$ 中，label=1 大于 label=2 的对数。p 值（定义见约定 2）由 `scipy.stats.mannwhitneyu(g1, g2, alternative='two-sided')` 给出（$U$ 与 $H_{0}$ 下正态近似比较，内置连续性校正）。注意第一参数是 label=1 组（负例），使 $U$ 小时对应 label=2 偏大。

**定义 1.2（Rank-Biserial Correlation $r$，效应量）**

$$
r = 1 - \frac{2U}{n_{1} n_{2}}, \quad r \in [-1, 1]
$$

- $r > 0$：label=2 的值系统偏大；$r = 0$：两组秩完全混合；$|r| \approx 0.1$ 小、$0.3$ 中、$0.5$ 大（与 Pearson $r$ 同量纲，可直接类比）。

**定义 1.3（标准误与置信区间）** 渐近标准误（Willson 1976）：

$$
\mathrm{SE}(r) = \sqrt{\frac{n_{1} + n_{2} + 1}{3\,n_{1} n_{2}}}
$$

95% CI 经 Fisher $z$ 变换：$z = \operatorname{arctanh}(r)$，$\mathrm{SE}(z) = 1 / \sqrt{n_{1} + n_{2} - 3}$，再逆变换回 $r$ 尺度：

$$
\mathrm{CI}_{\mathrm{lo}} = \tanh\!\big(z - 1.96 \times \mathrm{SE}(z)\big), \qquad
\mathrm{CI}_{\mathrm{hi}} = \tanh\!\big(z + 1.96 \times \mathrm{SE}(z)\big)
$$

**计算清单（逐列 7 步）**：

| 步骤 | 操作 |
|---|---|
| 1 | `g1 = df[df['label_type']==1][c].dropna()` |
| 2 | `g2 = df[df['label_type']==2][c].dropna()` |
| 3 | 调 `mannwhitneyu(g1, g2, alternative='two-sided')` → U, p |
| 4 | $r = 1 - 2U / (n_{1} n_{2})$ |
| 5 | $\mathrm{SE}(r) = \sqrt{(n_{1}+n_{2}+1) / (3 n_{1} n_{2})}$ |
| 6 | $z \leftarrow \operatorname{arctanh}(r)$，$\mathrm{SE}(z) \leftarrow 1/\sqrt{n_{1}+n_{2}-3}$，CI $\leftarrow \tanh(z \pm 1.96\,\mathrm{SE}(z))$ |
| 7 | 所有列 p 汇齐 → BH-FDR（[Ch7](#ch7--多重检验校正从-p-值到可信结论)） |

> **为什么不用 t 检验 + Cohen's d**：t 检验假设正态性；Cohen's $d$ 用均值差除以标准差，对重尾/偏斜分布敏感。demo 的变长稠密列（FINDINGS.md §8.3）|x| 跨 3.5 个数量级——此时均值和标准差本身就不稳定，基于秩的 $r$ 是更稳健的选择。

### 推演

**MWU 的原理直觉。** 将两组数据混在一起从小到大排序。如果两组分布完全相同，正例和负例的秩会随机交织——负例的秩和在期望值附近。如果正例的秩系统性地偏高（或偏低），则两组分布不同。MWU 用"所有可能的正-负例对中，负例大于正例的比例"来量化这一点，该比例通过 $U / (n_{1}n_{2})$ 计算。$r = 1 - 2U/(n_{1}n_{2})$ 等价于 $P(\text{label=2} > \text{label=1}) - P(\text{label=1} > \text{label=2})$——两组间"胜率差"。

**与 t 检验的取舍边界。** 大样本且数据近似正态时，t 检验功效略高（检出真实差异的灵敏度更高）。但 demo 及工业推荐数据的特征极少满足正态——多数呈长尾、多峰、或有界。此时 MWU 的功效反而高于 t 检验（Hodges-Lehmann 相对效率 ≥ 0.864，且可以 > 1；Hodges & Lehmann 1956）。一条实用判据：先画两组的直方图/箱线图——若形状近似对称钟形，t 检验可用；若明显偏斜或有离群点，MWU 是默认选择。

**Rank-biserial $r$ vs Cohen's $d$。** 两者都是标准化效应量，差异在于"标准化"的分母：Cohen's $d$ 用原始尺度的标准差（对离群值敏感），$r$ 用秩（对离群值不敏感）。当数据有极端离群值时，$d$ 可能被一个点拉向错误方向，$r$ 不会。报告时可同时给出 $r$ 供比较、$d$ 供熟悉传统效应量的人参考——但以 $r$ 为准。

---

## Ch2.1 · 标量离散低基数（$K \le 10$）：Fisher Exact + Cramér's V

### 规格

**适用条件**：列 X 是标量离散型，nunique ≤ 10。构造 $2 \times K$ 列联表（行 = label {1,2}，列 = X 的 $K$ 个取值），检验"标签与 X 取值是否独立"。

demo 中 32 列离散标量中有 10 列满足此条件：`user_int_feats_1/49/50/51/58/59/106`、`item_int_feats_13/81/126`。

**定义 2.1（Fisher exact test）** 在固定行列边和的条件下，用超几何分布计算观察到当前列联表（或更极端）的精确概率。不依赖大样本近似。$K=2$（2×2 表）时为首选；$K>2$ 时可用 Freeman-Halton 扩展（Freeman & Halton 1951）。

**定义 2.2（Odds Ratio，二值特征特化）** 当 $K=2$（2×2 表），除 Cramér's $V$ 外，优选用 Odds Ratio：

$$
\mathrm{OR} = \frac{n_{11} \cdot n_{22}}{n_{12} \cdot n_{21}}
$$

其中 $n_{ij}$ 是 label=i、feature=j 的计数。$\mathrm{OR}=1$ 表无关联，$\mathrm{OR}>1$ 表示 label=2 更可能取 feature=1。OR 可直接转化为 Cohen's $d$（$d = \ln(\mathrm{OR}) \times \sqrt{3}/\pi$；Chinn 2000, *Stat Med*），便于跨类型比较效应量。

**定义 2.3（Cramér's V，标准版）** Chi² 的标准化效应量，$K \ge 2$ 时均可用：

$$
\chi^{2} = \sum_{i,j} \frac{(O_{ij} - E_{ij})^{2}}{E_{ij}}, \qquad
V = \sqrt{\frac{\chi^{2}}{N \cdot \min(2-1, K-1)}} = \sqrt{\frac{\chi^{2}}{N}}
$$

其中 $O_{ij}$ 为 cell $(i,j)$ 的观测频数，$E_{ij}$ 为 $H_{0}$ 下的期望频数（$E_{ij} = \text{行合计}_i \times \text{列合计}_j / N$）。因只有 2 行，$\min(1, K-1)=1$，故 $V = \sqrt{\chi^{2} / N}$。$V \in [0,1]$，$V \approx 0.1$ 小、$0.3$ 中、$0.5$ 大（Cohen 1988）。

**定义 2.4（Bias-corrected Cramér's V，Bergsma 2013）** 标准 $V$ 在小样本下正偏。Bergsma (2013, [DOI: 10.1016/j.jkss.2012.10.002](https://doi.org/10.1016/j.jkss.2012.10.002)) 给出三步骤校正。设列联表有 $R$ 行、$C$ 列（对本场景 $R=2$，$C=K$）：

**Step 1** — 校正 $\phi^{2} = \chi^{2}/N$，减去 $H_{0}$ 下的期望偏倚：
$$
\tilde{\phi}^{2}_{+} = \max\!\left(0,\; \frac{\chi^{2}}{N} - \frac{(R-1)(C-1)}{N-1}\right)
$$

**Step 2** — 校正分母自由度：
$$
\tilde{R} = R - \frac{(R-1)^{2}}{N-1}, \qquad \tilde{C} = C - \frac{(C-1)^{2}}{N-1}
$$

**Step 3** — 校正版 Cramér's V：
$$
\tilde{V} = \sqrt{\frac{\tilde{\phi}^{2}_{+}}{\min(\tilde{R}-1,\ \tilde{C}-1)}}
$$

对本场景（$R=2$ 行，$C=K$ 列）：$\min(\tilde{R}-1,\tilde{C}-1) \approx 1$，$(R-1)(C-1)/(N-1) \approx (K-1)/N$，退化为简化式 $\tilde{V} \approx \sqrt{\max(0,\ \chi^{2}/N - (K-1)/N)}$。代码实现用完整三步骤。

> **$\tilde{V}$ 的动机**：在 $H_{0}$ 下 $\mathbb{E}[\chi^{2}/N] \approx (K-1)/N > 0$——即使完全无关联，标准 $V$ 也会"看到"正效应。Bergsma 校正在 $H_{0}$ 下近似无偏。

**计算清单（低基数逐列）**：

| 步骤 | 操作 |
|---|---|
| 1 | 构造 `pd.crosstab(df['label_type'], df[c])` → 2×K 列联表 |
| 2 | 2×2 → `scipy.stats.fisher_exact`；2×K → Fisher-Freeman-Halton（demo 上 $K \le 10$ 一律用 Fisher，不用 Chi²） |
| 3 | 若 Fisher 直接得 p；若需效应量，算 $\chi^{2}$ 后得 $V$ 与 $\tilde{V}$ |
| 4 | 2×2 额外报 OR + 95% CI（Woolf 法：$\mathrm{SE}(\ln\mathrm{OR}) = \sqrt{1/n_{11}+1/n_{12}+1/n_{21}+1/n_{22}}$，CI $= \exp(\ln\mathrm{OR} \pm 1.96 \times \mathrm{SE})$；或用 `scipy.stats.contingency.odds_ratio` 的 `.confidence_interval()` 方法，需 scipy ≥ 1.9） |
| 5 | 所有列 p 汇齐 → BH-FDR（[Ch7](#ch7--多重检验校正从-p-值到可信结论)） |

### 推演

**Chi² vs Fisher 的边界。** "所有 $E_{ij} \ge 5$"来自 Cochran (1954)。demo 的 label 分布 931:69——边和极偏斜，某些 cell 期望频数可能很小。以一个具体 cell 为例：若某稀有类别仅 label=2 出现 2 次，其期望频数 $E_{2j} \approx 69 \times 2 / 1000 \approx 0.14 \ll 5$。Chi² 在此类 cell 上的 $(O-E)^{2}/E$ 项严重偏离 $\chi^{2}$ 分布，导致 p 值不可靠。Fisher exact 基于超几何分布——固定边和、不依赖大样本渐近，**因此 demo 上 $K \le 10$ 一律用 Fisher，不用 Chi²。**（Agresti 2007 是分类数据分析的标准教材，提供了此决策的系统论述。）

---

## Ch2.2 · 标量离散高基数（$K > 10$）：Chi² + 合并稀有种类的 Cramér's V

### 规格

**适用条件**：列 X 是标量离散型，nunique > 10。Fisher exact 在 2×789 表上计算量爆炸且绝大部分 cell 为 0 或 1——没有统计意义。改用 Pearson Chi²，但需先合并稀有种族以满足近似条件。

demo 中 32 列离散标量中有 22 列满足此条件（`user_int_feats_3/4/48/52/53/54/55/56/57/82/93/110`、`item_int_feats_5/6/7/8/9/10/12/16/114/119`）。

**定义 2.5（稀有类别合并）** 当 $K$ 大而 label=2 仅 69 行时，大部分取值在 label=2 组仅出现 0 或 1 次。合并策略：

1. 对 label=2 中出现频次 ≤ 2 的取值，合并为单一类别 `"other"`
2. 合并后的有效列数 $K'$ 通常降到 15-30
3. 检查合并后列联表——若仍有 cell 的 $E_{ij} < 5$，进一步降低合并阈值

**定义 2.6（合并后 Chi² 检验）** 在合并后的 $2 \times K'$ 表上计算 Pearson Chi²：

$$
\chi^{2} = \sum_{i,j} \frac{(O_{ij} - E_{ij})^{2}}{E_{ij}}, \quad df = K'-1
$$

效应量仍用 Bergsma 偏差校正 Cramér's $\tilde{V}$（定义 2.4）。$\tilde{V}$ 本身已对 $K'$ 做偏倚收缩，合并不会人为放大效应量。

**若合并后仍稀疏**：用置换检验替代 Chi² 近似——打乱标签 $B$ 次（如 $B=10000$），每次重算 $\chi^{2}$，原始 $\chi^{2}$ 在打乱分布中的分位数即为 $p$ 值。此方法不依赖任何渐近假设。

**兜底方案**：若以上均不可靠，走 [Ch6](#ch6--混合互信息-mmi一条备用通道) 互信息（`sklearn.feature_selection.mutual_info_classif`），不依赖列联表假设，但丢失方向性。

### 推演

**合并保留了最有区分力的信号。** 以 `item_int_feats_16`（nunique=789）为例：label=2 仅 69 行，789 个取值中绝大多数在 label=2 组出现 0 次。将 label=2 中出现 ≤ 2 次的取值合并为 "other" 后，$K' \approx 20$。合并后的列联表保留了在 label=2 中高频出现的那几个取值——它们正是可能的信号源。丢失的是那些在 label=2 中仅出现 1 次的值——即使不合并，单次出现也无法提供统计推断。

**为什么不用 MWU。** MWU 假设值有大小顺序，但离散特征的整数取值只是类别标签——"类别 200 > 类别 5"没有意义。对离散特征用 MWU 等价于假设了一个假的顺序尺度，会引入虚假的秩关联。

---

## Ch3 · 缺失作为信号：两阶段检验

### 规格

**核心观点**：缺失不是噪声——缺失本身可能是标签的强信号。工业推荐数据中，某些特征"有值"vs"缺失"的分布在不同标签间可能显著不同。

缺失有三类机制（Little & Rubin 2002）：**MCAR**（Missing Completely At Random，完全随机缺失，无信息）、**MAR**（Missing At Random，缺失与否与标签有关）、**MNAR**（Missing Not At Random，缺失与否由缺失值本身决定——如低活用户缺大量行为特征）。在推荐日志中后两类常见。$M_{i}$ 与 label 的 Fisher 检验捕获这两类信号，而经典缺失值填补会抹掉它。

**方法**：对每列构造缺失指示矩阵 $M_{i} = \mathbb{1}[X_{i} \text{ 缺失}] \in \{0,1\}$，这是一个二值变量，走 Ch2 的 Fisher exact test。报告两份效应量：

1. **$\Delta$ 缺失率**（最直观）：$\text{miss}_{+} - \text{miss}_{-}$，即正例缺失率减去负例缺失率。单位是百分点，直接可感。
2. **Odds Ratio**（缺失指示矩阵的 OR）：$\mathrm{OR} > 1$ 表示正例更可能缺失。

**定义 3.1（Plancade et al. 2022 combined test）** 将"值差异 p 值"与"缺失率差异 p 值"合并为一个联合检验统计量，回答"该列与标签是否整体有关联"。Plancade et al. (2022, *PeerJ*, [DOI: 10.7717/peerj.13525](https://doi.org/10.7717/peerj.13525)) 的原方案针对蛋白质组学稀疏数据，用 GLMM（广义线性混合模型，Generalized Linear Mixed Model）建模缺失指示矩阵 + LMM（线性混合模型，Linear Mixed Model）建模观测强度，再经 Fisher's combined probability test 合并：

$$
S = -2\,(\ln p_{\text{value}} + \ln p_{\text{missing}})
$$

**显著性评估用置换检验（permutation test）**而非 $\chi^{2}(4)$ 近似——因为两检验在样本上可能相关（尤其在 MNAR 下，低丰度同时驱动"更可能缺失"和"观测值更低"），破坏独立性假设。置换检验打乱标签 $B$ 次（如 $B=10000$），计算每次的 $S$，原始 $S$ 在打乱分布中的分位数即为 $p_{\text{combined}}$。

本场景的适配：将 GLMM/LMM 替换为 Ch1 的 MWU（连续值差异）或 Ch2 的 Fisher exact（离散值差异）+ Fisher exact（缺失指示矩阵差异），其余合并逻辑相同。

> **报告规范**：单列报告三条——① 值差异 $p_{\text{value}}$ + 效应量（Ch1 或 Ch2）；② 缺失率差异 $p_{\text{missing}}$ + $\Delta$%；③ 联合 $p_{\text{combined}}$。三条各自独立解释，不要用 combined $p$ 替代前两条。

### 推演

**Combined test 的行为直觉。** Fisher's method 将两个独立的 p 值合并——若两检验完全独立且在 $H_{0}$ 下 p 值均匀分布，$-2\ln(p_{1})$ 和 $-2\ln(p_{2})$ 各自 $\sim \chi^{2}(2)$，$S \sim \chi^{2}(4)$。但本场景两检验用同一样本集，不满足独立性，故置换检验是更安全的显著性评估方式——打乱标签后重算所有统计量，不依赖任何分布假设。Plancade et al. (2022) 的模拟表明此流程在 MNAR 和 MAR 下均稳健。

---

## Ch4 · 定长稠密向量：逐维标准化 → L2/L1 → MWU

### 规格

**适用条件**：列值是定长浮点向量（list 或 np.ndarray，每行等长）。demo 中 11 列（`ch4_fixed_dense`，维度 10–320），均为预训练 embedding——坐标固定、不可对易、各向异性（各维量级差异可达 2580×，见 FINDINGS.md §8.3）。

**思路**：不做逐维 MWU（d 次检验放大 Ch7 校正压力；单维信号微弱），而是将整向量聚合为若干标量统计量再做 MWU。聚合前必须先逐维标准化——维间量级差异悬殊，否则 L2 被量级最大的维度垄断。

**定义 4.1（定长向量的标准化与聚合）**

1. **逐维标准化**：对每个坐标维度 $j = 1,\dots,d$，将 $\{X_{i}[j]\}$ 转为 z-score。常数维度（`std=0`）标准化后全为 0，用 `np.where(std==0, 1, std)` 防除零。
2. **聚合标量**：
   - **L2 范数**：$\|X_{i}^{\text{std}}\|_{2} = \sqrt{\sum_{j} (X_{i}^{\text{std}}[j])^{2}}$（主标量——平方消负号，信息非负叠加不坍缩）
   - **L1 范数**：$\|X_{i}^{\text{std}}\|_{1} = \sum_{j} |X_{i}^{\text{std}}[j]|$（辅助）
   - **跨维均值**：$\frac{1}{d}\sum_{j} X_{i}^{\text{std}}[j]$（辅助——z-score 后每维均值为 0，跨维均值向 0 坍缩，信号弱）
3. 每个聚合标量独立做 MWU + rank-biserial $r$（复用 Ch1 的 `correlation1`）。

**计算清单**：
| 步骤 | 操作 |
|---|---|
| 1 | `arr = np.stack(df[c].dropna())` → `(n, d)` |
| 2 | `arr_std = (arr - arr.mean(axis=0)) / np.where(arr.std(axis=0)==0, 1, arr.std(axis=0))` |
| 3 | `L2 = np.sqrt((arr_std**2).sum(axis=1))`，`L1 = np.abs(arr_std).sum(axis=1)` |
| 4 | 对 L2/L1/mean 分别调 `mannwhitneyu` → p, r |

### 推演

**为什么不做逐维 MWU。** $d$ 个维度各做一次检验，Ch7 的 Bonferroni 阈值需除以 $d$——256 维时 $\alpha_{\text{adj}} \approx 0.0002$，几乎不可能存活。且单维信号需在整向量背景下解释才有意义——"第 47 维有差异"本身不提供可操作的建模结论。L2/L1 将向量压为一个数，MWU 问"向量整体大小是否与标签相关"，答案对不同下游任务一致有用。

**跨维 mean 坍缩原理。** z-score 标准化后每维均值为 0——对各样本，跨维均值的期望为 0，样本间方差为 $O(1/d)$（各维贡献可正可负，叠加时倾向抵消）。L2 则每维贡献非负（平方后 ≥ 0），$d$ 项叠加后方差为 $O(1)$——差异不消失。注意：若维度间存在强相关性（如 embedding 中常见），协方差项会使 mean 的方差大于 $O(1/d)$ 的理论下限，但实践中 L2 仍稳健优于 mean。

**demo 结果**（2026-07-14，详见 `eda.py` 中 `correlation4()` 输出）：11 列定长 embedding 全部不显著（最小 p=0.11，|r| 均 < 0.12）——预训练 embedding 编码通用语义相似性，不直接对齐 label_type。与 Ch2.2 的离散特征形成对比（12 列 p<0.001，$\tilde{V}$ 最高 0.85）。

---

## Ch5 · 变长数组特征：三类分治

变长数组在 demo 中占 68 列，但元素类型和结构决定了它们**不是一种数据**——int 集合（ID 标签袋）、float 序列（重尾标量流）、有序行为序列（时间排列的事件流）三种的建模路径完全不同。以下按子类分章，各配专属方法。

---

### Ch5.1 · 变长 int 集合：explode → 逐值 Fisher 富集

#### 规格

**适用条件**：列值是变长 int 数组，每个元素为整数 ID，集合无序（每行是一袋兴趣标签/行为 ID）。demo 中 16 列（`ch5_int_sets`），如 `user_int_feats_15`（长度 1–12，词表 372，均频 6.5）。

**核心洞察**：聚合 MWU 在此失效——一个强信号 ID 出现几十次，埋在数百个噪声 ID 里，整体秩偏移被稀释。但若把集合拆开，逐个 ID 问"有 v 的行是否 label 分布有偏"，信号 ID 立即暴露。

**定义 5.1（逐值 Fisher 富集检验）** 对列中出现的每个值 $v$，构造 2×2 表：

| | 出现 $v$ | 未出现 $v$ |
|---|---|---|
| label=1 | $h_{1}$ | $N_{-} - h_{1}$ |
| label=2 | $h_{2}$ | $N_{+} - h_{2}$ |

其中 $h_{1}, h_{2}$ 为**行级**计数——包含值 $v$ 的**行**中 label=1 和 label=2 各有多少（不是元素级计数！一个行可能有多个元素，该行出现 $v$ 即计入）。用 Fisher exact 检验。

**效应量**：$\text{ratio}_{2} = h_{2} / (h_{1}+h_{2})$ ——出现过 $v$ 的行中 label=2 的占比。与 baseline $N_{+}/N \approx 6.9\%$ 比较。

**关键实现细节**：

- **保留原 index**：`explode` 时**不** `reset_index`——`grp.index.unique()` 直接回溯到原 df 的行，用于行级计数。
- **最小频次阈值**：`min_count ≥ 10`。出现 1–5 次的值即使恰好全落在 label=2 也不可信（Fisher 在小样本下 p 值波动大）。此阈值为经验规则——N=1000、label=2 仅 69 行的条件下，< 10 次出现的值缺乏统计效力；若数据规模不同，应相应调整。
- **真/假信号判据**：真信号 = 出现 ≥30 次 + $\text{ratio}_{2} > 2\times$ baseline + $p < 0.01$。出现 < 10 次 + 比率极高 = 低频假阳性（见 FINDINGS.md §10.2）。
- **边界情况**：(a) 若所有值均低于 min_count → 报告"无单一 ID 足够频繁，若有信号需走聚合路径(Ch5.2 或 Ch6)"。(b) 若 explode 后为空（所有行均为空列表）→ dropna 后无剩余行，直接跳过该列。

**辅助：长度 Fisher 检验**。每行的集合长度 $L_{i} = \operatorname{len}(X_{i})$ 是个标量，可走 MWU 或按长度值做逐值 Fisher（同上逻辑）——问"集合大小为 $k$ 的行的 label 分布是否有偏"。

**计算清单**：
| 步骤 | 操作 |
|---|---|
| 1 | `sub = df[[c, 'label_type']].dropna().explode(c)`（保留 index） |
| 2 | `sub[c] = pd.to_numeric(sub[c])` 转数值 dtype |
| 3 | 按值 groupby，取 `grp.index.unique()` 回溯行 |
| 4 | 对每个值构造上述 2×2 表 |
| 5 | Fisher exact → p + $\text{ratio}_{2}$ |
| 6 | 过滤 `min_count < 10`，按 p 排序 |

#### 推演

**为什么 MWU 不行。** 设一个 ID 在 1000 行中出现 30 次，其中 label=2 占 21%。其余 970 行没有这个 ID，label 分布是 baseline 6.9%。做 MWU 时，这个 ID 的存在只影响 30/1000 = 3% 的行的秩——信号被其余 97% 的行的随机秩偏差淹没。逐值 Fisher 直接比较"有 ID"vs"无 ID"两组的 label 比例，不涉及秩，信号完整保留。

**行级 vs 元素级计数。** 若用元素级计数（`grp['label_type'].value_counts()`），同一行出现多次值 $v$ 会重复计入——导致该行被多重加权，人为放大信号。行级计数每个包含 $v$ 的行只计一次，与"这行有没有这个 ID"的直观解释一致。

**与 Ch2.1/Ch2.2 的关系。** Ch2 处理的是标量离散列——每行一个值；Ch5.1 处理的是变长集合——每行 0 到多个值。Ch2 的 2×K 列联表一行只落一列；Ch5.1 一行可能同时"属于"多个值，因此必须用每个值的独立 2×2 表。

**demo 首列发现**（`ch5_int_sets[0]`，2026-07-14）：值 88 出现 33 次，7 次 label=2，$\text{ratio}_{2}=21.2\%$（3× baseline），$p=0.0055$——唯一真信号。值 75 出现 218 次但 $\text{ratio}_{2}=10.2\%$（1.5× baseline），$p=0.10$——不显著。其余"显著"值均为低频假阳性（出现 1–2 次，恰好落在 label=2）。

---

### Ch5.2 · 变长 float 重尾序列：log + pooling → MWU

#### 规格

**适用条件**：列值是变长 float 数组，元素为连续标量，分布重尾（|x| 跨越 3+ 个数量级）。demo 中 7 列（`ch5_float_heavy`），如 `user_dense_feats_62`（词表 6，均频 322，p99/p1 ≈ 3.5 个数量级，见 FINDINGS.md §8.3）。

**思路**：先 log 压缩重尾，再聚合为标量统计量，最后走 Ch1 的 MWU。

**定义 5.2（log + 聚合统计）**

1. **log 压缩**：对每个元素值取 $\log_{e}(|x| + 1)$ 或 $\operatorname{log1p}(|x|)$。重尾分布（几个极大值支配均值）→ log 后接近正态，均值/方差变得有意义。**注意**：绝对值丢弃了符号信息——若正负号本身与标签相关（如"用户对某类目偏好为正 vs 为负"），需改用 $\operatorname{sign}(x) \cdot \log(1+|x|)$ 保留方向。
2. **聚合统计量**：
   - **长度**：$\operatorname{len}(X_{i})$——序列有几项
   - **均值**：$\frac{1}{L_{i}}\sum_{j} \log(1 + X_{i}[j])$——集中趋势
   - **标准差**：$\operatorname{std}(\{\log(1 + X_{i}[j])\})$——离散程度
   - **极值**：$\max$、$\min$ ——峰值信号
3. 每个聚合统计量独立做 MWU + rank-biserial $r$。

**注意**：元素之间无序——这是标量值的集合，不是向量，不应做位置敏感的聚合（如"第 k 个元素的均值"）。如需考虑分布形态差异，走 Ch6 的 MMI，或 Ch5.3 路径 A（MMD set kernel——忽略其有序部分，仅用于集合比较）。

#### 推演

**为什么先 log。** 重尾数据中，一个异常大的元素值（如 $10^{6}$）会使均值完全脱离大部分样本的尺度——99% 的样本的均值由 1% 的极端值决定。log 压缩将数量级差异转为线性差异：$10^{6} \to 13.8$，$10^{3} \to 6.9$——两个原本差千倍的值在 log 空间只差 2 倍。MWU 用的是秩而非原始值，因此 log 压缩**不改变秩序**——但聚合统计量（均值、标准差）的计算受益于 log 空间的对称性。

**与 Ch4 的区别。** Ch4 处理的是定长向量（坐标位置固定、不可对易），做整向量 L2/L1——因为每维是同一语义对象的固定坐标。Ch5.2 的元素是无序标量——本质上是一个浮点值袋子，与 Ch5.1 的 ID 袋子同构（只是元素类型不同），因此走聚合而非向量范数。

---

### Ch5.3 · 有序行为序列：padding + attention / MMD

#### 规格

**适用条件**：列值是有序行为序列（元素按时间排列），且同域中各列是同一事件流的不同属性（FINDINGS.md §2）。demo 中 45 列（`ch5_ordered_seqs`），分属 domain_a–d（a=9, b=14, c=12, d=10 列）。

**核心注意**：同一域的各列（如 `domain_a_seq_*` 的 9 列）**不是** 9 条独立序列——它们是同一条事件流的 9 个属性（如物品 ID、时间戳、行为类型各自一列）。分析时应对域整体操作，而非逐列独立检验。在本文的逐列框架中，"列"对 seq 域而言指整个域——决策树路由到 Ch5.3 时，分析单元是域，各属性列作为域的组成部分联合处理。

**两条路径**：

**路径 A — MMD set kernel（快筛，丢弃顺序）**

将每条序列视为无序集合（忽略时间顺序），用集合核 $k_{\text{set}}$ 计算两组序列的 MMD（见下方定义），置换检验给出 p 值。代价是丢失顺序信号；优势是无需 padding、无长度偏倚、计算 $O(N^{2})$，demo 上可行。

> **MMD 直觉**：从两组各抽两个样本，比较"组内有多像"与"跨组有多像"。若两组来自同一分布，组内相似度和跨组相似度应持平——MMD² ≈ 0；若标签与内容相关，组内相似度大于跨组相似度——MMD² > 0。
>
> 具体而言，$\widehat{\mathrm{MMD}}^{2}$ 的三项分别为：label=1 组内平均相似度 + label=2 组内平均相似度 − 2 × 跨组平均相似度。前两项度量"自己人和自己人多像"，第三项度量"自己人和对方多像"。两者相等则 MMD² ≈ 0。

**定义 5.3（MMD set kernel，Gretton et al. 2012）**：

$$
\widehat{\mathrm{MMD}}^{2} = \frac{1}{N_{+}^{2}}\sum_{i,j=1}^{N_{+}}k_{\text{set}}(X_{i}^{+}, X_{j}^{+}) + \frac{1}{N_{-}^{2}}\sum_{i,j=1}^{N_{-}}k_{\text{set}}(X_{i}^{-}, X_{j}^{-}) - \frac{2}{N_{+} N_{-}}\sum_{i=1}^{N_{+}}\sum_{j=1}^{N_{-}}k_{\text{set}}(X_{i}^{+}, X_{j}^{-})
$$

$$
k_{\text{set}}(X, Y) = \frac{1}{|X||Y|}\sum_{x \in X}\sum_{y \in Y} k_{\text{elem}}(x, y)
$$

$k_{\text{elem}}$ 用 Gaussian RBF。效应量为 $\widehat{\mathrm{MMD}}^{2}$ 本身；显著性用置换检验。

**多属性域的核构造**：同一域的列是不同类型（离散 ID + 连续时间戳 + 行为类型），需先为每条记录构造统一的元素表示再送入 $k_{\text{elem}}$。朴素做法是将各属性拼接为字符串（如 `"item_{id}_action_{type}"`) 然后用字符串核；若需保留连续属性，可用各属性的 RBF 核乘积作为元素核。

**demo 状态**：Ch5.3 的 MMD 快筛尚未执行（2026-07-14 待做），当前仅有方法论。

**参考实现**（可独立运行，逐块调试）：

```python
from scipy.spatial.distance import cdist
import numpy as np

def k_set(A, B, sigma=1.0):
    """两个一维 ndarray 的集合核——所有元素配对的 RBF 平均"""
    A = np.asarray(A).reshape(-1, 1)
    B = np.asarray(B).reshape(-1, 1)
    dist2 = cdist(A, B, metric='euclidean') ** 2
    return np.exp(-dist2 / (2 * sigma**2)).mean()

def mmd2(list_A, list_B, sigma=1.0):
    """MMD² = 组内平均相似 - 跨组平均相似"""
    nA, nB = len(list_A), len(list_B)
    # 组内 A-A
    aa = sum(k_set(list_A[i], list_A[j], sigma)
             for i in range(nA) for j in range(nA)) / (nA * nA)
    # 组内 B-B
    bb = sum(k_set(list_B[i], list_B[j], sigma)
             for i in range(nB) for j in range(nB)) / (nB * nB)
    # 组间 A-B
    ab = sum(k_set(list_A[i], list_B[j], sigma)
             for i in range(nA) for j in range(nB)) / (nA * nB)
    return aa + bb - 2 * ab

def mmd2_test(seqs_1, seqs_2, sigma=1.0, n_perm=5000):
    """置换检验：打乱标签 n_perm 次，真实 MMD² 排在多少分位"""
    all_seqs = list(seqs_1) + list(seqs_2)
    nA = len(seqs_1)
    mmd_true = mmd2(seqs_1, seqs_2, sigma)
    count = 0
    for _ in range(n_perm):
        idx = np.random.permutation(len(all_seqs))
        perm_A = [all_seqs[i] for i in idx[:nA]]
        perm_B = [all_seqs[i] for i in idx[nA:]]
        if mmd2(perm_A, perm_B, sigma) >= mmd_true:
            count += 1
    p = (count + 1) / (n_perm + 1)
    return mmd_true, p
```

使用：先用 `n_perm=1000` 跑通一个列验证逻辑，再扩展到全量。`sigma` 控制"多近算近"——值越大核越宽容，建议从数据中元素距离的中位数开始调。

**路径 B — padding + attention（保留顺序，建模导向）**

若有强先验认为近因（recency）携带信号（如最近几次行为比很久以前的行为更预测点击），不应丢弃顺序。步骤：
1. 所有序列截断/padding 到统一长度
2. 用 attention pooling（如 DIN——对候选物品相关的元素给更高权重）聚合
3. 聚合后标量走 MWU

此路径本质是序列建模的预处理，完整方法论见后续 Phase 3（序列建模专篇）。

**取舍建议**：EDA 阶段用路径 A（MMD）快筛——哪些域的序列整体与 label 有关；若 MMD 显著，下潜到路径 B 做逐元素 attention 权重分析——哪些位置/哪些元素在驱动信号。

#### 推演

**集合核丢弃顺序是隐患还是安全阀。** 取决于域。若该域记录的是用户兴趣标签（如浏览过的类目集合），顺序本来就不重要——集合核恰好匹配。若记录的是点击流（先搜 A、再点 B、最后买 C），顺序当然有信息——但近因（最后一次行为）强且廉价（last-N 即可），长程顺序（第 3 次 vs 第 57 次）弱且难提取（需要 Transformer 级别的模型 + 大量数据）。因此对于 demo 的 1000 行样本，集合核作为首轮筛选是务实的——避免为不确定的顺序信号付出长度偏倚的代价。

**padding 的长度偏倚。** 将所有序列 padding 到同一长度（如 max_len=2000），短序列被大量 0 填充。MMD 或 attention 会"看到"这些 0——短序列在核函数或内积中更接近彼此（因为都被大量相同值填充），而长序列的实际分布差异可能被稀释。集合核避免了这个问题——每个序列只用它**实际有的**元素参与计算。

---

## Ch6 · 混合互信息 MMI：一条备用通道

### 规格

**适用场景**：当上述分类型路径无法覆盖时——例如需要同时考虑"连续值 × 离散标签 × 序列长度"的联合信息时——混合互信息（Mixed Mutual Information, MMI）提供一条绕过分布假设的通道。

**定义 6.1（互信息）** 对两个随机变量 $X$（特征）和 $Y$（标签），互信息 $I(X; Y)$ 衡量"知道 $X$ 后对 $Y$ 的不确定性的减少量"：

$$
I(X; Y) = H(Y) - H(Y \mid X) = \sum_{x,y} p(x,y) \log\frac{p(x,y)}{p(x)p(y)}
$$

$I(X;Y) \ge 0$，$I(X;Y)=0$ 当且仅当 $X$ 与 $Y$ 独立。与相关性系数不同，互信息捕获**任意形式的依赖**——线性、非线性、函数依赖——不做任何分布假设。

**定义 6.2（混合类型下的互信息估计）** KSG (Kraskov-Stögbauer-Grassberger 2004) 估计器用 $k$-近邻距离估计连续变量的熵，不需要离散化、不假设分布形式。Doquire & Verleysen (KDIR 2011) 的思路是将连续和离散特征**分开处理**——对连续特征用 KSG + 贪心前向搜索排序，对离散特征用经典直方图互信息——然后通过 wrapper（包装器，以分类器准确率作为特征子集的评估准则）决定两类特征的混合比例。他们没有给出统一混合变量的 KSG 估计器（KSG 需要距离，离散变量的大量重复值导致最近邻歧义）。

真正将 KSG 扩展到**同一估计器中同时处理连续与离散变量**的，是后续工作 Gao et al. (NeurIPS 2017, *"Estimating Mutual Information for Discrete-Continuous Mixtures"*)，在统一的 $k$-近邻框架内对离散部分用概率质量、连续部分用密度，给出混合互信息的无偏估计。

对本场景：亦可直接对连续特征 $\{X_{i}\}$ 和离散标签 $Y$ 用 `sklearn.feature_selection.mutual_info_classif`（基于 KSG 的连续版，标签天然离散）——已实现且免去方法论细节。

**效应量**：互信息 $I(X;Y)$ 本身即为效应量（单位：nat 或 bit），可直接跨特征比较——$I$ 越大的特征越重要。

> **Python 实现**：`pycit` 库的 `mixed_mi()`；或 `sklearn.feature_selection.mutual_info_classif`（仅连续，需先拆分离散变量）。

### 推演

**MMI 在方法体系中的位置**——它是一把"万能钥匙"，代价是解释性弱。$I(X;Y)=0.3$ nat 能告诉你特征 $X$ 与标签有中等关联，但不能告诉你"正例的 $X$ 偏高还是偏低"。因此在实际工作流中，MMI 最适合做**首轮筛选**——对所有列算 $I$，按值排序，选 Top-K 显著列，然后对每列走专用路径（Ch1-Ch5）做可解释的效应量分析。

**与 rank-biserial $r$ 的关系**。当 $X$ 为连续、$Y$ 为二值时，$r \approx 2\mathrm{AUC} - 1$ 保证了秩一致性，使 $|r|$ 大时 $I$ 通常也大（大致同向），但两者并非严格单调——两个具有相同 $|r|$ 的特征可因条件分布形状不同而有不同的 $I$。MWU 的优势是有方向（$\pm$）、有清晰量级解释；MMI 的优势是不限数据类型和关系形式。两者互补而非替代。

---

## Ch7 · 多重检验校正：从 $p$ 值到可信结论

### 规格

**问题**：若对 142 列各自独立做检验（每列还有可能多条路径），在 $\alpha=0.05$ 下，**即使所有列都与标签完全无关**，期望有 $142 \times 0.05 \approx 7$ 列被判别为"显著"——全是假阳性。

**定义 7.1（Bonferroni 校正）** 将显著性阈值除以检验次数 $m$：$\alpha_{\text{adj}} = \alpha / m$。等价地，将每个 $p$ 值乘以 $m$（截断到 1）：$p_{\text{adj}} = \min(m \cdot p, 1)$。控制 **Family-Wise Error Rate（FWER）**——出现至少一个假阳性的概率 $\le \alpha$。

Bonferroni 是最保守的校正（严格，假阴性率高），适用于"一个假阳性都不能忍"的场景。

**定义 7.2（Benjamini-Hochberg FDR）** 控制假发现率（False Discovery Rate）——在被判为显著的列中，假阳性的**比例**不超过 $\alpha$（如 5%）。步骤：

1. 将所有 $m$ 个 $p$ 值从小到大排序：$p_{(1)} \le p_{(2)} \le \dots \le p_{(m)}$；
2. 找最大的 $k$ 使 $p_{(k)} \le \frac{k}{m}\alpha$；
3. 前 $k$ 个检验判为显著。

**选择建议**：探索性分析（"哪些特征可能有信号"）→ BH-FDR，宽松、适合筛选候选。确认性分析（"这 3 个关键特征是否真的相关"）→ Bonferroni，严格。**demo EDA 场景用 BH-FDR。**

### 推演

**为什么不能"只报 $p$ 值不校正"。** 多重检验问题不是方法瑕疵而是逻辑必然。每多做一次检验，就是在多掷一次骰子。不校正 ≈ 不做任何检验（反正总有假阳性出现）。校正的意义在于：把假阳性率控制在透明约定的范围内。

**校正与效应量的配合。** BH-FDR 可能让一些大的 $p$ 值"过关"（只要排前面的 $p$ 足够小）。此时效应量起二次筛选作用——一个列即使经 BH-FDR 校正后 $p_{\text{adj}} < 0.05$，若效应量 $|r| < 0.1$（微小），实质上也未必值得建模关注。最终报告格式：

| 列 | 路径 | 原始 $p$ | 校正后 $p_{\text{BH}}$ | 效应量 | 判定 |
|---|---|---|---|---|---|
| `user_int_feats_49` | Ch2 Fisher | 0.0003 | 0.008 | $\tilde{V}=0.21$ | **显著+中小效应** |
| `user_dense_feats_62` | Ch1 MWU | 0.04 | 0.28 | $r=0.05$ | 不显著（好过校正阈值） |

---

## 实战工作流（E2E）

对 demo_1000 的 142 列（排除主键和时间戳），建议执行顺序：

1. **列分类**：运行 `_classify_cols.py` 生成 `column_lists.py`，按需导入各 list：`*_int_feats_*` 标量 → [Ch2](#ch21--标量离散低基数k-le-10fisher-exact--cramérs-v)，`*_dense_feats_*` 定长数组 → [Ch4](#ch4--定长稠密向量逐维标准化l2l1mwu)，变长 int → [Ch5.1](#ch51--变长-int-集合explode逐值-fisher-富集)，变长 float 重尾 → [Ch5.2](#ch52--变长-float-重尾序列log--pooling--mwu)，`*_seq_*` 有序序列 → [Ch5.3](#ch53--有序行为序列padding--attention--mmd)，缺失 > 0 → [Ch3](#ch3--缺失作为信号两阶段检验)。
2. **逐列检验**：按 Ch2–Ch5 的方法对每列的每条路径独立计算 $p$ 值与效应量。高基数离散列（nunique > 10）先合并稀有种族（label=2 中出现 ≤ 2 次的值 → "other"）再做 Chi²。记录到一个统一的结果表。
3. **多重检验校正**：汇总所有 $p$ 值（来自不同章的检验），统一做 BH-FDR 校正（[Ch7](#ch7--多重检验校正从-p-值到可信结论)）。
4. **排序与解读**：按校正后 $p$ 值升序排列，关注 $p_{\text{BH}} < 0.05$ 且效应量不低于"小"阈值的列。效应量大小、方向（正例偏高还是偏低）、以及缺失模式，合并为每列的一句话结论。
5. **报告**：Top-K 报表 + 全部结果存为 `.csv` 供后续建模决策（特征选择、缺失处理策略）使用。

---

## 已知局限

Ch1–Ch5 都是单变量检验——每列独立与 label 比，不检测特征之间的交互效应。两个特征各自与 label 的边际相关性都弱（单维不显著），但它们的**组合**（如 $X_{i}$ 高且 $X_{j}$ 低）可能强烈关联 label。FM 二阶交叉项、树模型的天然交互、DeepFM/DCN 的显式交叉层正是为了补这个缺口——这些在后续 Phase 2（经典 CTR 结构）中覆盖。本方法论文档的定位是**第一道单维筛子**，而非最终特征集。

## 引用

- Bergsma, W. (2013). A bias-correction for Cramér's V and Tschuprow's T. *Journal of the Korean Statistical Society*, 42(3), 323–328. [DOI: 10.1016/j.jkss.2012.10.002](https://doi.org/10.1016/j.jkss.2012.10.002)
- Plancade, S., Berland, M., Blein-Nicolas, M., Langella, O., Bassignani, A., & Juste, C. (2022). A combined test for feature selection on sparse metaproteomics data — an alternative to missing value imputation. *PeerJ*, 10, e13525. [DOI: 10.7717/peerj.13525](https://doi.org/10.7717/peerj.13525)
- Gretton, A., Borgwardt, K. M., Rasch, M. J., Schölkopf, B., & Smola, A. (2012). A kernel two-sample test. *Journal of Machine Learning Research*, 13, 723–773.
- Doquire, G. & Verleysen, M. (2011). An hybrid approach to feature selection for mixed categorical and continuous data. *KDIR 2011*, 386–393. [DOI: 10.5220/0003634903860393](https://doi.org/10.5220/0003634903860393)
- Gao, W., Kannan, S., Oh, S., & Viswanath, P. (2017). Estimating mutual information for discrete-continuous mixtures. *NeurIPS 2017*.
- Cohen, J. (1988). *Statistical Power Analysis for the Behavioral Sciences* (2nd ed.). Lawrence Erlbaum.
- Little, R. J. A. & Rubin, D. B. (2002). *Statistical Analysis with Missing Data* (2nd ed.). Wiley.
- Agresti, A. (2007). *An Introduction to Categorical Data Analysis* (2nd ed.). Wiley.
- Kraskov, A., Stögbauer, H., & Grassberger, P. (2004). Estimating mutual information. *Physical Review E*, 69(6), 066138.
- Willson, V. L. (1976). Critical values of the rank-biserial correlation coefficient. *Educational and Psychological Measurement*, 36(2), 297–300.
- Cochran, W. G. (1954). Some methods for strengthening the common $\chi^{2}$ tests. *Biometrics*, 10(4), 417–451.
- Hodges, J. L. & Lehmann, E. L. (1956). The efficiency of some nonparametric competitors of the t-test. *Annals of Mathematical Statistics*, 27(2), 324–335.
- Freeman, G. H. & Halton, J. H. (1951). Note on an exact treatment of contingency, goodness of fit and other problems of significance. *Biometrika*, 38(1/2), 141–149.
- Chinn, S. (2000). A simple method for converting an odds ratio to effect size for use in meta-analysis. *Statistics in Medicine*, 19(22), 3127–3131.
