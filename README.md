#广告推荐数据 EDA 分析

##项目简介
本项目是一个针对广告推荐/点击率（CTR）预估数据的探索性数据分析（EDA）工具。该工具能够自动分析包含用户特征、物品特征、行为序列特征和稠密向量特征的综合数据集，生成详细的统计分析报告和可视化图表。
##主要功能
###1. 样本维度分析
· 正负样本比例计算
· 时间戳跨度分析
###2. 特征维度分析
· 特征自动分类（整型特征、稠密特征、序列特征）
· 稀疏特征基数统计
· 序列特征长度分布分析
· 缺失值检测与统计
###3. 可视化分析
· 正负样本比例
· label_time与timestamp时间趋势图
· 特征种类韦恩图
· 特征缺失率条形图
· 特征基数条形图
· 序列特征长度分布箱线图
##依赖环境
###Python版本要求
· Python 3.7+
###必需库
`pandas,numpy,matplotlib,matplotlib-venn`

##快速开始

###1. 准备数据
下载eda.py和demo_1000.parquet，并放在同一路径下
###2. 运行程序
`python eda.py`
###3. 查看结果
· 可视化图表：保存为 eda\_analysis\_results.png及seq\_lengths.png
· CSV统计文件：sequence\_features\_stats.csv , missing\_stats.csv,cardinalities.csv
##输出文件说明
|文件名 |说明|
|---|---|
|eda\_analysis\_results.png |  包含6个子图的综合分析图表 |
|seq\_lengths.png | 序列特征长度分布箱线图 |
|sequence\_features\_stats.csv | 序列特征的详细统计信息|
|missing\_stats.csv |特征缺失率统计|
|cardinalities.csv |稀疏特征基数统计|
注：在sample\_output.zip文件中包含了样例的输出
##贡献指南
####欢迎提交Issue和Pull Request来改进本项目：
· Fork 本仓库
· 创建您的特性分支 (git checkout -b feature/AmazingFeature)
· 提交您的更改 (git commit -m 'Add some AmazingFeature')
· 推送到分支 (git push origin feature/AmazingFeature)
· 开启一个Pull Request
##许可证
本项目采用 MIT 许可证 - 详见 LICENSE 文件
##联系方式
####如有问题或建议，请通过以下方式联系：
· 提交 Issue: \[GitHub Issues]
· 邮件: \[13524143907@163.com]