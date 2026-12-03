# 设计取舍与技术债

## 0. 目标与非目标

**目标**：把"跑一次序列分类实验"变成"往排行榜里加一行"。本阶段只做两件事：矩阵能跑、榜能看。
**非目标**：SOTA、预训练模型、分布式、超参搜索、多用户。

```
bench/data.py ──► bench/evaluate.py ──► bench/store.py ──► bench.db
                        │                                      │
                        └── bench/models.py                    ▼
                                                    bench/web.py ──► 浏览器
```

## 1. 数据

**为什么合成 + 真实各一份**：只跑合成会被问"真实数据呢"；只跑真实会被问"合成上你赢在哪"。两份放在同一张榜上，合成与真实的落差本身就是结论。

**合成启动子**：`TTGACA`（-35）与 `TATAAT`（-10）随机位置、间隔 15–19 bp，长度 140–240 bp。负样本一半是纯背景，一半带一个"改了两处碱基"的 decoy motif。

- 一开始的版本负样本带**完整**单 motif，线性模型在 5 折上明显过拟合：训练折几乎满分，留出折掉到 0.7 出头。"只有一个 motif"和"两个 motif"的差别只体现在 k-mer 计数的一倍上，340 维特征在 320 个训练样本上很容易记住噪声。
- 改成 2 处替换的 decoy 后，正样本的精确 motif 4-mer 在负样本里基本被破坏，线性模型升到 0.867（见 README 表格与 `--matrix`）—— 任务仍然不平凡（decoy 保留了部分 4-mer），但信号是"精确 motif"，标签定义清楚。
- 背景用 AT 富集分布（A/T 0.31，C/G 0.19），刻意贴近 motif 自身的碱基组成，避免模型靠 GC 含量走捷径。
- **scrub**：AT 富集背景下按 0.31^6 ≈ 8.9e-4 每个位点估算，200 bp 里至少出现一次 `TATAAT` 的概率约 16%，会把负样本变成事实正样本。生成器在插入 motif 之外反复查找并改写意外命中，保证"标签 = 两个精确 motif 是否都在"。代价是背景分布被轻微改动，这一点写进技术债。

**真实剪接**：UCI #69（Splice junction gene sequences，序列取自 GenBank 64.1，3190 条 60 bp 窗口，EI 767 / IE 768 / N 1655）。加载链路是固定的三步：只保留纯 ACGT（含 IUPAC 歧义码的 15 条丢掉）→ 3190 变 3175；全局去重（60 bp 窗口互相重叠，重复序列跨折会泄漏）→ 3175 变 2990；固定 seed 只打乱行序，不改集合。**默认就用全部 2990 条**（1344 正 / 1646 负，正类占比 0.4495），不重新配平。

上一版是 200 条分层子集（50 EI + 50 IE + 100 N）。保留这条路径做样本量消融：`--splice-n N` 走 N//4 EI + N//4 IE + 剩余 N，两个版本的正负比不同，跨版本比 AUPRC 要注意基线（0.5 vs 0.4495）。

## 2. 模型

| | kmer_logreg | numpy_cnn |
|---|---|---|
| 输入 | 340 维计数 | one-hot 4 × L |
| 结构 | 线性 | conv(8×4×8) → ReLU → global max-pool → linear(8→1) |
| 参数量 | 341 | 273 |
| 训练 | L2 逻辑回归（sklearn lbfgs；回退 numpy 牛顿法） | 手写反向 + Adam，300 步 × batch 32 |

**为什么不用 PyTorch**：273 个参数、400 条序列，框架只会增加安装成本和"讲不清"的部分。反向传播手写一遍，面试时能逐项讲梯度怎么来（`_loss_grads` 有有限差分测试）。

**为什么 CNN 用 mini-batch 而不是全量**：全量梯度 40 步只有 40 次更新，早期版本在 promoter 上几乎停在随机水平；同样算力下 300 步 × 32 样本收敛好得多，单折约 1 s。

**为什么 k-mer 用计数不用 0/1**：计数是更常见的基线表示；代价是长度会进入特征（长度与标签无关，相当于噪声）。调试时 binary 表示在 splice 上略好，但没有纳入正式矩阵，所以这里不作为结论，也不写数字。

## 3. 评测

- **分层 5 折**：自己实现（`assign_folds`），每类轮流发牌，保证每折类别比例一致；不依赖 sklearn 的 splitter，测试可以直接断言"每折 20 条、10 正 10 负"。
- **3 个 seed**：只改折划分和模型初始化，数据生成 seed 固定为 0。这样 seed 之间的差异 = 划分/初始化方差，不混入"换了一批合成数据"。
- **pooled out-of-fold**：每条样本恰好被一个没见过它的模型打分一次，再整体算 AUROC/AUPRC。比"每折算完取平均"更稳，也让混淆矩阵有意义（400 条 / 2990 条全用上）。每折 AUROC 单独存 `folds` 表，用于看方差。
- **跨 seed 汇总**：3 个 seed 的 AUROC/AUPRC 汇总成 `mean ± 1.96·sd/√n`（样本标准差），存 `summaries` 表。n=3 时精确 t 分位是 4.303，所以这个区间比 t 区间窄，用途是"看换 seed 抖多少"，不是总体精度；这一点在 README 里也写了，不藏。
- **AUPRC 定义**：average precision（阶梯求和，同 sklearn 的 `average_precision_score`），不是梯形面积；实现按不同分数分组处理 tie，有 sklearn 对拍测试。
- **长度分桶**：边界 160 / 200 bp。promoter 长度 140–240，三桶都有样本；splice 全是 60 bp，只有 `<=160` 一桶 —— 这不是 bug，是数据本身的性质，UI 上照实显示一根柱子。

## 4. 存储

```sql
runs(id, model, dataset, seed, auroc, auprc, n_params, seconds, cmd, created_at)
folds(run_id, fold, auroc)
buckets(run_id, bucket, auroc, n)      -- 额外：详情页的画图数据
confusions(run_id, tp, fp, tn, fn)     -- 额外：详情页的混淆矩阵
summaries(model, dataset, n_seeds, auroc_mean, auroc_sd, auroc_ci95,
          auprc_mean, auprc_sd, auprc_ci95, n_params, n_samples, created_at)
```

- `(model, dataset, seed)` 唯一索引 + 先删后插：矩阵可以反复跑，不会堆重复行，旧的 folds/buckets 走外键级联删除。`summaries` 用 `(model, dataset)` 做主键，重算即覆盖。
- `cmd` 存这一行的复现命令，README 里的数字可以逐条追溯到命令；消融行会把 `--splice-n` 一起写进去。
- `seconds` 是这个 run 的 5 折总训练+预测时间，不是整条矩阵的时间。
- 额外三张表是为了详情页和汇总表，没有动 brief 规定的列。
- `summaries` 可以从 `runs` 重算（`Store.recompute_summaries()`），所以库里不会出现"汇总和明细对不上"的状态；`n_samples` 不在 runs schema 里，重算时沿用已存的值。

## 5. Web

FastAPI 两个只读接口 + 原生 JS，无构建步骤、无 CDN。表格按 AUROC 降序；点行拉 `/api/runs/{id}`，画 5 折条形、长度分桶柱状图（canvas）、混淆矩阵。数据集类型用徽标区分合成/真实，鼠标悬停显示 source。

## 6. 被否掉的方案

| 方案 | 否掉的原因 |
|---|---|
| 单个 train/test split | 全量真实集下测试集 598 条，5 折 AUROC 实测仍能 0.70→0.77（seed 0，CNN）；合成集 400 条时折间能从 0.61 跳到 1.00。单次划分的榜单没有可比性 |
| 用 sklearn MLP / PyTorch | 参数量和依赖都变大，讲不清"为什么是这几个数" |
| 位置敏感的 k-mer（k-mer × 位置） | 维度爆炸（340 × 200），400 条样本直接过拟合 |
| 直接上 ESM | 权重要联网下载（>50 MB），与本阶段离线约束冲突；留作下一阶段 |
| Web 用前端框架 | 12 行数据 + 两个接口，原生 JS 足够，少一个构建链 |

## 7. 已知技术债

1. **超参在同一数据上调过**：CNN 的 steps/batch/lr 是在 promoter 的 fold 0 上试出来的，之后又在 promoter 上报告，存在轻微乐观偏差。要严谨应该划一个 dev 集。
2. **CNN 没有正则化组件**：无 dropout、无 batchnorm、无 early stopping；全量 splice 上三个 seed 0.729–0.758（跨度 0.029），区间 ±0.018 仍是线性的 3 倍多（±0.006），方差没消掉。
3. **CNN 丢位置**：全局最大池把"哪个位置"抹掉了；真实剪接的 GT/AG 在固定偏移，这是它在真实数据上不占优的结构性原因，不是调参能解决的。
4. **只有 3 个 seed**：区间用 1.96 的正态近似算，n=3 时 t 分位是 4.303，所以区间偏窄；bootstrap 与 ≥10 seed 的稳定性都没做。
5. **splice 长度单一**：60 bp 固定窗口，长度分桶在真实数据上退化成一桶。
6. **scrub 改动背景分布**：为消除意外 motif，生成器会改写个别碱基，背景组成与理论分布有微小偏差，未量化。
7. **数据集类型不落库**：`runs` 只有 dataset 名，kind 在读取时按原始文件是否存在推导；文件缺失会导致历史 run 显示成"合成(降级)"。
8. **SQLite 无迁移**：schema 变了只能手动处理旧库。
9. **Web 无鉴权/无分页**：定位是本机演示，不面向部署。
10. **耗时只在当前机器测过**：Windows + Python 3.14.2；3.11 上没跑过（代码只用了 3.11 已有的语法）。

## 8. 数字怎么来的

```bash
python -m bench.run --matrix    # 先清库，再写 12 行 + 4 行 summaries；stdout 打印每行 AUROC/AUPRC/耗时/run id
python -m bench.plots           # 从 SQLite 重画 assets/model_compare.png 与 seed_variance.png
python -m bench.run --show      # 从 SQLite 重新读，按 AUROC 排序，附 mean ± CI
python -m pytest -q             # 69 个用例
```

全量数据实测：程序内 41.7 s，墙钟 46.7 s（12 个 run × 5 折）。矩阵里每个 run 的 `seconds` 是 5 折合计，所以 12 行相加（约 35 s）不等于矩阵总时间（还包含数据加载、汇总与写库）。同样的 12 行再跑一次到新库，AUROC/AUPRC 逐位相同。

## 9. 面试怎么讲（3 分钟版）

1. **问题**：序列分类实验通常是一次性的脚本，换个模型就要重跑、数字对不上。这里把它做成"实验 = 一行记录"的排行榜。
2. **两个模型**：k-mer 计数 + 逻辑回归是必须有的基线；CNN 只有 273 个参数，反向传播手写，专门为了能讲清楚每一层在干什么。
3. **评测**：分层 5 折、3 个 seed、pooled out-of-fold，折级数字也存下来——因为小数据下方差比均值更有信息量。
4. **结果**：合成集 CNN 0.966 ± 0.035 > 线性 0.867 ± 0.018；真实集 0.748 ± 0.006 vs 0.739 ± 0.018，差 0.008、区间重叠。上一版 200 条子集里"CNN 反低 0.042、seed 0.570–0.708"的翻转，用 `--splice-n 200` 复现后确认是方差：样本加到 2990，两个模型都涨（+0.064 / +0.098），seed 跨度从 0.138 收到 0.029。讲点不是"CNN 不行"，而是"小样本下把噪声当结构"。
5. **下一步**：接 ESM 的冻结 embedding，接口不变，只多一个模型类；同时把"预训练"标出来，避免和小模型混在一起排名。
