# data/

## raw/splice.data —— 真实数据（原始文件，3190 条）

| 项 | 内容 |
|---|---|
| 数据集 | UCI Machine Learning Repository, dataset #69: Molecular Biology (Splice-junction Gene Sequences) |
| 原始来源 | 序列取自 GenBank 64.1，由 G. Towell、M. Noordewier、J. Shavlik 整理 |
| 规模 | 3190 条：EI 767 / IE 768 / N 1655 |
| 每条是什么 | 以候选剪接位点为中心的 60 nt 窗口 |
| 字符集 | A/C/G/T 以及 IUPAC 歧义码（D/S/R 等）；含歧义码的记录被丢掉（3190 → 3175） |

不要手工改这个文件：CI 会断言它能加载成 2990 条真实样本。

## splice_uci_full.csv —— 本项目实际喂给模型的数据

由 `python -m bench.data --export-splice` 生成（seed 0），是 `load_splice()` 的默认输出：

| 类 | 条数 | 标签 |
|---|---|---|
| EI | 674 | 1 |
| IE | 670 | 1 |
| N | 1646 | 0 |
| 合计 | **2990** | 正类占比 0.4495 |

生成规则（顺序固定，可复现）：

1. 只保留纯 ACGT 的记录：3190 → 3175；
2. 全局去重（60 bp 窗口会重叠，重复序列跨折会泄漏）：3175 → 2990；
3. 每类按记录名排序后拼接，再用固定 seed 打乱行序（seed 只影响顺序，不影响集合）。

列为 `label, uci_class, sequence`。正负比 **不重新配平**，保持原始文件的 1344 : 1646。

需要小样本做消融时用 `--splice-n N`（N//4 条 EI + N//4 条 IE + 剩余 N，1:1），例如 `python -m bench.run --one --model cnn --dataset splice --seed 0 --splice-n 200`。

## promoter —— 不落盘

合成启动子由 `bench.data.synthesize_promoters()` 现场生成（seed=0，400 条），所有输出都标 `kind="synthetic"`，不会冒充实测数据。
