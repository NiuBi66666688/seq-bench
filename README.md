# seq-bench

[![ci](https://github.com/NiuBi66666688/seq-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/NiuBi66666688/seq-bench/actions/workflows/ci.yml)

序列分类的离线评测台。一次实验在 SQLite 里占一行，加一个模型只加一行，不用重跑别人的结果。

![对比](assets/model_compare.png)

![seed 波动](assets/seed_variance.png)

## 跑出来的结果

| 数据集 | k-mer + 线性 | 1D-CNN |
|---|---|---|
| 合成 promoter（400） | 0.8668 ± 0.018 | **0.9658 ± 0.035** |
| 真实 splice（2,990） | **0.7476 ± 0.0055** | 0.7393 ± 0.0179 |

区间是 3 个 seed 的波动范围，误差棒画在左图。

合成数据上 CNN 领先 0.099；换成真实的 UCI 剪接位点数据后，两者差 0.008，区间重叠——**这个任务上线性模型就够了**。

中间有过一次反复：只取 200 条子集时，CNN 反而低 0.042，seed 之间从 0.570 跳到 0.708。用同一套代码重跑到 2,990 条后确认那是小样本方差，不是结构差异。两个规模的结果都在仓库里，可以对照着看。

## 怎么跑

```bash
pip install -r requirements.txt
pip install -e .                 # optional: makes `import seqbench` work from any directory
python -m bench.run --matrix     # 2 模型 × 2 数据集 × 3 seed × 5 折，约 35 秒（纯 NumPy 回退约 105 秒）
python -m bench.plots            # 从 SQLite 重画两张图
python -m bench.web              # 浏览器看榜
python -m pytest -q              # 81 个用例
```

全程 CPU，不下载数据（UCI 原始文件随仓库带）。

## 用什么做的

Python 3.11 / numpy（CNN 手写前向反向，273 参数）/ scikit-learn（缺了自动退 numpy 牛顿法）/ SQLite / FastAPI + 原生 JS。

AUROC 用 5 折拼起来的 out-of-fold 预测算，每条序列只被没训过它的模型打一次分；每折结果单独存表，可以复查。

## 加一个模型

在 `bench/models.py` 里实现 `fit` / `predict_proba`，注册到表里，重跑 `--matrix`。旧的实验结果不会被覆盖。

不想动 `bench/` 的话，用下一节的方法：注册表对 CLI 一样可见，名字直接传给 `--models`。

## 接入你自己的模型

`pip install -e .` 之后，`import seqbench` 就是全部门面：`bench/` 还是原来的实现，`seqbench/` 是给第三方的注册表加 `run_matrix`。把下面这段存成 `my_model.py`：

```python
import seqbench
from bench.models import KmerLogReg

state = {}
def fit(X, y):        state["m"] = KmerLogReg(k_min=1, k_max=3).fit(X, y)
def predict_proba(X): return state["m"].predict_proba(X)
seqbench.register_model("kmer3_mine", fit, predict_proba, n_params=85)

if __name__ == "__main__":
    print(seqbench.run_matrix(models=["kmer3_mine"], datasets=["promoter"]))
```

```bash
python my_model.py
```

一条命令换成 CLI（`--import` 先加载你的模块，`--models` 再按名字点单）：

```bash
python -m bench.run --matrix --models kmer_logreg,kmer3_mine --import my_model
```

这段跑出来是 promoter 上 3 seed × 5 折 **0.7338 ± 0.0089**，约 3 秒；`k_max=4` 就是上面表里的 0.8668，这里留小模型是为了没装 scikit-learn 的机器也能几秒跑完。

两个函数就够了：

| 你写 | 拿到 | 交回 |
|---|---|---|
| `fit(X, y)` | `X` 是 `list[str]` 序列，`y` 是 0/1 的 numpy 数组 | 返回带 `predict_proba` 的已训练对象，或 `None` |
| `predict_proba(X)` | 同上 `list[str]` | 每条序列一个 `P(y=1)`；sklearn 的 `(n, 2)` 输出也认 |
| `n_params=` | — | 可选；不填就取 `fit` 返回对象的 `n_params`，再没有就记 0 |

每一折都会新建适配器、重新调一次 `fit`，所以状态放闭包时要整体覆盖，别累积。数据集也是同一个注册表：

```python
seqbench.register_dataset("my_seqs", lambda seed=0: (seqs, labels), kind="synthetic")
```

`list_models()` / `list_datasets()` 返回的就是 CLI `--help` 里印的名单；三方包还可以在自己的 `pyproject.toml` 里声明入口点，装完自动出现，不用 `--import`：

```toml
[project.entry-points."seqbench.models"]
my_models = "my_pkg.models"
```

`--matrix` 默认先清库再跑；只想加行不想动别人的结果，加 `--no-clear`，或者直接调 `run_matrix(..., clear=False)`（API 默认不清库）。最小可运行样例是 `examples/custom_model.py`：字符频率 + 逻辑回归，2 数据集 × 3 seed，矩阵本身 0.1 秒。

## 局限

- 自带两组数据、只有二分类（第三方可以注册更多数据集）
- CNN 是手写的教学实现，没和 PyTorch 版比过速度
- ESM / DNABERT 这类预训练模型还没接（权重需联网）
- 3 个 seed 只能估波动，不能当置信区间用
