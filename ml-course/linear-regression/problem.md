# 期末实验：线性回归

对应课程期末考核里传统机器学习部分的第一个算法。提交形式是一份 Jupyter notebook。

依赖 NumPy、scikit-learn、matplotlib。梯度用手写公式，不用 PyTorch，也不用自动求导。scikit-learn 只用于对照。

```bash
python3 answer.py        # 答案模版，打印 ok，并写出 figures/
python3 regression.py    # 留空文件填完后也应打印 ok
```

正式提交用 [`linear_regression.ipynb`](linear_regression.ipynb)。

## 三个文件

| 文件 | 做什么 |
| --- | --- |
| `problem.md` | 题目。 |
| [`answer.py`](answer.py) | 答案模版。完整可运行的实现。 |
| [`regression.py`](regression.py) | 留空的代码。把标了 `NotImplementedError` 的函数和类填上。 |

两个 Python 文件的接口一致。在编辑器里对它们做 diff，差的就是要写的函数体。不要改 `regression.py` 的函数签名和文末 `_self_check`。

## 要做的内容

线性回归要写两种拟合方法：

1. 带截距的最小二乘解析解。
2. 均方误差上的批量梯度下降。

损失用均方误差。解析解没有迭代，不必画损失曲线。梯度下降要把每一步的训练损失记进 `loss_history`，并画出损失随迭代下降的曲线。

再画一张测试集对比图：自己的实现和 sklearn 的 `LinearRegression` 放在一起，比较测试集 MSE 和 R²。

## 数据和划分

用固定随机种子生成数据，再按同一方案划分。对照 sklearn 时，必须用同一份训练集和测试集。

| 实验 | 数据 | 划分 |
| --- | --- | --- |
| 线性回归 | `make_regression(n_samples=240, n_features=4, noise=12.0, random_state=0)` | `test_size=0.25`, `random_state=0` |

标准化只在训练集上估计均值和标准差，再变换训练集和测试集。标准差为 0 的列，变换后保持为 0。线性回归在标准化后的特征上训练。

## 要实现的接口

- `standardize_train_test`
- `mean_squared_error`、`r2_score`
- `LinearRegressionClosedForm.fit` / `predict`
- `LinearRegressionGD.fit` / `predict`
- `plot_loss_curve`、`plot_metric_bars`

解析解用带截距的最小二乘。梯度下降从全零参数开始，每一步用当前训练集损失对手写梯度做一次更新。

线性回归梯度下降的默认设置是 `lr=0.1`、`epochs=400`。均方误差

```text
L(w) = mean((Xw - y)^2)
```

对参数的梯度是

```text
dL/dw = (2 / n) X^T (Xw - y)
```

其中 `X` 已经拼上全 1 的截距列。

## 和 sklearn 对照

解析解和梯度下降都对照 `LinearRegression`，用相同数据和相同划分。差异可以从这些方面写：优化目标是否完全相同、求解器是闭式解还是迭代法、迭代是否已经收敛、标准化和截距的处理是否一致。数值接近只说明实现大体正确，不能代替这段分析。

## 自测

文末自测检查：

- 标准化只用训练集统计量
- 解析解与 `LinearRegression` 的预测一致
- 线性回归梯度下降的训练损失下降，测试 R² 接近解析解
- 两张图能写到指定路径
