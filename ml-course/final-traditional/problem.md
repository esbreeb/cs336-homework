# 期末实验：传统机器学习

对应课程期末考核里的传统机器学习部分，占 20%。提交形式是 Jupyter notebook，每个算法一份。最后一节课可能安排展示，展示范围待定。

这一份把同一要求收成讲座作业的三份文件：题目、答案模版、留空代码。正式提交时，把每个算法的实现、图和对比分析放进各自的 notebook。

深度学习部分同样占 20%，截图只写了「按照刘全老师要求」，具体题目不在这里。

依赖 NumPy、scikit-learn、matplotlib。梯度一律手写，不用 PyTorch，也不用自动求导。scikit-learn 只用于对照。

```bash
python3 answer.py        # 答案模版，打印 ok，并写出 figures/
python3 algorithms.py    # 留空文件填完后也应打印 ok
```

## 三个文件

| 文件 | 做什么 |
| --- | --- |
| `problem.md` | 题目。 |
| [`answer.py`](answer.py) | 答案模版。完整可运行的实现。 |
| [`algorithms.py`](algorithms.py) | 留空的代码。把标了 `NotImplementedError` 的函数和类填上。 |

两个 Python 文件的接口一致。在编辑器里对它们做 diff，差的就是要写的函数体。不要改 `algorithms.py` 的函数签名和文末 `_self_check`。

## 要做的算法

动手实现下面三个算法：

1. 线性回归：解析解和梯度下降两种方法都要写。
2. 逻辑斯蒂回归：梯度下降。
3. GBDT、SVM 选择一个实现。本目录的留空代码和自测按线性 SVM 来写。若改做 GBDT，线性回归和逻辑斯蒂回归仍要交，SVM 的自测不再适用。

线性回归的损失用均方误差。逻辑斯蒂回归的损失用二分类交叉熵。SVM 用合页损失加 L2 间隔项，标签取 `+1` 和 `-1`。

## 数据和划分

三个实验都用固定随机种子生成数据，再按同一方案划分。对照 sklearn 时，必须用同一份训练集和测试集。

| 实验 | 数据 | 划分 |
| --- | --- | --- |
| 线性回归 | `make_regression(n_samples=240, n_features=4, noise=12.0, random_state=0)` | `test_size=0.25`, `random_state=0` |
| 逻辑斯蒂回归 | `make_classification(n_samples=360, n_features=6, n_informative=4, n_redundant=1, random_state=1)` | `test_size=0.25`, `random_state=1`, `stratify=y` |
| 线性 SVM | `make_classification(n_samples=360, n_features=6, n_informative=4, n_redundant=0, class_sep=1.4, random_state=2)` | `test_size=0.25`, `random_state=2`, `stratify=y` |

标准化只在训练集上估计均值和标准差，再变换训练集和测试集。线性回归和逻辑斯蒂回归在标准化后的特征上训练。SVM 同样使用标准化特征。

## 要实现的接口

在 [`algorithms.py`](algorithms.py) 里实现：

- `standardize_train_test`
- `mean_squared_error`、`r2_score`、`accuracy`
- `LinearRegressionClosedForm.fit` / `predict`
- `LinearRegressionGD.fit` / `predict`
- `LogisticRegressionGD.fit` / `predict` / `predict_proba`
- `LinearSVMGD.fit` / `predict`
- `plot_loss_curves`、`plot_metric_bars`

解析解用带截距的最小二乘。梯度下降从全零参数开始，每一步用当前训练集损失对手写梯度做一次更新，并把该步的训练损失记进 `loss_history`。

线性回归梯度下降的默认设置是 `lr=0.1`、`epochs=400`。逻辑斯蒂回归是 `lr=0.2`、`epochs=800`。SVM 是 `lr=0.05`、`epochs=600`、`lam=0.01`，损失为

```text
mean(max(0, 1 - y * (x·w + b))) + 0.5 * lam * ||w||^2
```

合页损失在间隔小于 1 的样本上，对 `w` 的次梯度是 `-y x`，对 `b` 的次梯度是 `-y`；间隔大于等于 1 的样本这两项为 0。间隔项只作用在 `w` 上。

## 可视化

三个算法都要画出训练过程，至少包括训练损失随迭代下降的曲线。梯度下降的线性回归、逻辑斯蒂回归和 SVM 用 `loss_history`。三条损失的量级不同，分开画。解析解没有迭代，不必画损失曲线。

再画一张最终测试性能对比图：自己的实现和 sklearn 放在同一张图上。线性回归比较测试集 MSE 和 R²，两个分类器比较测试集准确率。

`answer.py` 运行后把图写到 `figures/`。

## 和 sklearn 对照

每个方法都要在相同数据和相同划分上，与 sklearn 的测试结果对比，并分析差异原因。对照设置：

- 线性回归解析解和梯度下降，对照 `LinearRegression`
- 逻辑斯蒂回归对照 `LogisticRegression(alpha=0.0)`，即不加 L2 惩罚
- 线性 SVM 对照 `LinearSVC(loss="hinge")`。本实现的损失是平均合页损失加 `0.5 * lam * ||w||^2`，与 sklearn「`0.5 * ||w||^2 + C * 合页损失之和`」对齐时，取 `C = 1 / (lam * n_train)`

差异可以从这些方面写：优化目标是否完全相同、是否含正则、求解器是闭式解还是迭代法、迭代是否已经收敛、标准化和截距的处理是否一致。数值接近只说明实现大体正确，不能代替这段分析。

## 自测

`algorithms.py` 末尾的自测检查：

- 标准化只用训练集统计量
- 解析解与 `LinearRegression` 的预测一致
- 线性回归梯度下降的训练损失下降，测试 R² 接近解析解
- 逻辑斯蒂回归的训练损失下降，测试准确率接近不加惩罚的 sklearn 结果
- SVM 的训练损失下降，测试准确率接近对应 `C` 的 `LinearSVC`
- 两张图能写到指定路径
