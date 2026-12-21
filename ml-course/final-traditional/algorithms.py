"""期末传统机器学习实验的留空代码。题目在 problem.md，完整实现在 answer.py。

只实现标了 NotImplementedError 的函数和类，不要改函数签名和文末自测。
梯度用手写公式，不要用 PyTorch 或自动求导。scikit-learn 只出现在自测的对照里。
运行：python3 algorithms.py
通过时打印 ok。
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def standardize_train_test(
    x_train: np.ndarray, x_test: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """用训练集的均值和标准差标准化。标准差为 0 的列保持为 0。

    返回标准化后的训练集、测试集、均值、标准差。
    """
    raise NotImplementedError


def mean_squared_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    raise NotImplementedError


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """1 - 残差平方和 / 总平方和。总平方和为 0 时返回 0。"""
    raise NotImplementedError


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    raise NotImplementedError


class LinearRegressionClosedForm:
    """带截距的最小二乘。"""

    def __init__(self) -> None:
        self.weights: np.ndarray | None = None

    def fit(self, x: np.ndarray, y: np.ndarray) -> LinearRegressionClosedForm:
        raise NotImplementedError

    def predict(self, x: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class LinearRegressionGD:
    """均方误差上的批量梯度下降。"""

    def __init__(self, lr: float = 0.1, epochs: int = 400) -> None:
        self.lr = lr
        self.epochs = epochs
        self.weights: np.ndarray | None = None
        self.loss_history: list[float] = []

    def fit(self, x: np.ndarray, y: np.ndarray) -> LinearRegressionGD:
        raise NotImplementedError

    def predict(self, x: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class LogisticRegressionGD:
    """二分类交叉熵上的批量梯度下降。标签为 0 或 1。"""

    def __init__(self, lr: float = 0.2, epochs: int = 800) -> None:
        self.lr = lr
        self.epochs = epochs
        self.weights: np.ndarray | None = None
        self.loss_history: list[float] = []

    def fit(self, x: np.ndarray, y: np.ndarray) -> LogisticRegressionGD:
        raise NotImplementedError

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def predict(self, x: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class LinearSVMGD:
    """线性软间隔 SVM。标签为 +1 或 -1，损失是平均合页损失加 L2。"""

    def __init__(self, lr: float = 0.05, epochs: int = 600, lam: float = 0.01) -> None:
        self.lr = lr
        self.epochs = epochs
        self.lam = lam
        self.weights: np.ndarray | None = None
        self.bias: float = 0.0
        self.loss_history: list[float] = []

    def fit(self, x: np.ndarray, y: np.ndarray) -> LinearSVMGD:
        raise NotImplementedError

    def predict(self, x: np.ndarray) -> np.ndarray:
        raise NotImplementedError


def plot_loss_curves(histories: dict[str, list[float]], path: str | Path) -> None:
    """把各方法的训练损失分开画在同一张图里，并保存到 path。"""
    raise NotImplementedError


def plot_metric_bars(
    labels: list[str],
    ours: list[float],
    baseline: list[float],
    path: str | Path,
    ylabel: str,
) -> None:
    """并排画出自己的测试指标和 sklearn 的测试指标，并保存到 path。"""
    raise NotImplementedError


def _datasets():
    from sklearn.datasets import make_classification, make_regression
    from sklearn.model_selection import train_test_split

    x_reg, y_reg = make_regression(
        n_samples=240, n_features=4, noise=12.0, random_state=0
    )
    reg = train_test_split(x_reg, y_reg, test_size=0.25, random_state=0)

    x_log, y_log = make_classification(
        n_samples=360,
        n_features=6,
        n_informative=4,
        n_redundant=1,
        random_state=1,
    )
    log = train_test_split(
        x_log, y_log, test_size=0.25, random_state=1, stratify=y_log
    )

    x_svm, y_svm = make_classification(
        n_samples=360,
        n_features=6,
        n_informative=4,
        n_redundant=0,
        class_sep=1.4,
        random_state=2,
    )
    svm = train_test_split(
        x_svm, y_svm, test_size=0.25, random_state=2, stratify=y_svm
    )
    return reg, log, svm


def run_experiments(figure_dir: str | Path | None = None) -> dict[str, float]:
    """在题目规定的数据和划分上训练，并返回测试指标。"""
    from sklearn.linear_model import LinearRegression, LogisticRegression
    from sklearn.svm import LinearSVC

    (x_reg_tr, x_reg_te, y_reg_tr, y_reg_te), (x_log_tr, x_log_te, y_log_tr, y_log_te), (
        x_svm_tr,
        x_svm_te,
        y_svm_tr,
        y_svm_te,
    ) = _datasets()

    x_reg_tr, x_reg_te, _, _ = standardize_train_test(x_reg_tr, x_reg_te)
    x_log_tr, x_log_te, _, _ = standardize_train_test(x_log_tr, x_log_te)
    x_svm_tr, x_svm_te, _, _ = standardize_train_test(x_svm_tr, x_svm_te)

    closed = LinearRegressionClosedForm().fit(x_reg_tr, y_reg_tr)
    gd = LinearRegressionGD().fit(x_reg_tr, y_reg_tr)
    logistic = LogisticRegressionGD().fit(x_log_tr, y_log_tr)
    y_svm_tr_signed = np.where(y_svm_tr == 1, 1.0, -1.0)
    y_svm_te_signed = np.where(y_svm_te == 1, 1.0, -1.0)
    svm = LinearSVMGD().fit(x_svm_tr, y_svm_tr_signed)

    sk_linear = LinearRegression().fit(x_reg_tr, y_reg_tr)
    sk_logistic = LogisticRegression(alpha=0.0, max_iter=2000).fit(x_log_tr, y_log_tr)
    svm_c = 1.0 / (svm.lam * len(y_svm_tr_signed))
    sk_svm = LinearSVC(
        C=svm_c, loss="hinge", max_iter=20000, dual=True, random_state=0
    ).fit(x_svm_tr, y_svm_tr_signed)

    metrics = {
        "closed_mse": mean_squared_error(y_reg_te, closed.predict(x_reg_te)),
        "closed_r2": r2_score(y_reg_te, closed.predict(x_reg_te)),
        "gd_mse": mean_squared_error(y_reg_te, gd.predict(x_reg_te)),
        "gd_r2": r2_score(y_reg_te, gd.predict(x_reg_te)),
        "sklearn_linear_mse": mean_squared_error(y_reg_te, sk_linear.predict(x_reg_te)),
        "sklearn_linear_r2": r2_score(y_reg_te, sk_linear.predict(x_reg_te)),
        "logistic_acc": accuracy(y_log_te, logistic.predict(x_log_te)),
        "sklearn_logistic_acc": accuracy(y_log_te, sk_logistic.predict(x_log_te)),
        "svm_acc": accuracy(y_svm_te_signed, svm.predict(x_svm_te)),
        "sklearn_svm_acc": accuracy(y_svm_te_signed, sk_svm.predict(x_svm_te)),
        "gd_loss_start": gd.loss_history[0],
        "gd_loss_end": gd.loss_history[-1],
        "logistic_loss_start": logistic.loss_history[0],
        "logistic_loss_end": logistic.loss_history[-1],
        "svm_loss_start": svm.loss_history[0],
        "svm_loss_end": svm.loss_history[-1],
    }

    if figure_dir is not None:
        figure_dir = Path(figure_dir)
        plot_loss_curves(
            {
                "linear GD": gd.loss_history,
                "logistic GD": logistic.loss_history,
                "linear SVM": svm.loss_history,
            },
            figure_dir / "loss_curves.png",
        )
        plot_metric_bars(
            ["linear R2", "logistic acc", "SVM acc"],
            [metrics["gd_r2"], metrics["logistic_acc"], metrics["svm_acc"]],
            [
                metrics["sklearn_linear_r2"],
                metrics["sklearn_logistic_acc"],
                metrics["sklearn_svm_acc"],
            ],
            figure_dir / "test_metrics.png",
            ylabel="test score",
        )
    return metrics


def _self_check() -> None:
    x_train = np.array([[0.0, 2.0], [2.0, 2.0], [4.0, 2.0]])
    x_test = np.array([[6.0, 2.0]])
    train_s, test_s, mean, std = standardize_train_test(x_train, x_test)
    assert np.allclose(mean, [2.0, 2.0])
    assert np.allclose(std, [np.std([0.0, 2.0, 4.0]), 1.0])
    assert np.allclose(train_s.mean(axis=0), [0.0, 0.0])
    assert np.allclose(test_s[0, 1], 0.0)

    metrics = run_experiments()
    assert abs(metrics["closed_r2"] - metrics["sklearn_linear_r2"]) < 1e-8
    assert abs(metrics["closed_mse"] - metrics["sklearn_linear_mse"]) < 1e-6
    assert metrics["gd_loss_end"] < metrics["gd_loss_start"] * 0.2
    assert metrics["gd_r2"] > 0.98
    assert abs(metrics["gd_r2"] - metrics["closed_r2"]) < 0.01
    assert metrics["logistic_loss_end"] < metrics["logistic_loss_start"]
    assert abs(metrics["logistic_acc"] - metrics["sklearn_logistic_acc"]) < 0.03
    assert metrics["svm_loss_end"] < metrics["svm_loss_start"]
    assert abs(metrics["svm_acc"] - metrics["sklearn_svm_acc"]) < 0.05

    out = Path(__file__).resolve().parent / "figures" / "_check"
    plot_loss_curves({"demo": [1.0, 0.5, 0.25]}, out / "loss.png")
    plot_metric_bars(["acc"], [0.9], [0.91], out / "bars.png", ylabel="score")
    assert (out / "loss.png").is_file()
    assert (out / "bars.png").is_file()

    print("ok")


if __name__ == "__main__":
    _self_check()
    run_experiments(Path(__file__).resolve().parent / "figures")
