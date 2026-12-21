"""期末实验线性回归的留空代码。题目在 problem.md，完整实现在 answer.py。

只实现标了 NotImplementedError 的函数和类，不要改函数签名和文末自测。
梯度用手写公式，不要用自动求导。scikit-learn 只出现在自测的对照里。
运行：python3 regression.py
填完后打印 ok，并把损失曲线和测试对比图写到 figures/。
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

if __name__ == "__main__":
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


def plot_loss_curve(history: list[float], path: str | Path) -> None:
    """画出梯度下降的训练损失曲线，并保存到 path。"""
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


def _dataset():
    from sklearn.datasets import make_regression
    from sklearn.model_selection import train_test_split

    x, y = make_regression(
        n_samples=240, n_features=4, noise=12.0, random_state=0
    )
    return train_test_split(x, y, test_size=0.25, random_state=0)


def run_experiment(figure_dir: str | Path | None = None) -> dict[str, float]:
    """在题目规定的数据和划分上训练，并返回测试指标。"""
    from sklearn.linear_model import LinearRegression

    x_train, x_test, y_train, y_test = _dataset()
    x_train, x_test, _, _ = standardize_train_test(x_train, x_test)

    closed = LinearRegressionClosedForm().fit(x_train, y_train)
    gd = LinearRegressionGD().fit(x_train, y_train)
    sk_linear = LinearRegression().fit(x_train, y_train)

    metrics = {
        "closed_mse": mean_squared_error(y_test, closed.predict(x_test)),
        "closed_r2": r2_score(y_test, closed.predict(x_test)),
        "gd_mse": mean_squared_error(y_test, gd.predict(x_test)),
        "gd_r2": r2_score(y_test, gd.predict(x_test)),
        "sklearn_mse": mean_squared_error(y_test, sk_linear.predict(x_test)),
        "sklearn_r2": r2_score(y_test, sk_linear.predict(x_test)),
        "gd_loss_start": gd.loss_history[0],
        "gd_loss_end": gd.loss_history[-1],
    }

    if figure_dir is not None:
        figure_dir = Path(figure_dir)
        plot_loss_curve(gd.loss_history, figure_dir / "loss_curve.png")
        plot_metric_bars(
            ["closed MSE", "GD MSE"],
            [metrics["closed_mse"], metrics["gd_mse"]],
            [metrics["sklearn_mse"], metrics["sklearn_mse"]],
            figure_dir / "test_mse.png",
            ylabel="test MSE",
        )
        plot_metric_bars(
            ["closed R2", "GD R2"],
            [metrics["closed_r2"], metrics["gd_r2"]],
            [metrics["sklearn_r2"], metrics["sklearn_r2"]],
            figure_dir / "test_r2.png",
            ylabel="test R2",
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

    metrics = run_experiment()
    assert abs(metrics["closed_r2"] - metrics["sklearn_r2"]) < 1e-8
    assert abs(metrics["closed_mse"] - metrics["sklearn_mse"]) < 1e-6
    assert metrics["gd_loss_end"] < metrics["gd_loss_start"] * 0.2
    assert metrics["gd_r2"] > 0.98
    assert abs(metrics["gd_r2"] - metrics["closed_r2"]) < 0.01

    out = Path(__file__).resolve().parent / "figures" / "_check"
    plot_loss_curve([1.0, 0.5, 0.25], out / "loss.png")
    plot_metric_bars(["mse"], [0.9], [0.91], out / "bars.png", ylabel="score")
    assert (out / "loss.png").is_file()
    assert (out / "bars.png").is_file()

    print("ok")


if __name__ == "__main__":
    _self_check()
    run_experiment(Path(__file__).resolve().parent / "figures")
