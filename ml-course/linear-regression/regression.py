"""期末实验线性回归的提交实现。题目在 problem.md，对照实现在 answer.py。

解析解用带截距的最小二乘。梯度下降在均方误差上手写梯度，从全零参数开始。
运行：python3 regression.py
通过时打印 ok，并把损失曲线和测试对比图写到 figures/。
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
    mean = np.asarray(x_train, dtype=float).mean(axis=0)
    std = np.asarray(x_train, dtype=float).std(axis=0)
    safe_std = np.where(std == 0.0, 1.0, std)
    x_train_s = (np.asarray(x_train, dtype=float) - mean) / safe_std
    x_test_s = (np.asarray(x_test, dtype=float) - mean) / safe_std
    return x_train_s, x_test_s, mean, safe_std


def mean_squared_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    err = np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)
    return float(np.mean(err**2))


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """1 - 残差平方和 / 总平方和。总平方和为 0 时返回 0。"""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    if ss_tot == 0.0:
        return 0.0
    return float(1.0 - ss_res / ss_tot)


def _add_bias(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return np.hstack([np.ones((len(x), 1)), x])


class LinearRegressionClosedForm:
    """带截距的最小二乘。"""

    def __init__(self) -> None:
        self.weights: np.ndarray | None = None

    def fit(self, x: np.ndarray, y: np.ndarray) -> LinearRegressionClosedForm:
        design = _add_bias(x)
        target = np.asarray(y, dtype=float)
        self.weights = np.linalg.lstsq(design, target, rcond=None)[0]
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        if self.weights is None:
            raise RuntimeError("fit before predict")
        return _add_bias(x) @ self.weights


class LinearRegressionGD:
    """均方误差上的批量梯度下降。"""

    def __init__(self, lr: float = 0.1, epochs: int = 400) -> None:
        self.lr = lr
        self.epochs = epochs
        self.weights: np.ndarray | None = None
        self.loss_history: list[float] = []

    def fit(self, x: np.ndarray, y: np.ndarray) -> LinearRegressionGD:
        design = _add_bias(x)
        target = np.asarray(y, dtype=float)
        weights = np.zeros(design.shape[1])
        history: list[float] = []
        n = len(target)
        for _ in range(self.epochs):
            pred = design @ weights
            err = pred - target
            history.append(float(np.mean(err**2)))
            grad = (2.0 / n) * (design.T @ err)
            weights = weights - self.lr * grad
        self.weights = weights
        self.loss_history = history
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        if self.weights is None:
            raise RuntimeError("fit before predict")
        return _add_bias(x) @ self.weights


def plot_loss_curve(history: list[float], path: str | Path) -> None:
    """画出梯度下降的训练损失曲线，并保存到 path。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(history)
    ax.set_xlabel("epoch")
    ax.set_ylabel("train MSE")
    ax.set_title("Linear regression GD")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_metric_bars(
    labels: list[str],
    ours: list[float],
    baseline: list[float],
    path: str | Path,
    ylabel: str,
) -> None:
    """并排画出自己的测试指标和 sklearn 的测试指标，并保存到 path。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    index = np.arange(len(labels))
    width = 0.36
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(index - width / 2, ours, width, label="ours")
    ax.bar(index + width / 2, baseline, width, label="sklearn")
    ax.set_xticks(index)
    ax.set_xticklabels(labels)
    ax.set_ylabel(ylabel)
    ax.set_title("Test metrics")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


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
