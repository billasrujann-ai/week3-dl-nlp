import numpy as np
import matplotlib.pyplot as plt


def softmax(logits: np.ndarray) -> np.ndarray:
    z = np.asarray(logits, dtype=float)
    shifted = z - np.max(z)
    exp_z = np.exp(shifted)
    return exp_z / np.sum(exp_z)


def relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, x)


def leaky_relu(x: np.ndarray, alpha: float = 0.01) -> np.ndarray:
    return np.where(x > 0.0, x, alpha * x)


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def tanh(x: np.ndarray) -> np.ndarray:
    return np.tanh(x)


def mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.mean((y_true - y_pred) ** 2))


def cross_entropy(y_true: np.ndarray, y_prob: np.ndarray, eps: float = 1e-12) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), eps, 1.0 - eps)
    return float(-np.mean(np.sum(y_true * np.log(y_prob), axis=-1)))


def plot_activations(out_path: str = "day2/activations_and_leaky_relu.png") -> None:
    x = np.linspace(-6.0, 6.0, 400)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    # ReLU, Sigmoid, Tanh
    axes[0].plot(x, relu(x), label="ReLU", linewidth=2)
    axes[0].plot(x, sigmoid(x), label="Sigmoid", linewidth=2)
    axes[0].plot(x, tanh(x), label="Tanh", linewidth=2)
    axes[0].set_title("Activations (-6 to 6)")
    axes[0].set_xlabel("x")
    axes[0].set_ylabel("f(x)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    # Bonus: ReLU vs Leaky ReLU
    axes[1].plot(x, relu(x), label="ReLU", linewidth=2)
    axes[1].plot(x, leaky_relu(x, alpha=0.1), label="Leaky ReLU (alpha=0.1)", linestyle="--", linewidth=2)
    axes[1].set_title("ReLU vs Leaky ReLU (-6 to 6)")
    axes[1].set_xlabel("x")
    axes[1].set_ylabel("f(x)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def main() -> None:
    # 1. Softmax test
    logits = np.array([2.0, 1.0, 0.1])
    probs = softmax(logits)
    print(f"softmax({logits.tolist()}) = {np.round(probs, 3)} (sum {probs.sum():.6f})")

    # 2. Plots (ReLU, Sigmoid, Tanh + Bonus Leaky ReLU)
    plot_activations()
    print("Saved plot: day2/activations_and_leaky_relu.png")

    # 3. MSE on 3 predictions
    y_true_reg = np.array([100.0, 200.0, 300.0])
    y_pred_reg = np.array([110.0, 190.0, 315.0])
    print(f"MSE (3 predictions): {mse(y_true_reg, y_pred_reg):.4f}")

    # 4. Cross-entropy on 3 predictions (one-hot targets)
    y_true_cls = np.array([
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ])
    y_prob_cls = np.array([
        [0.80, 0.15, 0.05],
        [0.10, 0.75, 0.15],
        [0.20, 0.20, 0.60],
    ])
    print(f"Cross-Entropy (3 predictions): {cross_entropy(y_true_cls, y_prob_cls):.4f}")

    # 5. Confident wrong vs uncertain prediction
    y_true_single = np.array([1.0, 0.0])
    confident_wrong = np.array([0.001, 0.999])
    uncertain = np.array([0.50, 0.50])
    ce_wrong = cross_entropy(y_true_single, confident_wrong)
    ce_uncertain = cross_entropy(y_true_single, uncertain)
    print(f"CE confident wrong: {ce_wrong:.4f} | CE uncertain: {ce_uncertain:.4f}")


if __name__ == "__main__":
    main()