import numpy as np


def relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, x)


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def forward(
    x: np.ndarray,
    W1: np.ndarray,
    b1: np.ndarray,
    W2: np.ndarray,
    b2: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    z1 = x @ W1 + b1
    a1 = relu(z1)
    z2 = a1 @ W2 + b2
    a2 = sigmoid(z2)
    return a1, a2


def main() -> None:
    np.random.seed(1)

    W1 = np.random.randn(3, 4)
    b1 = np.zeros(4)
    W2 = np.random.randn(4, 1)
    b2 = np.zeros(1)

    print(f"W1: {W1.shape[0]}x{W1.shape[1]} {W1.shape}")
    print(f"b1: {b1.shape[0]} {b1.shape}")
    print(f"W2: {W2.shape[0]}x{W2.shape[1]} {W2.shape}")
    print(f"b2: {b2.shape[0]} {b2.shape}")

    x = np.array([0.5, -1.2, 3.0], dtype=float)
    hidden, output_prob = forward(x, W1, b1, W2, b2)

    print(f"Input x: {x} {x.shape}")
    print(f"Hidden (ReLU): {hidden} {hidden.shape}")
    print(f"Output probability (Sigmoid): {output_prob[0]:.6f} {output_prob.shape}")


if __name__ == "__main__":
    main()