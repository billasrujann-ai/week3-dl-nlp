import matplotlib.pyplot as plt


def loss_fn(w: float, b: float, x: float = 2.0, t: float = 10.0) -> float:
    err = w * x + b - t
    return err * err


def grads(w: float, b: float, x: float = 2.0, t: float = 10.0) -> tuple[float, float]:
    err = w * x + b - t
    dL_derr = 2.0 * err
    dw = dL_derr * x
    db = dL_derr * 1.0
    return dw, db


def run_gd(lr: float, steps: int = 50, x: float = 2.0, t: float = 10.0) -> list[float]:
    w, b = 1.0, 0.0
    losses = []
    for step in range(steps):
        loss = loss_fn(w, b, x, t)
        losses.append(loss)
        if lr == 0.05 and step % 10 == 0:
            print(f"step {step:2d} | w={w:.4f}, b={b:.4f}, loss={loss:.6f}")
        dw, db = grads(w, b, x, t)
        w -= lr * dw
        b -= lr * db
    if lr == 0.05:
        print(f"step {steps:2d} | w={w:.4f}, b={b:.4f}, loss={loss_fn(w, b, x, t):.6f}")
    return losses


def main() -> None:
    x, t, w, b = 2.0, 10.0, 1.0, 0.0
    dw0, db0 = grads(w, b, x, t)
    print(f"Start loss: {loss_fn(w, b, x, t):.1f} | dL/dw={dw0:.1f}, dL/db={db0:.1f}")

    losses_005 = run_gd(0.05, steps=50)
    losses_0001 = run_gd(0.001, steps=50)
    losses_05 = run_gd(0.5, steps=50)

    plt.figure(figsize=(8, 4.5))
    plt.plot(losses_0001, label="lr=0.001")
    plt.plot(losses_005, label="lr=0.05")
    plt.plot(losses_05, label="lr=0.5 (diverges)")
    plt.yscale("log")
    plt.xlabel("Step")
    plt.ylabel("Loss (log scale)")
    plt.title("Gradient Descent Loss Curves")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig("day1/gd_loss_curves.png", dpi=150)
    plt.close()
    print("Saved plot: day1/gd_loss_curves.png")


if __name__ == "__main__":
    main()