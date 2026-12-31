import copy
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


class MLP(nn.Module):
    def __init__(self, use_reg: bool = False) -> None:
        super().__init__()
        layers = [nn.Linear(2, 32)]
        if use_reg:
            layers.append(nn.BatchNorm1d(32))
        layers.append(nn.ReLU())
        if use_reg:
            layers.append(nn.Dropout(0.3))
        layers.extend([nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 2)])
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def make_opt(name: str, params, lr: float = 0.05):
    if name == "SGD":
        return torch.optim.SGD(params, lr=lr)
    if name == "SGD+Momentum":
        return torch.optim.SGD(params, lr=lr, momentum=0.9)
    if name == "Adam":
        return torch.optim.Adam(params, lr=0.01)
    if name == "AdamW":
        return torch.optim.AdamW(params, lr=0.01, weight_decay=1e-2)
    raise ValueError(f"Unknown optimiser: {name}")


def train_epochs(
    model: nn.Module,
    opt_name: str,
    train_loader: DataLoader,
    X_val: torch.Tensor,
    y_val: torch.Tensor,
    epochs: int = 100,
    patience: int = 10,
    use_scheduler: bool = False,
) -> tuple[list[float], list[float], list[float]]:
    criterion = nn.CrossEntropyLoss()
    opt = make_opt(opt_name, model.parameters())
    scheduler = (
        torch.optim.lr_scheduler.StepLR(opt, step_size=30, gamma=0.5)
        if use_scheduler
        else None
    )

    train_losses, val_losses, lrs = [], [], []
    best_val = float("inf")
    best_weights = copy.deepcopy(model.state_dict())
    wait = 0

    for _ in range(epochs):
        model.train()
        batch_losses = []
        for xb, yb in train_loader:
            opt.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            opt.step()
            batch_losses.append(loss.item())

        lrs.append(opt.param_groups[0]["lr"])
        if scheduler is not None:
            scheduler.step()

        model.eval()
        with torch.no_grad():
            val_loss = criterion(model(X_val), y_val).item()

        train_losses.append(float(np.mean(batch_losses)))
        val_losses.append(val_loss)

        if val_loss < best_val - 1e-4:
            best_val = val_loss
            best_weights = copy.deepcopy(model.state_dict())
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    model.load_state_dict(best_weights)
    return train_losses, val_losses, lrs


def main() -> None:
    set_seed(42)
    X, y = make_moons(n_samples=600, noise=0.2, random_state=42)
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    train_ds = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long),
    )
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    X_val_t = torch.tensor(X_val, dtype=torch.float32)
    y_val_t = torch.tensor(y_val, dtype=torch.long)

    # 1. Optimiser comparison (100 epochs, no early stop on train curve)
    curves = {}
    for name in ["SGD", "SGD+Momentum", "Adam"]:
        set_seed(42)
        m = MLP(use_reg=False)
        tr, _, _ = train_epochs(m, name, train_loader, X_val_t, y_val_t, epochs=100, patience=100)
        curves[name] = tr
        print(f"{name:13s} | final train loss: {tr[-1]:.4f}")

    # 2. Regularisation (BatchNorm1d + Dropout(0.3)) + Early Stopping (patience=10)
    set_seed(42)
    base = MLP(use_reg=False)
    _, val_base, _ = train_epochs(base, "Adam", train_loader, X_val_t, y_val_t, epochs=100, patience=10)

    set_seed(42)
    reg = MLP(use_reg=True)
    _, val_reg, _ = train_epochs(reg, "Adam", train_loader, X_val_t, y_val_t, epochs=100, patience=10)
    print(f"Val loss (plain Adam, early stop): {min(val_base):.4f} (epochs={len(val_base)})")
    print(f"Val loss (BN+Dropout0.3, early stop): {min(val_reg):.4f} (epochs={len(val_reg)})")

    # 3. Bonus: AdamW + StepLR
    set_seed(42)
    reg_sched = MLP(use_reg=True)
    _, val_sched, lrs = train_epochs(
        reg_sched, "AdamW", train_loader, X_val_t, y_val_t, epochs=100, patience=100, use_scheduler=True
    )
    print(f"Val loss (AdamW + StepLR): {min(val_sched):.4f}")

    # Plots
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

    for name, tr in curves.items():
        axes[0].plot(tr, label=name, linewidth=2)
    axes[0].set_title("Optimisers (make_moons, 100 epochs)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Train Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(val_base, label="MLP (no reg)", linewidth=2)
    axes[1].plot(val_reg, label="MLP + BN + Dropout(0.3)", linewidth=2)
    axes[1].set_title("Val Loss + Early Stopping (patience=10)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Val Loss")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    axes[2].plot(lrs, linewidth=2)
    axes[2].set_title("StepLR Schedule (AdamW)")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Learning Rate")
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("day1/optimisers_regularisation.png", dpi=150)
    plt.close()
    print("Saved plot: day1/optimisers_regularisation.png")


if __name__ == "__main__":
    main()