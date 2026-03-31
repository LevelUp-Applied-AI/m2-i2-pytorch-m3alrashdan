"""
Stretch Assignment — Experiment Tracker
Module 2 — PyTorch Housing Price Prediction
"""

import json
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from itertools import product


# ─── Model Definition ─────────────────────────────────────────────────────────

class HousingModel(nn.Module):
    """Neural network for predicting housing prices.

    Architecture: Linear(5, hidden_size) -> ReLU -> Linear(hidden_size, 1)
    """

    def __init__(self, hidden_size=32):
        super().__init__()
        self.layer1 = nn.Linear(5, hidden_size)
        self.relu   = nn.ReLU()
        self.layer2 = nn.Linear(hidden_size, 1)

    def forward(self, x):
        x = self.layer1(x)
        x = self.relu(x)
        x = self.layer2(x)
        return x


# ─── Data Loading ─────────────────────────────────────────────────────────────

def load_data():
    """Load, standardize, and split housing data into train/test tensors."""
    df = pd.read_csv('data/housing.csv')

    feature_cols = ['area_sqm', 'bedrooms', 'floor', 'age_years', 'distance_to_center_km']
    X = df[feature_cols]
    y = df[['price_jod']]

    X_mean   = X.mean()
    X_std    = X.std()
    X_scaled = (X - X_mean) / X_std

    X_tensor = torch.tensor(X_scaled.values, dtype=torch.float32)
    y_tensor = torch.tensor(y.values,        dtype=torch.float32)

    # Fixed seed for reproducible split across all experiments
    torch.manual_seed(42)
    indices   = torch.randperm(len(X_tensor))
    X_shuffled = X_tensor[indices]
    y_shuffled = y_tensor[indices]

    split    = int(0.8 * len(X_tensor))
    X_train, X_test = X_shuffled[:split], X_shuffled[split:]
    y_train, y_test = y_shuffled[:split], y_shuffled[split:]

    return X_train, X_test, y_train, y_test


# ─── Training Function ────────────────────────────────────────────────────────

def run_experiment(config, X_train, X_test, y_train, y_test):
    """Train a model with the given config and return metrics."""
    lr          = config['learning_rate']
    hidden_size = config['hidden_size']
    num_epochs  = config['num_epochs']

    model     = HousingModel(hidden_size=hidden_size)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    start_time  = time.time()
    loss_history = []

    for epoch in range(num_epochs):
        model.train()
        preds = model(X_train)
        loss  = criterion(preds, y_train)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        loss_history.append(loss.item())

    elapsed = round(time.time() - start_time, 2)

    # ── Evaluate ──────────────────────────────────────────────────────────────
    model.eval()
    with torch.no_grad():
        train_preds = model(X_train).numpy().flatten()
        test_preds  = model(X_test).numpy().flatten()

    y_train_np = y_train.numpy().flatten()
    y_test_np  = y_test.numpy().flatten()

    # MAE
    train_mae = float(np.mean(np.abs(y_train_np - train_preds)))
    test_mae  = float(np.mean(np.abs(y_test_np  - test_preds)))

    # R²
    def r2(actual, predicted):
        ss_res = np.sum((actual - predicted) ** 2)
        ss_tot = np.sum((actual - np.mean(actual)) ** 2)
        return float(1 - ss_res / ss_tot)

    train_r2 = r2(y_train_np, train_preds)
    test_r2  = r2(y_test_np,  test_preds)

    return {
        'config':       config,
        'train_loss':   round(loss_history[-1], 4),
        'test_mae':     round(test_mae, 2),
        'train_mae':    round(train_mae, 2),
        'test_r2':      round(test_r2, 4),
        'train_r2':     round(train_r2, 4),
        'time_seconds': elapsed,
        'loss_history': loss_history,
    }


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    print("Loading data...")
    X_train, X_test, y_train, y_test = load_data()

    # ── Hyperparameter Grid ───────────────────────────────────────────────────
    learning_rates = [0.001, 0.005, 0.01, 0.05, 0.1]
    hidden_sizes   = [16, 32, 64, 128]
    epoch_counts   = [50, 100, 200]

    configs = [
        {'learning_rate': lr, 'hidden_size': hs, 'num_epochs': ep}
        for lr, hs, ep in product(learning_rates, hidden_sizes, epoch_counts)
    ]
    print(f"Total experiments: {len(configs)}")

    # ── Run Experiments ───────────────────────────────────────────────────────
    results = []
    for i, config in enumerate(configs):
        result = run_experiment(config, X_train, X_test, y_train, y_test)
        results.append(result)
        print(
            f"[{i+1:3d}/{len(configs)}] "
            f"LR={config['learning_rate']:.3f} "
            f"H={config['hidden_size']:3d} "
            f"E={config['num_epochs']:3d} | "
            f"Test MAE={result['test_mae']:,.0f} JOD  "
            f"R²={result['test_r2']:.3f}  "
            f"Time={result['time_seconds']}s"
        )

    # ── Save experiments.json ─────────────────────────────────────────────────
    json_results = [
        {k: v for k, v in r.items() if k != 'loss_history'}
        for r in results
    ]
    with open('experiments.json', 'w') as f:
        json.dump(json_results, f, indent=2)
    print("\nSaved experiments.json")

    # ── Leaderboard ───────────────────────────────────────────────────────────
    sorted_results = sorted(results, key=lambda r: r['test_mae'])
    print("\n" + "="*75)
    print(f"{'Rank':>4} | {'LR':>7} | {'Hidden':>6} | {'Epochs':>6} | {'Test MAE':>11} | {'Test R²':>7} | {'Time (s)':>8}")
    print("-"*75)
    for rank, r in enumerate(sorted_results[:10], 1):
        c = r['config']
        print(
            f"{rank:>4} | {c['learning_rate']:>7.3f} | {c['hidden_size']:>6} | "
            f"{c['num_epochs']:>6} | {r['test_mae']:>10,.0f} | "
            f"{r['test_r2']:>7.3f} | {r['time_seconds']:>8}"
        )
    print("="*75)

    best = sorted_results[0]
    print(f"\nBest Test MAE: {best['test_mae']:,.0f} JOD")
    if best['test_mae'] < 10000:
        print("Target achieved: Test MAE below 10,000 JOD!")
    else:
        print(f"Best config: LR={best['config']['learning_rate']}, "
              f"Hidden={best['config']['hidden_size']}, "
              f"Epochs={best['config']['num_epochs']}")

    # ── Summary Visualization ─────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 6))

    colors = {16: 'blue', 32: 'green', 64: 'orange', 128: 'red'}
    markers = {50: 'o', 100: 's', 200: '^'}

    for r in results:
        c = r['config']
        ax.scatter(
            c['learning_rate'],
            r['test_mae'],
            color=colors[c['hidden_size']],
            marker=markers[c['num_epochs']],
            alpha=0.7,
            s=60
        )

    # Legend for hidden sizes
    for hs, color in colors.items():
        ax.scatter([], [], color=color, label=f'Hidden={hs}')
    # Legend for epochs
    for ep, marker in markers.items():
        ax.scatter([], [], color='gray', marker=marker, label=f'Epochs={ep}')

    ax.axhline(y=10000, color='black', linestyle='--', linewidth=1.5, label='Target MAE (10,000)')
    ax.set_xscale('log')
    ax.set_xlabel('Learning Rate (log scale)')
    ax.set_ylabel('Test MAE (JOD)')
    ax.set_title('Experiment Summary: Test MAE vs Learning Rate')
    ax.legend(loc='upper left', fontsize=8)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('experiment_summary.png', dpi=150)
    print("Saved experiment_summary.png")


if __name__ == "__main__":
    main()
