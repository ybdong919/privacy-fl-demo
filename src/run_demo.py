#!/usr/bin/env python3
"""
run_demo.py - end-to-end privacy-preserving federated learning demonstration.

Task: binary clinical classification (malignant vs benign) on the Wisconsin
Diagnostic Breast Cancer dataset (bundled with scikit-learn; a real, widely
used clinical feature set with no licensing constraints). It stands in for the
kind of high-dimensional biomedical data that cannot legally be pooled across
institutions.

Model: a small one-hidden-layer neural network (implemented from scratch in
model.py) - enough capacity to memorize, which is exactly what makes the
privacy question real.

Two experiments:

  A. UTILITY          Data split across 4 "institutions" that cannot share raw
                      records. Compare centralized (pooled) vs federated
                      (FedAvg). Shows federated tracks the centralized baseline
                      while raw data never leaves each site.

  B. PRIVACY          A deliberately leakage-prone regime (small per-site data)
                      where the non-private model memorizes its members and a
                      membership inference attack succeeds. Then add
                      differential privacy at increasing noise and watch the
                      attack collapse toward chance - at a measured cost to
                      accuracy, and with a shrinking (epsilon) budget.

Outputs (../results): results.json, utility.png, privacy_utility.png

Author: Yibo Dong
License: MIT
"""
from __future__ import annotations

import json
import os

import numpy as np

from model import NeuralNet
from federated import (accuracy, auc, centralized_train, federated_train,
                       gaussian_epsilon)
from attack import membership_inference_auc


HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.abspath(os.path.join(HERE, "..", "results"))
os.makedirs(RESULTS, exist_ok=True)

RNG = np.random.default_rng(42)
N_INSTITUTIONS = 4
HIDDEN = 32
ROUNDS = 60
LOCAL_EPOCHS = 2
LR = 0.05
L2 = 1e-4
BATCH = 16
CLIP = 1.0
NOISE_LEVELS = [0.1, 0.2, 0.3]
DELTA = 1e-5


def load_data():
    from sklearn.datasets import load_breast_cancer
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    data = load_breast_cancer()
    X, y = data.data, data.target
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y)
    scaler = StandardScaler().fit(X_tr)
    return (scaler.transform(X_tr), y_tr, scaler.transform(X_te), y_te)


def split_across_institutions(X, y, k, rng):
    """Partition into k unequal shards, so institutions differ in size."""
    idx = rng.permutation(len(y))
    cuts = np.sort(rng.choice(range(len(y) // 6, 5 * len(y) // 6),
                              size=k - 1, replace=False))
    shards = np.split(idx, cuts)
    return [(X[s], y[s]) for s in shards]


def main():
    X_tr, y_tr, X_te, y_te = load_data()
    d = X_tr.shape[1]

    def make_model():
        return NeuralNet(d, hidden=HIDDEN, seed=0)

    print(f"Task: breast-cancer diagnosis | {d} features | "
          f"{len(y_tr)} train / {len(y_te)} test")
    print(f"Model: MLP [{d} -> {HIDDEN} -> 1], {make_model().n_params()} params\n")

    common = dict(rounds=ROUNDS, local_epochs=LOCAL_EPOCHS, lr=LR, l2=L2,
                  batch_size=BATCH, seed=0, X_te=X_te, y_te=y_te)

    results = {"config": {
        "institutions": N_INSTITUTIONS, "hidden": HIDDEN, "rounds": ROUNDS,
        "lr": LR, "l2": L2, "batch": BATCH, "clip_norm": CLIP, "delta": DELTA,
        "n_features": int(d), "n_train": int(len(y_tr)), "n_test": int(len(y_te)),
    }}

    # ---- Experiment A: utility (full data) ---------------------------------
    clients = split_across_institutions(X_tr, y_tr, N_INSTITUTIONS, RNG)
    results["config"]["institution_sizes"] = [int(len(y)) for _, y in clients]

    cen, hist_c = centralized_train(make_model, X_tr, y_tr, **common)
    fed, hist_f = federated_train(make_model, clients, **common)
    results["centralized"] = {
        "test_acc": accuracy(cen, X_te, y_te), "test_auc": auc(cen, X_te, y_te),
        "history_acc": hist_c}
    results["federated"] = {
        "test_acc": accuracy(fed, X_te, y_te), "test_auc": auc(fed, X_te, y_te),
        "history_acc": hist_f}

    # ---- Experiment B: privacy (leakage regime) ----------------------------
    # Small training set so the network memorizes and the attack has signal.
    # The attack compares MEMBERS (used in training) against NON-MEMBERS drawn
    # from the SAME distribution and equal in size (a fair test — not the easy
    # held-out set), which is the correct way to measure membership leakage.
    rng = np.random.default_rng(7)
    pool = rng.permutation(len(y_tr))
    M = 60
    Xm, ym = X_tr[pool[:M]], y_tr[pool[:M]]          # members (trained on)
    Xn, yn = X_tr[pool[M:2 * M]], y_tr[pool[M:2 * M]]  # non-members (held out)
    small_clients = split_across_institutions(Xm, ym, N_INSTITUTIONS, rng)
    members = (Xm, ym)
    nonmembers = (Xn, yn)
    pcfg = dict(rounds=100, local_epochs=10, lr=0.05, l2=0.0, batch_size=8,
                seed=1, X_te=X_te, y_te=y_te)

    results["leakage_regime"] = []
    # no-DP first
    m0, _ = federated_train(make_model, small_clients, **pcfg)
    results["leakage_regime"].append({
        "noise_multiplier": 0.0, "epsilon": None,
        "test_acc": accuracy(m0, X_te, y_te),
        "mia_auc": membership_inference_auc(m0, members, nonmembers)})
    for nm in NOISE_LEVELS:
        md, _ = federated_train(make_model, small_clients, clip_norm=CLIP,
                                noise_multiplier=nm, **pcfg)
        results["leakage_regime"].append({
            "noise_multiplier": nm,
            "epsilon": gaussian_epsilon(nm, pcfg["rounds"], DELTA),
            "test_acc": accuracy(md, X_te, y_te),
            "mia_auc": membership_inference_auc(md, members, nonmembers)})

    with open(os.path.join(RESULTS, "results.json"), "w") as fh:
        json.dump(results, fh, indent=2)

    _print_summary(results)
    _make_plots(results)
    print(f"\nWrote results + plots to {RESULTS}/")


def _print_summary(r):
    print("=" * 56)
    print("EXPERIMENT A - utility (data stays at each institution)")
    print("-" * 56)
    print(f"{'Setting':<26}{'TestAcc':>10}{'TestAUC':>10}")
    c, f = r["centralized"], r["federated"]
    print(f"{'Centralized (pooled)':<26}{c['test_acc']:>10.3f}{c['test_auc']:>10.3f}")
    print(f"{'Federated (FedAvg)':<26}{f['test_acc']:>10.3f}{f['test_auc']:>10.3f}")
    print("  -> federated matches centralized, no raw data shared.\n")

    print("=" * 56)
    print("EXPERIMENT B - privacy (leakage regime + differential privacy)")
    print("-" * 56)
    print(f"{'Setting':<26}{'TestAcc':>9}{'MIA-AUC':>9}{'epsilon':>10}")
    for d in r["leakage_regime"]:
        if d["noise_multiplier"] == 0.0:
            name, eps = "Federated, NO DP", "inf"
        else:
            name = f"Fed+DP (noise={d['noise_multiplier']})"
            eps = f"{d['epsilon']:.1f}"
        print(f"{name:<26}{d['test_acc']:>9.3f}{d['mia_auc']:>9.3f}{eps:>10}")
    print("-" * 56)
    print("MIA-AUC ~0.5 = attacker no better than chance (private).")
    print("Higher MIA-AUC = the model leaks who was in its training set.")


def _make_plots(r):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Plot 1: utility over rounds
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(r["centralized"]["history_acc"], label="Centralized (pooled data)", lw=2)
    ax.plot(r["federated"]["history_acc"], label="Federated (FedAvg)", lw=2, ls="--")
    ax.set_xlabel("Training round"); ax.set_ylabel("Test accuracy")
    ax.set_title("Utility: data never leaves each institution,\n"
                 "yet federated learning tracks the centralized baseline")
    ax.legend(loc="lower right"); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(RESULTS, "utility.png"), dpi=130)
    plt.close(fig)

    # Plot 2: privacy/utility trade-off (leakage regime)
    lr_ = r["leakage_regime"]
    noise = [d["noise_multiplier"] for d in lr_]
    acc = [d["test_acc"] for d in lr_]
    mia = [d["mia_auc"] for d in lr_]

    fig, ax1 = plt.subplots(figsize=(7, 4.2))
    c1 = "tab:blue"
    ax1.set_xlabel("DP noise multiplier  (0 = no differential privacy)")
    ax1.set_ylabel("Test accuracy", color=c1)
    ax1.plot(noise, acc, "o-", color=c1, lw=2)
    ax1.tick_params(axis="y", labelcolor=c1); ax1.grid(alpha=0.3)

    ax2 = ax1.twinx(); c2 = "tab:red"
    ax2.set_ylabel("Membership-inference AUC (0.5 = private)", color=c2)
    ax2.plot(noise, mia, "s--", color=c2, lw=2)
    ax2.axhline(0.5, color=c2, alpha=0.4, lw=1)
    ax2.tick_params(axis="y", labelcolor=c2)

    ax1.set_title("Privacy / utility trade-off:\nadding DP noise collapses the "
                  "attack toward chance, accuracy degrades gracefully")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "privacy_utility.png"), dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
