#!/usr/bin/env python3
"""
federated.py - federated averaging (FedAvg) and client-level differential
privacy, implemented on top of a pluggable model exposing a flat parameter
vector (see model.py).

Three settings, same task:

    1. CENTRALIZED   - all data pooled (privacy-violating utility upper bound).
    2. FEDERATED     - data stays put; only model parameters are averaged.
    3. FED + DP      - federated, plus per-client update clipping and calibrated
                       Gaussian noise -> a formal (epsilon, delta) guarantee.

Because the model is manipulated purely as a parameter vector, the same
clip/noise/average code works whether the model is logistic regression or a
neural network.

Author: Yibo Dong
License: MIT
"""
from __future__ import annotations

import numpy as np


def accuracy(model, X, y) -> float:
    return float(np.mean((model.predict_proba(X) >= 0.5).astype(int) == y))


def auc(model, X, y) -> float:
    p = model.predict_proba(X)
    order = np.argsort(p)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(p) + 1)
    n_pos = y.sum(); n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


# --------------------------------------------------------------------------- #
#  Differential privacy on a client's flat update vector
# --------------------------------------------------------------------------- #
def privatize_update(update, *, clip_norm, noise_multiplier, rng):
    """Clip the update to L2 norm clip_norm (bounding a single client's
    influence - the sensitivity), then add Gaussian noise with standard
    deviation noise_multiplier * clip_norm. Standard DP-SGD mechanism."""
    norm = np.linalg.norm(update)
    update = update * min(1.0, clip_norm / (norm + 1e-12))
    if noise_multiplier > 0:
        update = update + rng.normal(0.0, noise_multiplier * clip_norm,
                                     size=update.shape)
    return update


def gaussian_epsilon(noise_multiplier, rounds, delta):
    """Transparent analytic (epsilon, delta) bound for the Gaussian mechanism
    composed over `rounds` rounds:
        eps_round = sqrt(2 ln(1.25/delta)) / noise_multiplier
        eps_total = eps_round * sqrt(rounds)
    Illustrative (not a tight RDP accountant) - meant to show the trade-off,
    not to certify a deployment."""
    if noise_multiplier <= 0:
        return float("inf")
    eps_round = np.sqrt(2.0 * np.log(1.25 / delta)) / noise_multiplier
    return float(eps_round * np.sqrt(rounds))


# --------------------------------------------------------------------------- #
#  Training loops
# --------------------------------------------------------------------------- #
def federated_train(make_model, clients, *, rounds, local_epochs, lr, l2,
                    batch_size, clip_norm=None, noise_multiplier=0.0,
                    seed=0, X_te=None, y_te=None):
    """FedAvg over clients (list of (X, y)); DP when clip_norm is set.
    make_model is a zero-arg factory returning a fresh model."""
    rng = np.random.default_rng(seed)
    global_model = make_model()
    theta = global_model.get_params()
    sizes = np.array([len(y) for _, y in clients], dtype=float)
    weights = sizes / sizes.sum()

    history = []
    for _ in range(rounds):
        agg = np.zeros_like(theta)
        for (X, y), cw in zip(clients, weights):
            local = make_model()
            local.set_params(theta.copy())
            local.local_train(X, y, epochs=local_epochs, lr=lr, l2=l2,
                              batch_size=batch_size, rng=rng)
            update = local.get_params() - theta
            if clip_norm is not None:
                update = privatize_update(
                    update, clip_norm=clip_norm,
                    noise_multiplier=noise_multiplier, rng=rng)
            agg += cw * update
        theta = theta + agg
        if X_te is not None:
            global_model.set_params(theta)
            history.append(accuracy(global_model, X_te, y_te))

    global_model.set_params(theta)
    return global_model, history


def centralized_train(make_model, X, y, *, rounds, local_epochs, lr, l2,
                      batch_size, seed=0, X_te=None, y_te=None):
    """Pool all data and train (privacy-violating upper bound)."""
    rng = np.random.default_rng(seed)
    model = make_model()
    history = []
    for _ in range(rounds):
        model.local_train(X, y, epochs=local_epochs, lr=lr, l2=l2,
                         batch_size=batch_size, rng=rng)
        if X_te is not None:
            history.append(accuracy(model, X_te, y_te))
    return model, history
