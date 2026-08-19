#!/usr/bin/env python3
"""
model.py — small neural network implemented from scratch in NumPy, exposing a
flat-parameter interface so it can be dropped into federated averaging and
differentially-private training without any framework.

A single class `NeuralNet` covers both cases:
  * hidden=0  -> logistic regression (linear, convex; barely memorizes)
  * hidden>0  -> one-hidden-layer MLP (ReLU) with real capacity, which will
                 overfit small data and therefore leak membership — the regime
                 where differential privacy demonstrably matters.

The flat get_params/set_params interface is what lets the federated and DP
machinery treat any model as a single parameter vector (clip it, noise it,
average it) — the same abstraction real FL frameworks use.

Author: Yibo Dong
License: MIT
"""
from __future__ import annotations

import numpy as np


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


class NeuralNet:
    def __init__(self, n_features: int, hidden: int = 16, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.n_features = n_features
        self.hidden = hidden
        if hidden > 0:
            # He-ish initialisation
            self.W1 = rng.normal(0, np.sqrt(2.0 / n_features), (n_features, hidden))
            self.b1 = np.zeros(hidden)
            self.W2 = rng.normal(0, np.sqrt(2.0 / hidden), (hidden, 1))
            self.b2 = np.zeros(1)
        else:
            self.W2 = rng.normal(0, 0.01, (n_features, 1))
            self.b2 = np.zeros(1)

    # ---- flat parameter vector interface --------------------------------- #
    def get_params(self) -> np.ndarray:
        if self.hidden > 0:
            return np.concatenate([self.W1.ravel(), self.b1,
                                   self.W2.ravel(), self.b2])
        return np.concatenate([self.W2.ravel(), self.b2])

    def set_params(self, vec: np.ndarray) -> None:
        if self.hidden > 0:
            d, h = self.n_features, self.hidden
            i = 0
            self.W1 = vec[i:i + d * h].reshape(d, h); i += d * h
            self.b1 = vec[i:i + h];                   i += h
            self.W2 = vec[i:i + h].reshape(h, 1);     i += h
            self.b2 = vec[i:i + 1]
        else:
            d = self.n_features
            self.W2 = vec[:d].reshape(d, 1)
            self.b2 = vec[d:d + 1]

    def n_params(self) -> int:
        return len(self.get_params())

    # ---- forward / predict ----------------------------------------------- #
    def _forward(self, X):
        if self.hidden > 0:
            z1 = X @ self.W1 + self.b1
            a1 = np.maximum(0, z1)               # ReLU
            logits = (a1 @ self.W2 + self.b2).ravel()
            return logits, a1
        logits = (X @ self.W2 + self.b2).ravel()
        return logits, None

    def predict_proba(self, X) -> np.ndarray:
        logits, _ = self._forward(X)
        return sigmoid(logits)

    # ---- one step of local SGD ------------------------------------------- #
    def local_train(self, X, y, *, epochs, lr, l2, batch_size, rng):
        n = len(y)
        for _ in range(epochs):
            idx = rng.permutation(n)
            for start in range(0, n, batch_size):
                bi = idx[start:start + batch_size]
                Xb, yb = X[bi], y[bi]
                logits, a1 = self._forward(Xb)
                p = sigmoid(logits)
                dlogit = (p - yb) / len(bi)       # d loss / d logits
                if self.hidden > 0:
                    gW2 = a1.T @ dlogit[:, None] + l2 * self.W2
                    gb2 = np.array([dlogit.sum()])
                    da1 = dlogit[:, None] @ self.W2.T
                    dz1 = da1 * (a1 > 0)
                    gW1 = Xb.T @ dz1 + l2 * self.W1
                    gb1 = dz1.sum(axis=0)
                    self.W1 -= lr * gW1; self.b1 -= lr * gb1
                    self.W2 -= lr * gW2; self.b2 -= lr * gb2
                else:
                    gW = Xb.T @ dlogit[:, None] + l2 * self.W2
                    gb = np.array([dlogit.sum()])
                    self.W2 -= lr * gW; self.b2 -= lr * gb
