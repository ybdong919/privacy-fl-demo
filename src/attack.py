#!/usr/bin/env python3
"""
attack.py - a simple membership inference attack (MIA).

A membership inference attack asks: given the released model and a record, can
an adversary tell whether that record was in the training set? A successful
attack is a concrete privacy leak - it reveals, e.g., that a specific patient
was part of a cancer cohort.

This implements the classic loss-threshold MIA: training members tend to have
lower loss than non-members when a model has memorized them. We report attack
AUC - 0.5 means the attacker does no better than a coin flip (good for
privacy); well above 0.5 means leakage.

Author: Yibo Dong
License: MIT
"""
from __future__ import annotations

import numpy as np


def per_example_loss(model, X, y):
    p = np.clip(model.predict_proba(X), 1e-7, 1 - 1e-7)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def membership_inference_auc(model, members, nonmembers):
    """Loss-threshold MIA. Returns attack AUC in [0, 1]; ~0.5 = no leakage.

    members    : (X, y) that WERE in training.
    nonmembers : (X, y) that were NOT (held out).
    """
    Xm, ym = members
    Xn, yn = nonmembers
    loss_m = per_example_loss(model, Xm, ym)
    loss_n = per_example_loss(model, Xn, yn)

    # Attacker scores membership as negative loss (low loss -> likely member).
    scores = np.concatenate([-loss_m, -loss_n])
    labels = np.concatenate([np.ones(len(loss_m)), np.zeros(len(loss_n))])

    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(scores) + 1)
    n_pos = labels.sum(); n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    return float((ranks[labels == 1].sum() - n_pos * (n_pos + 1) / 2)
                 / (n_pos * n_neg))
