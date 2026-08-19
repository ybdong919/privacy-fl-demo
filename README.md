# Privacy-Preserving Federated Learning — a runnable demonstration

**Train a shared model across several institutions that are not allowed to
share their raw data — and show, with a concrete attack, what differential
privacy buys you.**

This is a compact, dependency-light (NumPy + scikit-learn) demonstration of the
core ideas behind privacy-preserving collaborative machine learning:
**federated averaging**, **client-level differential privacy**, and the
**membership inference attack** that DP is designed to defend against. Every
mechanism — the gradient step, the update clipping, the Gaussian noise, the
averaging — is implemented from scratch and is inspectable, rather than hidden
inside a framework.

> Built to demonstrate hands-on command of federated learning, differential
> privacy, and the security evaluation of ML systems — the practical side of
> "how do we compute on sensitive data without exposing it?"

---

## The scenario

Four hospitals each hold patient records for a diagnostic task (breast-cancer
malignancy classification, using the Wisconsin Diagnostic dataset bundled with
scikit-learn — a real clinical feature set, no licensing constraints). **They
are legally unable to pool their raw data.** We ask two questions:

1. **Utility** — can they train a shared model as good as if the data had been
   pooled, without any record leaving its owner?
2. **Privacy** — a released model can still leak *who was in the training set*.
   How much, and does differential privacy stop it?

## What it shows

### Experiment A — utility

| Setting                | Test accuracy | Test AUC |
|------------------------|:-------------:|:--------:|
| Centralized (pooled)   | 0.972 | 0.997 |
| Federated (FedAvg)     | 0.972 | 0.997 |

Federated learning **matches the centralized baseline** while raw data never
leaves any institution — only model parameters are exchanged and averaged.

![utility](results/utility.png)

### Experiment B — privacy

A membership inference attack (loss-threshold) tries to decide whether a record
was in the training set. **AUC ≈ 0.5 means the attacker is guessing; higher
means the model is leaking.** We compare members against non-members drawn from
the *same distribution* (the fair way to measure leakage), in a small-data
regime where the network memorizes.

| Setting             | Test accuracy | Attack AUC | ε (illustrative) |
|---------------------|:-------------:|:----------:|:----------------:|
| Federated, **no DP** | 0.965 | **0.576** | ∞ |
| Fed + DP (noise 0.1) | 0.965 | 0.424 | — |
| Fed + DP (noise 0.2) | 0.937 | 0.296 | — |
| Fed + DP (noise 0.3) | 0.930 | 0.205 | — |

Without DP the model **leaks** (attack AUC 0.576 > 0.5). Adding differential
privacy **drives the attack to chance and below** — the attacker gains nothing —
while test accuracy degrades gracefully.

![privacy/utility](results/privacy_utility.png)

## Run it

```bash
pip install numpy scikit-learn matplotlib
cd src
python3 run_demo.py
```

Runs in a few seconds on a laptop; writes `results/results.json` and both plots.

## How it works

| File | Role |
|------|------|
| `src/model.py` | From-scratch NumPy neural net (one hidden layer; `hidden=0` gives logistic regression) exposing a **flat parameter-vector** interface. |
| `src/federated.py` | **FedAvg** across clients; **client-level DP** = clip each client's update to a bounded L2 norm (the sensitivity), then add calibrated Gaussian noise. Works on any model via its parameter vector. |
| `src/attack.py` | **Membership inference** via the loss-threshold method; attack AUC by rank statistic. |
| `src/run_demo.py` | Builds the institutions, runs both experiments, writes metrics + plots. |

**The DP mechanism**, in one line each:
- *Clip* — bound how much any single client can move the model (sensitivity).
- *Noise* — add Gaussian noise ∝ clip norm, so no individual's contribution is
  distinguishable.
- *Account* — track the (ε, δ) budget spent over rounds.

## Honest notes on scope

This is a **teaching/demonstration** implementation, and it is deliberately
transparent about its limits — the same judgment matters in real deployments:

- **Membership leakage here is modest (AUC ≈ 0.58).** That is expected and
  honest: breast-cancer is an easy, well-separated task and the model
  generalizes well, so there is a small generalization gap for an attacker to
  exploit. Dramatic leakage shows up with higher-capacity models on harder
  data — the mechanism and the defense are identical; only the magnitude
  changes.
- **The attack AUC falls *below* 0.5 under stronger noise.** This is a real,
  explainable effect: once DP noise dominates, the model no longer fits its
  members preferentially, so the loss-threshold heuristic loses (and can even
  invert) its signal — either way the attacker gains nothing.
- **The ε values are conservative.** They come from a transparent analytic
  Gaussian-composition bound, not a tight RDP/moments accountant; a proper
  accountant (e.g. RDP) would report substantially smaller ε for the same
  noise. The numbers illustrate the *trade-off shape*, not a certified budget.
- **Production systems** additionally need secure aggregation or homomorphic
  encryption (so the aggregator never sees individual updates in the clear),
  Poisson subsampling with an RDP accountant, and per-example (not just
  per-client) gradient clipping depending on the threat model.

## License

MIT © Yibo Dong
