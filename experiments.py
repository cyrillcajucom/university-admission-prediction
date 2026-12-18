"""Extra experiment for the report: how much do the scores depend on which students land in the test set?

Run:  python experiments.py      (takes a few minutes)

It repeats the whole split, scale, train and test routine with 100 different random seeds.
Nothing here changes the submitted models. It only shows how much luck is in one test score.
"""
import json

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

import pipeline as ml

X, chance = ml.load_data(ml.DATA)
y = ml.make_target(chance)
runs = {n: {"accuracy": [], "f1": [], "auc": []} for n in ml.NAMES}
near, far = [], []  # mistakes on students close to the 0.7 cutoff, and on everyone else
for seed in range(100):
    parts = ml.split(X, y, seed=seed)
    (X_train, y_train), (X_test, y_test) = parts["train"], parts["test"]
    scaler = StandardScaler().fit(X_train)
    for n in ml.NAMES:
        prob = ml.make_model(n).set_params(n_jobs=None).fit(scaler.transform(X_train), y_train) \
            .predict_proba(scaler.transform(X_test))[:, 1]
        pred = (prob >= 0.5).astype(int)
        for key, value in (("accuracy", accuracy_score(y_test, pred)), ("f1", f1_score(y_test, pred)),
                           ("auc", roc_auc_score(y_test, prob))):
            runs[n][key].append(value)
        if n == "Logistic Regression":
            wrong, close = pred != y_test, (chance.loc[y_test.index] - ml.CUTOFF).abs() <= 0.0501
            near.extend(wrong[close])
            far.extend(wrong[~close])

targets = {"accuracy": 0.85, "f1": 0.85, "auc": 0.92}
a, b = (np.array(runs[n]["accuracy"]) for n in ml.NAMES)
out = {
    "models": {n: {k: {"mean": float(np.mean(v)), "std": float(np.std(v)), "min": min(v), "max": max(v),
                       "target_met": int(sum(x >= targets[k] - 1e-9 for x in v))} for k, v in r.items()}
               for n, r in runs.items()},
    "wins": {"Logistic Regression": int((a > b + 1e-9).sum()), "Random Forest": int((b > a + 1e-9).sum()),
             "Tie": int(np.isclose(a, b).sum())},
    "mistake_rate": {"near_cutoff": float(np.mean(near)), "elsewhere": float(np.mean(far)),
                     "near_share": len(near) / (len(near) + len(far))},
}
(ml.MODELS / "experiments.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

fig, axes = plt.subplots(2, 1, figsize=(6, 4), sharex=True, sharey=True)
for ax, n in zip(axes, ml.NAMES):
    acc = np.array(runs[n]["accuracy"])
    ax.hist(acc, bins=np.arange(0.745, 0.966, 0.01), color=ml.MODEL_COLOR[n], rwidth=0.9)
    ax.axvline(0.85, color=ml.SOFT, linewidth=1, linestyle="--")
    ax.set(title=f"{n}: mean {acc.mean():.3f}", ylabel="Splits")
axes[0].text(0.848, axes[0].get_ylim()[1], "85% target", ha="right", va="top", fontsize=8, color=ml.SOFT)
axes[1].set_xlabel("Test accuracy")
ml.save(fig, "splits")
print(json.dumps(out, indent=2))
