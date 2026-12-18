"""University admission prediction: check the data, train both models, score them, draw charts.

Run:  python pipeline.py      (takes under a minute)

Everything is saved in models/ (scaler, trained models, metrics.json) and static/charts/.
app.py uses the same functions, so the website and this script always agree.
"""
import json
import warnings
from datetime import datetime
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # draw charts to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, log_loss, precision_score, recall_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_validate, learning_curve, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).parent
DATA = HERE / "dataset" / "admission_data.csv"
UPLOAD = HERE / "dataset" / "uploaded.csv"  # a dataset uploaded through the website, if any
MODELS = HERE / "models"
CHARTS = HERE / "static" / "charts"

CHANCE = "Chance of Admit"
TARGET = "Admit_Class"
CUTOFF = 0.7      # Chance of Admit at or above this counts as admitted
SEED = 42
NAMES = ["Logistic Regression", "Random Forest"]
MIN_PER_CLASS = 30  # fewer students than this in a class and the three parts and five folds get too small

# The 7 features, in training order: lowest and highest allowed value, and the step of the input box
FIELDS = {
    "GRE Score": (260, 340, 1), "TOEFL Score": (0, 120, 1), "University Rating": (1, 5, 1), "SOP": (1, 5, 0.5),
    "LOR": (1, 5, 0.5), "CGPA": (0, 10, 0.01), "Research": (0, 1, 1),
}
FEATURES = list(FIELDS)
WHOLE = [f for f, (_, _, step) in FIELDS.items() if step == 1]  # these must be whole numbers


# ---------------------------------------------------------------- data

def active_dataset():
    return UPLOAD if UPLOAD.exists() else DATA


def check_rows(df):
    """Turn the 7 columns into numbers. Returns them with a list of problems per row ('' means the row is fine)."""
    X = df[FEATURES].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    problems = pd.Series("", index=X.index)
    for f, (low, high, _) in FIELDS.items():
        blank = X[f].isna()
        outside = ~blank & ~X[f].between(low, high)
        problems[blank] += f"{f} is missing or not a number. "
        problems[outside] += f"{f} must be {low} to {high}. "
        if f in WHOLE:
            problems[~blank & ~outside & (X[f] % 1 != 0)] += f"{f} must be a whole number. "
    return X, problems.str.strip()


def read_csv(source):
    """Read a CSV and check that the 7 feature columns are there, once each."""
    try:
        df = pd.read_csv(source)
    except (ValueError, pd.errors.ParserError) as error:
        raise ValueError("It could not be read as a CSV file.") from error
    df.columns = df.columns.astype(str).str.strip()  # the original file has a space after "LOR" and "Chance of Admit"
    missing = [f for f in FEATURES if f not in df.columns]
    if missing:
        raise ValueError(f"These columns are missing: {', '.join(missing)}.")
    if df.empty or df.columns.duplicated().any():
        raise ValueError("It has no rows, or has the same column twice.")
    return df


def load_data(path=None):
    """Return the 7 features X and the Chance of Admit column. Raises ValueError if unusable."""
    df = read_csv(path or active_dataset())
    if CHANCE not in df.columns:
        raise ValueError(f'The "{CHANCE}" column is missing.')
    X, problems = check_rows(df)
    chance = pd.to_numeric(df[CHANCE], errors="coerce")
    problems[~chance.between(0, 1)] += f" {CHANCE} must be 0 to 1."
    bad = problems[problems != ""]
    if len(bad):
        raise ValueError(f"{len(bad)} rows have problems. First one, data row {bad.index[0] + 1}: {bad.iloc[0].strip()}")
    y = make_target(chance)
    if min(y.sum(), (y == 0).sum()) < MIN_PER_CLASS:
        raise ValueError(f"It needs at least {MIN_PER_CLASS} admitted and {MIN_PER_CLASS} not-admitted students.")
    return X, chance


def fingerprint(X, chance):
    """Changes when the dataset changes, so the website can tell that the models are out of date."""
    return f"{len(X)} rows, total {X.sum().sum() + chance.sum():.2f}"


def make_target(chance):
    return (chance >= CUTOFF).astype(int).rename(TARGET)


def split(X, y, test_size=0.20, val_size=0.15, seed=SEED):
    """Stratified three-way split. Both sizes are shares of the whole dataset (500 rows gives 325/75/100)."""
    n_test, n_val = round(len(X) * test_size), round(len(X) * val_size)
    X_rest, X_test, y_rest, y_test = train_test_split(X, y, test_size=n_test, random_state=seed, stratify=y)
    X_train, X_val, y_train, y_val = train_test_split(X_rest, y_rest, test_size=n_val, random_state=seed, stratify=y_rest)
    return {"train": (X_train, y_train), "val": (X_val, y_val), "test": (X_test, y_test)}


# ---------------------------------------------------------------- models

def make_model(name):
    if name == "Logistic Regression":
        return LogisticRegression(C=1.0, max_iter=1000, random_state=SEED)
    return RandomForestClassifier(n_estimators=100, max_depth=5, min_samples_split=10, random_state=SEED, n_jobs=-1)


def model_file(name):
    return MODELS / f"{name.lower().replace(' ', '_')}.joblib"


def folds():
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)


def scores(y, prob):
    pred = (prob >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel().tolist()
    return {"accuracy": accuracy_score(y, pred), "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred), "f1": f1_score(y, pred), "auc": roc_auc_score(y, prob),
            "tn": tn, "fp": fp, "fn": fn, "tp": tp}


def pushes(model, x):
    """How far each feature moved one scaled student from the average prediction (+ toward admitted).

    Logistic Regression: coefficient times scaled value. Random Forest: the change in the share of admitted
    students at each split on the student's path, averaged over the trees. Both add up exactly to the prediction.
    """
    if isinstance(model, LogisticRegression):
        return pd.Series(model.coef_[0] * x[0], index=FEATURES)
    total = np.zeros(len(FEATURES))
    for tree in model.estimators_:
        path = tree.decision_path(x).indices
        np.add.at(total, tree.tree_.feature[path[:-1]], np.diff(tree.tree_.value[path, 0, 1]))
    return pd.Series(total / len(model.estimators_), index=FEATURES)


def loss_curve(name, model, x_train, y_train, x_val, y_val):
    """Log loss after each solver step (Logistic Regression) or each added tree (Random Forest)."""
    train, val = [], []
    if name == "Logistic Regression":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)  # stopping early is the point here
            for steps in range(1, 16):
                m = make_model(name).set_params(max_iter=steps).fit(x_train, y_train)
                train.append(log_loss(y_train, m.predict_proba(x_train)))
                val.append(log_loss(y_val, m.predict_proba(x_val)))
    else:
        for x, y, out in ((x_train, y_train, train), (x_val, y_val, val)):
            trees = np.cumsum([t.predict_proba(x)[:, 1] for t in model.estimators_], axis=0)
            out.extend(log_loss(y, p / (i + 1)) for i, p in enumerate(trees))
    return {"train": train, "val": val}


def train_all(step=lambda percent, message: None, test_size=0.20, val_size=0.15):
    """Train, score and save both models. step(percent, message) reports progress."""
    step(2, "Loading and checking the data")
    X, chance = load_data()
    y = make_target(chance)
    parts = split(X, y, test_size, val_size)
    (X_train, y_train), (X_test, y_test) = parts["train"], parts["test"]
    MODELS.mkdir(exist_ok=True)
    CHARTS.mkdir(parents=True, exist_ok=True)

    step(6, "Fitting the scaler on the training students only")
    scaler = StandardScaler().fit(X_train)
    x = {part: scaler.transform(rows) for part, (rows, _) in parts.items()}

    metrics = {
        "trained_at": datetime.now().strftime("%d %B %Y, %H:%M"),
        "dataset": active_dataset().name,
        "fingerprint": fingerprint(X, chance),
        "data": {"rows": len(X), "admitted": int(y.sum()), "missing": int(X.isna().sum().sum()),
                 "duplicates": int(X.assign(c=chance).duplicated().sum()),
                 "parts": {p: {"rows": len(rows), "admitted": int(labels.sum())} for p, (rows, labels) in parts.items()}},
        # a typical admitted and not-admitted student, shown next to each prediction
        "medians": {f: [float(X_train.loc[y_train == c, f].median()) for c in (0, 1)] for f in FEATURES},
        "seen": {f: [float(X_train[f].min()), float(X_train[f].max())] for f in FEATURES},
        "models": {},
    }
    models, probs, losses, learning = {}, {}, {}, {}
    for i, name in enumerate(NAMES):
        start = 10 + i * 35
        step(start, f"{name}: 5-fold cross-validation")
        pipe = make_pipeline(StandardScaler(), make_model(name))  # the scaler is refitted inside every fold
        cv = cross_validate(pipe, X_train, y_train, cv=folds(), scoring=("accuracy", "f1", "roc_auc"))

        step(start + 10, f"{name}: training")
        model = models[name] = make_model(name).fit(x["train"], y_train)
        probs[name] = {p: model.predict_proba(x[p])[:, 1] for p in parts}

        step(start + 15, f"{name}: loss and learning curves")
        losses[name] = loss_curve(name, model, x["train"], y_train, x["val"], parts["val"][1])
        sizes, fit, check = learning_curve(pipe, X_train, y_train, cv=folds(), scoring="accuracy",
                                           train_sizes=np.linspace(0.2, 1, 7), shuffle=True, random_state=SEED)
        learning[name] = (sizes, fit, check)

        weight = model.coef_[0] if name == "Logistic Regression" else model.feature_importances_
        metrics["models"][name] = {
            **{p: scores(labels, probs[name][p]) for p, (_, labels) in parts.items()},
            "cv": {k: {"folds": cv[f"test_{s}"].tolist(), "mean": float(cv[f"test_{s}"].mean()),
                       "std": float(cv[f"test_{s}"].std())}
                   for k, s in (("accuracy", "accuracy"), ("f1", "f1"), ("auc", "roc_auc"))},
            "importance": {f: float(w) for f, w in zip(FEATURES, weight)},
        }

    # Pick the main model on TRAINING results (cross-validated accuracy), so the test set stays a fair exam
    metrics["best"] = max(NAMES, key=lambda n: metrics["models"][n]["cv"]["accuracy"]["mean"])

    # 6 test students for the demo buttons: 3 admitted, then 3 not admitted
    test = X_test.assign(**{CHANCE: chance.loc[X_test.index]})
    pd.concat([test[y_test == 1].head(3), test[y_test == 0].head(3)]).to_csv(MODELS / "sample_students.csv", index=False)
    # every test student, so anyone can upload this file on the Predict page and check the scores
    test.to_csv(MODELS / "test_students.csv", index=False)

    step(82, "Drawing the charts")
    draw_eda(X, chance)
    draw_results(metrics, parts, probs, losses, learning)
    step(97, "Saving the scaler and both models")
    joblib.dump(scaler, MODELS / "scaler.joblib")
    for name, model in models.items():
        joblib.dump(model, model_file(name))
    (MODELS / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    step(100, "Done")
    return metrics


# ---------------------------------------------------------------- charts

BLUE, ORANGE, AQUA, VIOLET, GRAY, INK, SOFT = "#257de0", "#f47230", "#00b894", "#6a4ce2", "#a9b3bd", "#1c2733", "#5d6b78"
MODEL_COLOR = {"Logistic Regression": BLUE, "Random Forest": ORANGE}
CLASS_COLOR = {"Not admitted": GRAY, "Admitted": VIOLET}
PART_LABEL = {"train": "Training", "val": "Validation", "test": "Test"}
plt.rcParams.update({
    "font.family": ["Arial", "DejaVu Sans"], "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#b8c1ca",
    "axes.labelcolor": SOFT, "text.color": INK, "xtick.color": SOFT, "ytick.color": SOFT, "axes.grid": True,
    "grid.color": "#e6eaee", "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False,
    "lines.linewidth": 2, "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight",
})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(CHARTS / f"{name}.png")
    plt.close(fig)


def bar_labels(ax, bars, fmt="{:.3f}"):
    ax.bar_label(bars, labels=[fmt.format(b.get_height()) for b in bars], padding=2, fontsize=8, color=INK)


def draw_eda(X, chance):
    y = make_target(chance)
    group = y.map({0: "Not admitted", 1: "Admitted"})

    # How many students in each class
    fig, ax = plt.subplots(figsize=(6, 3.2))
    counts = [int((y == 0).sum()), int(y.sum())]
    bars = ax.bar(list(CLASS_COLOR), counts, color=list(CLASS_COLOR.values()), width=0.5)
    ax.bar_label(bars, labels=[f"{c} ({c / len(y):.0%})" for c in counts], padding=3, color=INK)
    ax.set_ylabel("Students")
    ax.margins(y=0.12)
    ax.grid(axis="x", visible=False)
    save(fig, "eda_target")

    # Where the 0.7 cutoff falls
    fig, ax = plt.subplots(figsize=(6, 3.2))
    bins = np.arange(0, 1.0001, 0.02) - 0.0001  # edges just under round values, so 0.70 falls on the admitted side
    for label, color in CLASS_COLOR.items():
        ax.hist(chance[group == label], bins=bins, color=color, label=label)
    ax.axvline(CUTOFF, color=INK, linewidth=1.2, linestyle="--")
    ax.text(CUTOFF - 0.01, ax.get_ylim()[1] * 0.97, "cutoff 0.7", ha="right", va="top", fontsize=8)
    ax.set(xlabel="Chance of Admit", ylabel="Students", xlim=(chance.min() - 0.03, 1))
    ax.legend(loc="upper left")
    save(fig, "eda_chance")

    # Score distributions by class
    for f, name, width in (("GRE Score", "eda_gre", 2), ("TOEFL Score", "eda_toefl", 1), ("CGPA", "eda_cgpa", 0.1)):
        fig, ax = plt.subplots(figsize=(6, 3.2))
        bins = np.arange(X[f].min() - width / 2, X[f].max() + width, width)
        for label, color in CLASS_COLOR.items():
            values = X.loc[group == label, f]
            ax.hist(values, bins=bins, alpha=0.65, color=color, label=f"{label} (mean {values.mean():.{0 if width >= 1 else 2}f})")
        ax.set(xlabel=f, ylabel="Students")
        ax.legend(loc="upper left", fontsize=8)
        ax.margins(y=0.2)
        save(fig, name)

    # Features that move together
    fig, ax = plt.subplots(figsize=(6.4, 5))
    table = X.assign(**{CHANCE: chance}).corr()
    sns.heatmap(table, annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1, ax=ax, linewidths=1, linecolor="white",
                annot_kws={"fontsize": 8}, cbar_kws={"label": "Correlation"})
    ax.grid(False)
    save(fig, "eda_heatmap")

    # Correlation with the target
    corr = X.corrwith(y).sort_values()
    fig, ax = plt.subplots(figsize=(6, 3))
    bars = ax.barh(corr.index, corr, height=0.62, color=BLUE)
    ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=8, color=INK)
    ax.set_xlabel("Correlation with Admit_Class")
    ax.margins(x=0.1)
    ax.grid(axis="y", visible=False)
    save(fig, "eda_corr_target")

    # Boxplots by class
    fig, axes = plt.subplots(2, 3, figsize=(7, 4.6))
    for ax, f in zip(axes.flat, FEATURES):  # the first six; Research has its own chart
        box = ax.boxplot([X.loc[y == c, f] for c in (0, 1)], widths=0.55, patch_artist=True,
                         medianprops={"color": INK, "linewidth": 1.6}, flierprops={"markersize": 3, "markeredgecolor": SOFT})
        for patch, color in zip(box["boxes"], CLASS_COLOR.values()):
            patch.set(facecolor=color, edgecolor=INK, linewidth=0.8)
        ax.set_xticks([1, 2], ["Not\nadmitted", "Admitted"])
        ax.set_title(f)
        ax.tick_params(labelsize=8)
        ax.grid(axis="x", visible=False)
    save(fig, "eda_boxplots")

    # Admission rate by research and by university rating
    for f, name, labels, xlabel in (("Research", "eda_research", {0: "No research", 1: "Research"}, ""),
                                    ("University Rating", "eda_rating", {}, "University rating")):
        rate = y.groupby(X[f]).agg(["mean", "size"])
        fig, ax = plt.subplots(figsize=(6, 3.2))
        bars = ax.bar([labels.get(int(v), str(int(v))) for v in rate.index], 100 * rate["mean"], color=VIOLET, width=0.5)
        ax.bar_label(bars, labels=[f"{m:.0%}\n(of {n:.0f})" for m, n in rate.to_numpy()], padding=3, fontsize=8, color=INK)
        ax.set(xlabel=xlabel, ylabel="Admitted (%)", ylim=(0, 119))
        ax.set_yticks(range(0, 101, 20))
        ax.grid(axis="x", visible=False)
        save(fig, name)

    # Two scores at a time
    fig, axes = plt.subplots(1, 2, figsize=(7, 3.4), sharey=True)
    for ax, f in zip(axes, ("GRE Score", "TOEFL Score")):
        for label, color in CLASS_COLOR.items():
            rows = X[group == label]
            ax.scatter(rows[f], rows["CGPA"], s=14, color=color, alpha=0.75, linewidth=0, label=label)
        ax.set_xlabel(f)
    axes[0].set_ylabel("CGPA")
    axes[0].legend(fontsize=8, loc="upper left")
    save(fig, "eda_scatter")


def draw_results(metrics, parts, probs, losses, learning):
    M = metrics["models"]
    pair = (np.arange(2) - 0.5) * 0.38  # side-by-side bar offsets

    # Accuracy on every part
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    for i, n in enumerate(NAMES):
        vals = [M[n]["train"]["accuracy"], M[n]["cv"]["accuracy"]["mean"], M[n]["val"]["accuracy"], M[n]["test"]["accuracy"]]
        bar_labels(ax, ax.bar(np.arange(4) + pair[i], vals, 0.36, color=MODEL_COLOR[n], label=n))
    ax.axhline(0.85, color=SOFT, linewidth=1, linestyle="--")
    ax.text(3.5, 0.85, "85%\ntarget", fontsize=8, color=SOFT, va="center")
    ax.set_xticks(range(4), ["Training", "5-fold CV", "Validation", "Test"])
    ax.set(ylim=(0, 1.25), ylabel="Accuracy")
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.legend(ncol=2, loc="upper left")
    ax.grid(axis="x", visible=False)
    save(fig, "accuracy")

    # Precision, recall and F1 on the test set
    fig, ax = plt.subplots(figsize=(6, 3.2))
    for i, n in enumerate(NAMES):
        bar_labels(ax, ax.bar(np.arange(3) + pair[i], [M[n]["test"][k] for k in ("precision", "recall", "f1")], 0.36,
                              color=MODEL_COLOR[n], label=n))
    ax.set_xticks(range(3), ["Precision", "Recall", "F1"])
    ax.set(ylim=(0, 1.25), ylabel="Test score")
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.legend(ncol=2, loc="upper left")
    ax.grid(axis="x", visible=False)
    save(fig, "precision_recall_f1")

    # Confusion matrices
    fig, axes = plt.subplots(2, 3, figsize=(7, 4.6))
    for row, n in zip(axes, NAMES):
        for ax, (p, label) in zip(row, PART_LABEL.items()):
            s = M[n][p]
            cells = np.array([[s["tn"], s["fp"]], [s["fn"], s["tp"]]])
            sns.heatmap(cells / cells.sum(axis=1, keepdims=True), annot=cells, fmt="d", cmap="Blues", vmin=0, vmax=1,
                        cbar=False, ax=ax, linewidths=2, linecolor="white", annot_kws={"fontsize": 12},
                        xticklabels=["No", "Yes"], yticklabels=["No", "Yes"])
            ax.set_title(f"{label}", fontsize=9)
            ax.set(xlabel="Predicted admitted", ylabel="Actually admitted" if p == "train" else "")
        row[0].annotate(n, (-0.42, 0.5), xycoords="axes fraction", rotation=90, va="center", ha="center", fontsize=10,
                        weight="bold", color=MODEL_COLOR[n])
    save(fig, "confusion")

    # ROC curves
    fig, ax = plt.subplots(figsize=(5, 4))
    for n in NAMES:
        fpr, tpr, _ = roc_curve(parts["test"][1], probs[n]["test"])
        ax.plot(fpr, tpr, color=MODEL_COLOR[n], label=f'{n} (AUC {M[n]["test"]["auc"]:.3f})')
    ax.plot([0, 1], [0, 1], "--", color=GRAY, linewidth=1.2, label="Random guessing (AUC 0.500)")
    ax.set(xlabel="Share of not-admitted students wrongly accepted", ylabel="Share of admitted students found")
    ax.legend(loc="lower right")
    save(fig, "roc")

    # Training and validation loss
    fig, axes = plt.subplots(1, 2, figsize=(7, 3), sharey=True)
    for ax, n, xlabel in zip(axes, NAMES, ("Solver steps", "Number of trees")):
        for key, label, style in (("train", "Training loss", "-"), ("val", "Validation loss", "--")):
            ax.plot(range(1, len(losses[n][key]) + 1), losses[n][key], style, label=label,
                    color=MODEL_COLOR[n] if key == "train" else INK)
        ax.set(title=n, xlabel=xlabel)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("Log loss (lower is better)")
    axes[0].set_ylim(0, 0.75)
    save(fig, "loss_curve")

    # Learning curves
    fig, axes = plt.subplots(1, 2, figsize=(7, 3), sharey=True)
    for ax, n in zip(axes, NAMES):
        sizes, fit, check = learning[n]
        ax.plot(sizes, fit.mean(axis=1), "o-", markersize=4, color=MODEL_COLOR[n], label="Training accuracy")
        ax.plot(sizes, check.mean(axis=1), "o--", markersize=4, color=INK, label="Cross-validated accuracy")
        ax.fill_between(sizes, check.mean(axis=1) - check.std(axis=1), check.mean(axis=1) + check.std(axis=1), color=GRAY, alpha=0.3)
        ax.set(title=n, xlabel="Training students")
        ax.legend(fontsize=8, loc="lower right")
    axes[0].set(ylabel="Accuracy", ylim=(0.7, 1.0))
    save(fig, "learning_curve")

    # Feature importance: all 7, strongest first
    fig, axes = plt.subplots(1, 2, figsize=(7, 3))
    for ax, n, xlabel in zip(axes, NAMES, ("Coefficient on the scaled feature", "Importance (all 7 add up to 1)")):
        weight = pd.Series(M[n]["importance"])
        weight = weight[weight.abs().sort_values().index]
        bars = ax.barh(weight.index, weight, color=MODEL_COLOR[n], height=0.62)
        ax.bar_label(bars, fmt="%.2f" if n == "Logistic Regression" else "%.3f", fontsize=8, padding=3, color=INK)
        ax.axvline(0, color=SOFT, linewidth=0.8)
        ax.set(title=n, xlabel=xlabel)
        ax.tick_params(axis="y", labelsize=8)
        ax.grid(axis="y", visible=False)
        ax.margins(x=0.18)
    save(fig, "importance")


if __name__ == "__main__":
    result = train_all(lambda percent, message: print(f"{percent:>3}%  {message}"))
    print("\nStudents:", {p: d["rows"] for p, d in result["data"]["parts"].items()})
    for name in NAMES:
        m = result["models"][name]
        print(f'\n{name}: 5-fold CV accuracy {m["cv"]["accuracy"]["mean"]:.4f} +/- {m["cv"]["accuracy"]["std"]:.4f}')
        for part in PART_LABEL:
            s = m[part]
            print(f'  {part:>5}: accuracy {s["accuracy"]:.4f}  precision {s["precision"]:.4f}  recall {s["recall"]:.4f}  '
                  f'F1 {s["f1"]:.4f}  ROC-AUC {s["auc"]:.4f}  TN {s["tn"]} FP {s["fp"]} FN {s["fn"]} TP {s["tp"]}')
    print("\nMain model (chosen by cross-validation on training students):", result["best"])
