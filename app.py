"""The website. Run:  python app.py   then open http://localhost:5000"""
import base64
import json
import threading

import joblib
import numpy as np
import pandas as pd
from flask import Flask, Response, redirect, render_template, request, url_for

import pipeline as ml

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024  # reject uploads over 5 MB

TEST_SIZES, VAL_SIZES = (10, 15, 20, 25, 30), (10, 15, 20)  # choices on the Train page, in percent of all students
MEASURES = [("Accuracy", "accuracy"), ("Precision", "precision"), ("Recall", "recall"), ("F1-score", "f1"), ("ROC-AUC", "auc")]

saved = {}  # scaler, models, scores and example students, kept in memory
training = {"running": False, "percent": 0, "message": "", "error": ""}
busy = threading.Lock()  # held while training or drawing charts, so two jobs never overlap


def load_saved():
    """Read the trained models from disk. Returns False when there is nothing usable yet."""
    try:
        new = {"scaler": joblib.load(ml.MODELS / "scaler.joblib"),
               "models": {n: joblib.load(ml.model_file(n)) for n in ml.NAMES},
               "metrics": json.loads((ml.MODELS / "metrics.json").read_text(encoding="utf-8")),
               "samples": pd.read_csv(ml.MODELS / "sample_students.csv")}
    except Exception as error:  # missing files, or saved with other library versions: retraining fixes both
        app.logger.warning("No usable models yet (%s)", error)
        return False
    saved.update(new)
    return True


load_saved()


@app.before_request
def need_models():
    if not saved and request.endpoint in ("results", "compare", "predict", "predict_one", "predict_batch", "report"):
        return redirect(url_for("train"))


@app.errorhandler(413)
def too_big(error):
    return render_template("message.html", title="That file is too big", text="Upload a CSV file under 5 MB."), 413


@app.template_filter("pct")
def pct(value):
    return f"{100 * value:.1f}%"


@app.template_filter("prob")
def prob_text(value):
    """Like pct, but never claims that a prediction is completely certain."""
    return "over 99.9%" if value > 0.9994 else "under 0.1%" if value < 0.0006 else pct(value)


@app.context_processor
def helpers():
    def chart(name, inline=False):
        path = ml.CHARTS / f"{name}.png"
        if inline:  # put the picture inside the page, so a downloaded report works on its own
            return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()
        version = int(path.stat().st_mtime) if path.exists() else 0
        return url_for("static", filename=f"charts/{name}.png", v=version)

    return {"chart": chart, "names": ml.NAMES, "measures": MEASURES, "parts": ml.PART_LABEL}


def outdated():
    """True when the dataset was changed after the models were trained."""
    return saved["metrics"]["fingerprint"] != ml.fingerprint(*ml.load_data())


def dataset_facts():
    X, chance = ml.load_data()
    return {"rows": len(X), "admitted": int(ml.make_target(chance).sum()), "gre": X["GRE Score"].mean(),
            "toefl": X["TOEFL Score"].mean(), "cgpa": X["CGPA"].mean(), "research": X["Research"].mean(),
            "missing": int(X.isna().sum().sum()), "uploaded": ml.UPLOAD.exists()}


# ---------------------------------------------------------------- pages

@app.get("/")
def home():
    return render_template("home.html", m=saved.get("metrics"))


@app.get("/upload")
def upload(error=None):
    X, chance = ml.load_data()
    preview = X.assign(**{ml.CHANCE: chance, ml.TARGET: ml.make_target(chance)}).head(8)
    return render_template("upload.html", facts=dataset_facts(), preview=preview, error=error, fields=ml.FIELDS,
                           done="done" in request.args)


@app.post("/upload")
def upload_data():
    if not busy.acquire(blocking=False):
        return upload(error="Training is running. Try again when it finishes."), 409
    temp = ml.UPLOAD.with_suffix(".tmp")
    try:
        request.files["file"].save(temp)
        ml.draw_eda(*ml.load_data(temp))
        temp.replace(ml.UPLOAD)
    except (KeyError, ValueError) as error:  # no file, not a CSV, or wrong contents
        text = str(error) if isinstance(error, ValueError) else "Choose a CSV file first."
        return upload(error=f"That file cannot be used. {text}"), 400
    finally:
        temp.unlink(missing_ok=True)
        busy.release()
    return redirect(url_for("upload", done=1))


@app.post("/upload/reset")
def reset_data():
    if not busy.acquire(blocking=False):
        return upload(error="Training is running. Try again when it finishes."), 409
    try:
        ml.UPLOAD.unlink(missing_ok=True)
        ml.draw_eda(*ml.load_data())
    finally:
        busy.release()
    return redirect(url_for("upload"))


@app.get("/eda")
def eda():
    return render_template("eda.html", facts=dataset_facts())


@app.get("/train")
def train(error=None):
    return render_template("train.html", trained=bool(saved), m=saved.get("metrics"), error=error,
                           test_sizes=TEST_SIZES, val_sizes=VAL_SIZES, total=len(ml.load_data()[0]))


@app.post("/train")
def start_training():
    test, val = request.form.get("test", 20, type=int), request.form.get("val", 15, type=int)
    if test not in TEST_SIZES or val not in VAL_SIZES:
        return train(error="Choose the two sizes from the lists."), 400
    if busy.acquire(blocking=False):
        training.update(running=True, percent=0, message="Starting", error="")
        threading.Thread(target=run_training, args=(test / 100, val / 100), daemon=True).start()
    return redirect(url_for("train"))


def run_training(test_size, val_size):
    try:
        ml.train_all(lambda percent, message: training.update(percent=percent, message=message), test_size, val_size)
        load_saved()
    except Exception as error:  # show the problem on the page instead of failing silently
        app.logger.exception("Training failed")
        training["error"] = str(error)
    finally:
        training["running"] = False
        busy.release()


@app.get("/train/status")
def train_status():
    return training


@app.get("/results")
def results():
    return render_template("results.html", m=saved["metrics"], outdated=outdated())


@app.get("/compare")
def compare():
    return render_template("compare.html", m=saved["metrics"], table=comparison(), outdated=outdated())


@app.get("/report")
def report():
    download = "download" in request.args
    page = render_template("report.html", m=saved["metrics"], table=comparison(), facts=dataset_facts(), inline=download,
                           outdated=outdated(), css=(ml.HERE / "static" / "style.css").read_text(encoding="utf-8"))
    if download:
        return Response(page, mimetype="text/html",
                        headers={"Content-Disposition": "attachment; filename=admission-model-report.html"})
    return page


def comparison():
    """One row per measure: both models' scores and which one is better."""
    M = saved["metrics"]["models"]
    table = [(f"{label} (test)", [M[n]["test"][key] for n in ml.NAMES], max) for label, key in MEASURES]
    table += [("Accuracy (validation)", [M[n]["val"]["accuracy"] for n in ml.NAMES], max),
              ("Accuracy (5-fold CV mean)", [M[n]["cv"]["accuracy"]["mean"] for n in ml.NAMES], max),
              ("Accuracy (5-fold CV spread, lower is better)", [M[n]["cv"]["accuracy"]["std"] for n in ml.NAMES], min),
              ("ROC-AUC (5-fold CV mean)", [M[n]["cv"]["auc"]["mean"] for n in ml.NAMES], max)]
    out = []
    for label, values, best in table:
        shown = [f"{v:.3f}" for v in values]
        winner = "Tie" if shown[0] == shown[1] else ml.NAMES[values.index(best(values))]
        out.append({"label": label, "values": shown, "winner": winner})
    return out


# ---------------------------------------------------------------- predictions

def chosen_model():
    name = request.form.get("model")
    return name if name in ml.NAMES else saved["metrics"]["best"]


def confidence(prob):
    """How sure the model is about the class it predicted, which is not always the chance of being admitted."""
    return np.maximum(prob, 1 - prob)


@app.get("/predict")
def predict(error=None, batch_error=None):
    samples = saved["samples"]
    n = request.args.get("sample", type=int)
    n = n if n and 1 <= n <= len(samples) else None
    values = {f: f"{samples[f].iloc[n - 1]:g}" for f in ml.FEATURES} if n else request.form
    return render_template("predict.html", fields=ml.FIELDS, values=values, sample=n, error=error, batch_error=batch_error,
                           admitted=ml.make_target(samples[ml.CHANCE]).tolist(), model=chosen_model(), outdated=outdated())


@app.post("/predict")
def predict_one():
    samples, m = saved["samples"], saved["metrics"]
    row, problems = ml.check_rows(pd.DataFrame([{f: request.form.get(f, "") for f in ml.FEATURES}]))
    if problems.iloc[0]:
        return predict(error=problems.iloc[0]), 400

    # Show the real answer only if this is an example student and nobody changed the numbers
    n, actual = request.form.get("sample", type=int), None
    if n and 1 <= n <= len(samples) and np.allclose(row, samples.iloc[[n - 1]][ml.FEATURES]):
        actual = float(samples[ml.CHANCE].iloc[n - 1])

    x, chosen, answers = saved["scaler"].transform(row), chosen_model(), {}
    for name in ml.NAMES:
        prob = float(saved["models"][name].predict_proba(x)[0, 1])
        answers[name] = {"prob": prob, "admitted": prob >= 0.5, "confidence": float(confidence(prob))}
    push = ml.pushes(saved["models"][chosen], x)
    share = push.abs() / push.abs().sum()
    factors = [{"feature": f, "value": row[f].iloc[0], "push": push[f], "share": share[f], "typical": m["medians"][f]}
               for f in share.sort_values(ascending=False).index[:3]]
    unusual = [f for f in ml.FEATURES if not m["seen"][f][0] <= row[f].iloc[0] <= m["seen"][f][1]]
    return render_template("prediction.html", chosen=chosen, main=answers[chosen], answers=answers, factors=factors,
                           agree=len({a["admitted"] for a in answers.values()}) == 1, actual=actual, cutoff=ml.CUTOFF,
                           unusual=unusual, seen=m["seen"], row=row.iloc[0])


@app.post("/batch")
def predict_batch():
    try:
        df = ml.read_csv(request.files["file"])
    except (KeyError, ValueError) as error:
        text = str(error) if isinstance(error, ValueError) else "Choose a CSV file first."
        return predict(batch_error=f"That file cannot be used. {text}"), 400
    X, problems = ml.check_rows(df)
    good = problems == ""
    if not good.any():
        return predict(batch_error=f"No row can be scored. Data row 1: {problems.iloc[0]}"), 400

    name = chosen_model()
    prob = saved["models"][name].predict_proba(saved["scaler"].transform(X[good]))[:, 1]
    result = pd.DataFrame({"row": range(1, len(df) + 1), "result": "Skipped", "confidence": np.nan,
                           "admit_probability": np.nan, "note": problems})
    result.loc[good, "result"] = np.where(prob >= 0.5, "Admitted", "Not admitted")
    result.loc[good, "admit_probability"] = prob.round(4)
    result.loc[good, "confidence"] = confidence(prob).round(4)
    right = None
    if ml.CHANCE in df.columns:  # the file has the real chance, so count how many answers were right
        real = pd.to_numeric(df.loc[good, ml.CHANCE], errors="coerce")
        known = real.between(0, 1)
        if known.any():
            right = (int(((prob >= 0.5) == ml.make_target(real))[known].sum()), int(known.sum()))
            result["real_chance"] = real.where(known)
    result = result.sort_values("admit_probability", ascending=False)  # skipped rows go last
    return render_template("batch.html", rows=result.head(100).to_dict("records"), total=len(result), model=name, right=right,
                           admitted=int((prob >= 0.5).sum()), scored=len(prob), top=float(confidence(prob).max()),
                           average=float(confidence(prob).mean()), skipped=result[result.result == "Skipped"].to_dict("records"),
                           csv=result.to_csv(index=False))


if __name__ == "__main__":
    app.run(port=5000)
