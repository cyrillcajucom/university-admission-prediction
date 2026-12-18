"""Quick self-check of the models and the website. Run:  python test_app.py"""
import io

import numpy as np
import pandas as pd

import pipeline as ml
from app import app, saved

web = app.test_client()
samples = saved["samples"]
original, test_file = ml.DATA.read_bytes(), (ml.MODELS / "test_students.csv").read_bytes()


def upload(url, content, **form):
    return web.post(url, data={"file": (io.BytesIO(content), "x.csv"), **form})


# The data becomes the split the task asks for, and the scaler learns from training students only
X, chance = ml.load_data(ml.DATA)
y = ml.make_target(chance)
assert X.shape == (500, 7) and y.sum() == 300 and (y[chance == 0.7] == 1).all()
parts = ml.split(X, y)
assert [len(parts[p][0]) for p in ("train", "val", "test")] == [325, 75, 100]
assert [int(parts[p][1].sum()) for p in ("train", "val", "test")] == [195, 45, 60]
assert len(set().union(*(parts[p][0].index for p in parts))) == 500
if saved["metrics"]["data"]["parts"]["train"]["rows"] == 325 and not ml.UPLOAD.exists():
    assert np.allclose(saved["scaler"].mean_, parts["train"][0].mean())

# The pushes behind the top 3 factors add up exactly to each model's own answer
lr, rf = (saved["models"][n] for n in ml.NAMES)
base = np.mean([t.tree_.value[0, 0, 1] for t in rf.estimators_])
for one in np.vsplit(saved["scaler"].transform(X.head(20)), 20):
    assert np.isclose(lr.intercept_[0] + ml.pushes(lr, one).sum(), lr.decision_function(one)[0])
    assert np.isclose(base + ml.pushes(rf, one).sum(), rf.predict_proba(one)[0, 1])

# Every page opens
for url in ("/", "/upload", "/eda", "/train", "/train/status", "/results", "/compare", "/report", "/report?download=1",
            "/predict", "/predict?sample=1", "/predict?sample=999"):
    assert web.get(url).status_code == 200, url

# One student: an unchanged example shows the real class, an edited one does not
form = {f: samples[f].iloc[0] for f in ml.FEATURES} | {"sample": "1"}
page = web.post("/predict", data=form).get_data(as_text=True)
assert "Top 3 factors" in page and "the real class is" in page
assert "the real class is" not in web.post("/predict", data=form | {"CGPA": 9.0}).get_data(as_text=True)

# The model list changes the answer, and a weak student sees the confidence in "Not admitted"
weak = {"GRE Score": 295, "TOEFL Score": 95, "University Rating": 1, "SOP": 1.5, "LOR": 2, "CGPA": 7.2, "Research": 0}
for n in ml.NAMES:
    p = saved["models"][n].predict_proba(saved["scaler"].transform(pd.DataFrame([weak])))[0, 1]
    page = web.post("/predict", data=weak | {"model": n}).get_data(as_text=True)
    assert p < 0.5 and f'<p class="score">{100 * (1 - p):.1f}%</p>' in page and f"how sure {n} is" in page

# Impossible or missing values are refused
for bad in ({"GRE Score": 400}, {"CGPA": 11}, {"Research": 0.5}, {"SOP": ""}, {"LOR": "abc"}, {"TOEFL Score": "nan"}):
    assert web.post("/predict", data=weak | bad).status_code == 400, bad

# Many students: a good file, a file with one bad row, then bad files
page = upload("/batch", test_file, model="Random Forest").get_data(as_text=True)
assert "students scored by Random Forest" in page and "of 100 students" in page and "<b>0.0%</b>" not in page
lines = test_file.decode().splitlines()
page = upload("/batch", "\n".join(lines[:4] + ["999" + lines[4][3:]]).encode()).get_data(as_text=True)
assert "GRE Score must be 260 to 340" in page and "of 3 students" in page
for bad in (b"", b"a,b\n1,2", b"\xff\xfe\x00\x80", lines[0].encode()):
    assert upload("/batch", bad).status_code == 400
    assert upload("/upload", bad).status_code == 400
assert web.post("/batch").status_code == web.post("/upload").status_code == 400
assert upload("/upload", "\n".join(lines[:20]).encode()).status_code == 400  # too few students to train on
assert upload("/upload", original.replace(b"1,337,118", b"1,937,118", 1)).status_code == 400  # impossible GRE score
assert web.post("/train", data={"test": 90}).status_code == 400

print("All checks passed")
