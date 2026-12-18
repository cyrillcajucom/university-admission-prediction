# University admission prediction using machine learning

A Flask website that predicts whether a student would be admitted to graduate school. Two models, Logistic Regression and Random Forest, read seven facts about the student and answer Admitted or Not admitted with a probability.

Built for task AI-ML-057 of the Data Alcott Systems AI and Machine Learning internship.

![Home page](docs/home.png)

## What it does

- Checks one student by form and lists the three factors that moved the prediction most
- Checks a whole list of students from a CSV file, and skips rows with impossible values
- Shows the dataset in eleven charts
- Trains both models from the browser, with a choice of test and validation size
- Compares the models side by side and exports an HTML report

![Prediction page](docs/prediction_admitted.png)

## Run it

Built and tested on Python 3.14.

```
pip install -r requirements.txt
python app.py
```

Open http://localhost:5000. The trained models are included. To train again, use the Train page or run `python pipeline.py`. To run the self-check, use `python test_app.py`.

To try batch prediction, upload `models/test_students.csv` on the Predict page.

## The data

[Graduate Admission 2](https://www.kaggle.com/datasets/mohansacharya/graduate-admissions) by Mohan S. Acharya has 500 students and is in the public domain (CC0). The features are GRE score, TOEFL score, university rating, statement of purpose, recommendation letters, CGPA, and research experience.

The dataset has an estimated chance of admission for each student and no real decisions. A chance of 0.7 or higher counts as admitted here, which gives 300 admitted and 200 not-admitted students.

## How it works

1. Split the students into 325 for training, 75 for validation, and 100 for testing, with 60% admitted in each part
2. Fit the scaler on the training students only
3. Run 5-fold cross-validation on the training students and pick the main model
4. Train both models and score them on all three parts

## Results

Scores on 100 test students the models never saw:

| Measure | Logistic Regression | Random Forest |
|---|---|---|
| Accuracy | 88.0% | 89.0% |
| Precision | 0.887 | 0.902 |
| Recall | 0.917 | 0.917 |
| F1 | 0.902 | 0.909 |
| ROC-AUC | 0.955 | 0.946 |
| 5-fold CV accuracy | 0.871 ± 0.047 | 0.862 ± 0.049 |

Both models pass the targets of the task (85% accuracy, 0.85 F1, 0.92 ROC-AUC). Random Forest got one more test student right, but Logistic Regression did better in cross-validation, so it is the main model.

`experiments.py` repeats the whole process on 100 random splits. Logistic Regression averages 86.4% and Random Forest 85.6%. Most mistakes are on students close to the 0.7 cutoff.

CGPA and GRE score are the two strongest factors in both models.

## Files

| File | Purpose |
|---|---|
| `app.py` | The website |
| `pipeline.py` | Data checks, training, scoring, and charts |
| `experiments.py` | Test scores on 100 random splits |
| `test_app.py` | Self-check |
| `models/` | Saved scaler and models, scores, and test students |
