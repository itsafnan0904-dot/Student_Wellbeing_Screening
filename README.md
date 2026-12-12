---
title: Student Well-being Screening
emoji: 🩺
colorFrom: green
colorTo: blue
sdk: static
app_file: app/index.html
pinned: false
---

# Student Well-being Screening

A single-page web application that screens a student for depression risk, suggests a well-being session
and/or financial aid, and prepares a financial-aid request email with a proof-document checklist.
Programming for AI course project.

## What is inside

| Path | Purpose |
|---|---|
| `app/index.html` | **The web app.** One self-contained file; open it in any browser, no server needed. The trained model is embedded. |
| `app/template.html` | The same page with a placeholder for the model (used by the export script). |
| `notebooks/01_student_depression_lifecycle.ipynb` | Full ML lifecycle on the Student Depression Dataset (audit, EDA, cleaning, features, 8 models, tuning, threshold, interpretation, save). Executed, outputs included. |
| `notebooks/02_text_signals_lifecycle.ipynb` | Text part: TF-IDF + logistic regression, financial keyword rule, safety layer. **Not run on the real file yet.** |
| `model/model.json` | Logistic regression weights and the decision threshold used by the app. |
| `model/notebook1_final_model.joblib` | The model saved by notebook 1 (gradient boosting won the tuning there; the app uses logistic regression, which is the same strength and fully portable to JavaScript). |
| `scripts/export_model.py` | Re-trains the app model and rebuilds `app/index.html`. |
| `data/README.txt` | Where to download the two datasets. |

## How to run

1. **Use the app:** open `app/index.html`. Use the two example buttons to see a high-strain and a low-strain case.
2. **Re-run the analysis:** `pip install -r requirements.txt`, put the datasets as described in `data/README.txt`, then `jupyter notebook`.
3. **Rebuild the app model:** `python scripts/export_model.py` (needs `data/student_depression_dataset.csv`).

## How the page decides

1. **Depression risk:** the form answers go through the same preprocessing and logistic regression as in training.
   Score >= 43% is "higher risk", 30-43% "moderate". The 43% threshold was chosen on training data only (max F1).
2. **Well-being session:** suggested when risk is high, or the written note contains distress words, or any self-harm phrase appears
   (which also shows a support message regardless of the score).
3. **Financial aid:** a 0-100 need score from a points table (income, fee status, main earner, debts, family circumstances,
   dependants, self-rated stress). 50+ is priority, 25-49 review. It then lists the proof documents and drafts the email.
   The depression score is never included in the email.

## Results (Student Depression Dataset, 27,870 students, held-out 20% test set)

- Logistic regression: AUC 0.87, recall about 0.89 at the threshold, F1 about 0.83.
- Cross-validation on all 8 models gave AUC 0.85 to 0.87, so the simple model is a fair choice.
- The "suicidal thoughts" answer lifts AUC to 0.92 but is **left out on purpose**: it is a very sensitive question and works like a symptom.

## Limitations (state these in the report)

- The label is a self-reported survey answer, so the model estimates survey-reported depression risk. It is not a diagnosis.
- No public dataset has a financial-aid label; the aid part is a rule table that the aid office should adjust and a person must verify.
- Free text is read only by keyword rules in the app. Notebook 2 shows the learned text model but has not been run on the real text dataset yet.
- Nothing is sent anywhere by the page. The student sends the email and attaches the documents.
