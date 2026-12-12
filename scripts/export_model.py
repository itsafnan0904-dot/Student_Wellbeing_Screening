"""Re-train the form model and rebuild the web app.

Run from the project root:   python scripts/export_model.py
Needs data/student_depression_dataset.csv (see data/README.txt).

Steps: run the setup/cleaning/pipeline cells of notebook 1 -> fit logistic regression ->
choose the threshold on training out-of-fold predictions -> write model/model.json ->
paste the model into app/template.html to produce app/index.html.
"""
import json, os, shutil, sys
import matplotlib
matplotlib.use("Agg")
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT / "data")                       # notebook cells look for the CSV in the working folder
if not Path("student_depression_dataset.csv").exists():
    sys.exit("Put student_depression_dataset.csv in the data/ folder first (see data/README.txt).")

nb = json.load(open(ROOT / "notebooks" / "01_student_depression_lifecycle.ipynb", encoding="utf-8"))
cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
ns = {"display": lambda *a, **k: None}
for code in cells[:15]:                       # setup ... preprocessing pipeline (no plots needed after this)
    exec(code, ns)

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_recall_curve, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

pipe = ns["build_pipeline"](LogisticRegression(max_iter=1000), use_sensitive=False)
Xtr, ytr, Xte, yte = ns["X_train"], ns["y_train"], ns["X_test"], ns["y_test"]
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof = cross_val_predict(pipe, Xtr, ytr, cv=cv, method="predict_proba")[:, 1]
p, r, t = precision_recall_curve(ytr, oof)
f1 = 2 * p[:-1] * r[:-1] / np.clip(p[:-1] + r[:-1], 1e-9, None)
thr = float(t[np.argmax(f1)])
pipe.fit(Xtr, ytr)
pt = pipe.predict_proba(Xte)[:, 1]
print(f"threshold {thr:.3f} | test AUC {roc_auc_score(yte, pt):.3f} | recall {recall_score(yte, pt >= thr):.3f} | F1 {f1_score(yte, pt >= thr):.3f}")

prep, lr = pipe.named_steps["prep"], pipe.named_steps["model"]
names = list(prep.get_feature_names_out()); coef = dict(zip(names, lr.coef_[0]))
num, ordp, nom = (prep.named_transformers_[k] for k in ("numeric", "ordinal", "nominal"))
model = {"intercept": float(lr.intercept_[0]), "threshold": thr,
         "numeric": [{"name": n, "median": float(num["impute"].statistics_[i]), "center": float(num["scale"].center_[i]),
                      "scale": float(num["scale"].scale_[i]), "coef": float(coef[n])} for i, n in enumerate(ns["NUMERIC"])],
         "ordinal": [{"name": n, "order": ns[k], "mode": ordp["impute"].statistics_[i], "mean": float(ordp["scale"].mean_[i]),
                      "scale": float(ordp["scale"].scale_[i]), "coef": float(coef[n])}
                     for i, (n, k) in enumerate(zip(ns["ORDINAL"], ["SLEEP_ORDER", "DIET_ORDER"]))],
         "nominal": []}
enc = nom["encode"]
for i, n in enumerate(ns["NOMINAL"]):
    cats = list(enc.categories_[i]); drop = enc.drop_idx_[i]
    cols = [c for j, c in enumerate(cats) if drop is None or j != drop]
    fn = [f for f in names if f.startswith(n + "_")]
    model["nominal"].append({"name": n, "categories": cats, "columns": dict(zip(cols, [float(coef[f]) for f in fn])),
                             "mode": nom["impute"].statistics_[i]})
(ROOT / "model" / "model.json").write_text(json.dumps(model, indent=1))
tpl = (ROOT / "app" / "template.html").read_text(encoding="utf-8")
(ROOT / "app" / "index.html").write_text(tpl.replace("/*MODEL*/null", json.dumps(model)), encoding="utf-8")
print("wrote model/model.json and app/index.html")
