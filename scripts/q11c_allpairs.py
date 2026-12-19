#!/usr/bin/env python3
# q11c_allpairs.py — extend the C-sensitivity check to all 42 source->target pairs at
# C in {1e-2, 1} (point estimates; descriptive robustness framing, no per-pair CIs —
# the 6 melanoma-targeted pairs already carry paired CIs from scripts/q11_robustness.py).
# Diagonals per target per C follow the q4 fixed-C convention (5-fold SGKF, bin-stratified).
# Run from repo root: ~/.venvs/amf-mel/bin/python scripts/q11c_allpairs.py
import json
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

ROOT = os.getcwd()
THR = 0.5
C_EXTRA = [1e-2, 1.0]

idx = pd.read_csv(os.path.join(ROOT, "outputs", "feature_index.csv"))
idx["y"] = (idx["majority"] == "AMF").astype(np.int64)
row_pos = {r: i for i, r in enumerate(idx["row_id"])}
Xall = np.load(os.path.join(ROOT, "data", "features", "uni2h_fp16.npy")).astype(np.float32)


def scale(Xtr, Xte):
    sc = StandardScaler().fit(Xtr)
    return sc.transform(Xtr), sc.transform(Xte)


def fit_predict(Xtr, ytr, Xte, C):
    m = LogisticRegression(C=C, class_weight="balanced", max_iter=5000,
                           solver="lbfgs", random_state=0)
    m.fit(Xtr, ytr)
    return m.predict_proba(Xte)[:, 1]


def diag_ba(tgt, C):
    sub = idx[idx["Tumor"] == tgt].copy().reset_index(drop=True)
    y = sub["y"].to_numpy()
    g = sub.groupby("filename")["majority"].agg(n="size", amf=lambda s: int((s == "AMF").sum()))
    ratio = g["amf"] / g["n"]
    bin_of_slide = pd.cut(ratio, bins=[-1e-9, 0.0, 0.2, 0.4, 1.0],
                          labels=["=0", "(0,0.2]", "(0.2,0.4]", ">0.4"]).astype(str)
    bin_y = sub["filename"].map(bin_of_slide).to_numpy()
    groups = sub["filename"].to_numpy()
    X = Xall[[row_pos[r] for r in sub["row_id"]]]
    oof = np.full(len(sub), np.nan)
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
    for tr, te in outer.split(np.zeros(len(sub)), bin_y, groups):
        Xtr_s, Xte_s = scale(X[tr], X[te])
        oof[te] = fit_predict(Xtr_s, y[tr], Xte_s, C)
    assert not np.isnan(oof).any()
    return balanced_accuracy_score(y, (oof >= THR).astype(int))


domains = list(idx["Tumor"].unique())
X_of = {d: Xall[[row_pos[r] for r in idx[idx["Tumor"] == d]["row_id"]]] for d in domains}
y_of = {d: idx[idx["Tumor"] == d]["y"].to_numpy() for d in domains}

rows = []
for C in C_EXTRA:
    diags = {d: diag_ba(d, C) for d in domains}
    for src in domains:
        for tgt in domains:
            if src == tgt:
                continue
            Xtr_s, Xte_s = scale(X_of[src], X_of[tgt])
            p = fit_predict(Xtr_s, y_of[src], Xte_s, C)
            ba_tr = balanced_accuracy_score(y_of[tgt], (p >= THR).astype(int))
            rows.append(dict(C=C, source=src, target=tgt,
                             ba_transfer=round(ba_tr, 4), ba_diag=round(diags[tgt], 4),
                             dba=round(diags[tgt] - ba_tr, 4)))

dbas = [r["dba"] for r in rows]
mel = [r for r in rows if r["target"] == "human melanoma"]
summary = dict(
    per_pair=rows,
    by_C={str(C): dict(n_sig_note="point estimates only; paired CIs were computed for the "
                                   "six melanoma-targeted pairs in q11_robustness.py",
                       dba_median=round(float(np.median([r["dba"] for r in rows if r["C"] == C])), 4),
                       dba_min=round(min(r["dba"] for r in rows if r["C"] == C), 4),
                       dba_max=round(max(r["dba"] for r in rows if r["C"] == C), 4),
                       dba_q75=round(float(np.percentile([r["dba"] for r in rows if r["C"] == C], 75)), 4))
          for C in C_EXTRA},
    melanoma_column={str(C): dict(dba_min=round(min(r["dba"] for r in mel if r["C"] == C), 4),
                                  dba_max=round(max(r["dba"] for r in mel if r["C"] == C), 4))
                     for C in C_EXTRA},
)
outp = os.path.join(ROOT, "outputs", "q11_allpairs_summary.json")
with open(outp, "w") as f:
    json.dump(summary, f, indent=1, ensure_ascii=False)
print("saved", outp)
print(json.dumps(summary["by_C"], indent=1))
print("melanoma column:", json.dumps(summary["melanoma_column"]))
# frozen C = 1e-3 reference from q4
q4 = pd.read_csv(os.path.join(ROOT, "outputs", "q4_dba_pairs.csv"))
print("frozen C=1e-3: median dba", round(float(q4.dba.median()), 4),
      "| range", round(float(q4.dba.min()), 4), "-", round(float(q4.dba.max()), 4))
