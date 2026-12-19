#!/usr/bin/env python3
# q11d_review_ci.py — supplementary interval computations:
#   (1) pool6 -> melanoma balanced accuracy with a slide-level bootstrap CI, replicating the
#       q4 pool6 arm (LR, C=1e-3, balanced, trained on the six merged non-melanoma domains);
#       regression anchor: BA must reproduce the frozen 0.6683 (q4_pool6_supplementary.csv).
#   (2) per-expert Cohen's kappa with bootstrap 95% CI on the three-expert rows, from the
#       frozen leave-one-expert-out pair-level archive (q8_loeo_pairs.csv.gz).
# Run from repo root: ~/.venvs/amf-mel/bin/python scripts/q11d_review_ci.py
import json
import os
import zlib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score

ROOT = os.getcwd()
THR = 0.5
N_BOOT = 10000

idx = pd.read_csv(os.path.join(ROOT, "outputs", "feature_index.csv"))
idx["y"] = (idx["majority"] == "AMF").astype(np.int64)
row_pos = {r: i for i, r in enumerate(idx["row_id"])}
Xall = np.load(os.path.join(ROOT, "data", "features", "uni2h_fp16.npy")).astype(np.float32)


def scale(Xtr, Xte):
    sc = StandardScaler().fit(Xtr)
    return sc.transform(Xtr), sc.transform(Xte)


def fit_predict(Xtr, ytr, Xte, C=1e-3):
    m = LogisticRegression(C=C, class_weight="balanced", max_iter=5000,
                           solver="lbfgs", random_state=0)
    m.fit(Xtr, ytr)
    return m.predict_proba(Xte)[:, 1]


# ---------------------------------------------------------------- (1) pool6 -> melanoma CI
def pool6_ci():
    mel = idx[idx["Tumor"] == "human melanoma"].copy().reset_index(drop=True)
    assert len(mel) == 1150
    ym = mel["y"].to_numpy()
    rows_m = mel["filename"].to_numpy()
    Xm = Xall[[row_pos[r] for r in mel["row_id"]]]
    src_domains = [d for d in idx["Tumor"].unique() if d != "human melanoma"]
    assert len(src_domains) == 6
    Xs = Xall[np.concatenate([[row_pos[r] for r in idx[idx["Tumor"] == d]["row_id"]]
                              for d in src_domains])]
    ys = np.concatenate([idx[idx["Tumor"] == d]["y"].to_numpy() for d in src_domains])
    Xtr_s, Xte_s = scale(Xs, Xm)
    p = fit_predict(Xtr_s, ys, Xte_s)
    ba = balanced_accuracy_score(ym, (p >= THR).astype(int))
    frozen = float(pd.read_csv(os.path.join(ROOT, "outputs", "q4_pool6_supplementary.csv"))
                 .query("tgt == 'human melanoma'")["ba_pool6"].iloc[0])
    assert abs(ba - frozen) < 5e-4, f"pool6 anchor failed: {ba} vs {frozen}"
    pred = (p >= THR).astype(int)
    slide_map = {}
    for i, s in enumerate(rows_m):
        slide_map.setdefault(s, []).append(i)
    slide_map = {s: np.array(v) for s, v in slide_map.items()}
    slides = np.array(sorted(slide_map.keys()))
    rng = np.random.default_rng([0, zlib.crc32(b"q11-pool6-mel")])
    bas = np.empty(N_BOOT)
    for b in range(N_BOOT):
        pick = slides[rng.integers(0, len(slides), len(slides))]
        idxs = np.concatenate([slide_map[s] for s in pick])
        bas[b] = balanced_accuracy_score(ym[idxs], pred[idxs])
    return dict(ba=round(ba, 4), ci_lo=round(float(np.percentile(bas, 2.5)), 3),
                ci_hi=round(float(np.percentile(bas, 97.5)), 3),
                frozen_value=frozen)


# ---------------------------------------------------------------- (2) per-expert kappa CIs
def kappa_cis():
    pairs = pd.read_csv(os.path.join(ROOT, "outputs", "q8_loeo_pairs.csv.gz"), compression="gzip")
    e3 = pairs[pairs["stratum"] == "3experts"]
    out = {}
    for expert, sub in e3.groupby("expert"):
        ag = sub["agrees"].to_numpy()
        y1 = sub["expert_label"].to_numpy()
        y2 = sub["comparator"].to_numpy()
        kappa = cohen_kappa_score(y1, y2)
        rng = np.random.default_rng([0, zlib.crc32(f"q11-kappa-{expert}".encode())])
        ks = np.empty(N_BOOT)
        n = len(ag)
        for b in range(N_BOOT):
            pick = rng.integers(0, n, n)
            ks[b] = cohen_kappa_score(y1[pick], y2[pick])
        out[expert] = dict(n=int(n), kappa=round(float(kappa), 4),
                           ci_lo=round(float(np.percentile(ks, 2.5)), 3),
                           ci_hi=round(float(np.percentile(ks, 97.5)), 3))
    frozen = pd.read_csv(os.path.join(ROOT, "outputs", "q8_loeo_reference.csv"))
    f3 = frozen[(frozen["stratum"] == "3experts") & (frozen["expert"] != "ALL")]
    for _, r in f3.iterrows():
        assert abs(out[r["expert"]]["kappa"] - r["kappa"]) < 5e-4, (r["expert"], out[r["expert"]])
    return out


if __name__ == "__main__":
    res = dict(pool6_melanoma=pool6_ci(), loeo_kappa_ci=kappa_cis())
    outp = os.path.join(ROOT, "outputs", "q11d_review_ci.json")
    with open(outp, "w") as f:
        json.dump(res, f, indent=1)
    print("saved", outp)
    print(json.dumps(res, indent=1))
