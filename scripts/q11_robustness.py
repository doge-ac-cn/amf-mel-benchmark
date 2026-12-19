#!/usr/bin/env python3
# q11_robustness.py — robustness analyses for manuscript v3.0.
# Three analyses, all reusing frozen artifacts only (no new feature extraction, no weights):
#   (1) split-seed robustness of the primary configuration (uni2h + LR): the q3 protocol
#       replicated exactly, with the OUTER split seed varied over {0..4} (inner-fold axis kept
#       at random_state=0 to isolate outer-split variability); seed 0 must reproduce the
#       frozen BA 0.6356 (regression anchor, assert |diff| < 5e-4).
#   (2) C-sensitivity of the transfer conclusion: for C in {1e-3, 1e-2, 1}, the six
#       melanoma-targeted source->target pairs and the melanoma fixed-C diagonal (5-fold SGKF,
#       bin-stratified, q4 diagonal convention) are re-run with uni2h features; paired
#       slide-level bootstrap CI for the transfer loss at each C; AUROC reported as well.
#   (3) qualitative error examples: representative misclassified crops from the frozen
#       uni2h/H1_lr OOF archive (deterministic selection; zero-AMF FPs, high-confidence FNs,
#       misclassified contested crops) -> supplementary Figure S2.
# Run from repo root: ~/.venvs/amf-mel/bin/python scripts/q11_robustness.py
import argparse, json, os, zlib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

ROOT = os.getcwd()
THR = 0.5
C_GRID = [1e-3, 1e-2, 1.0]
SEEDS = [0, 1, 2, 3, 4]
N_BOOT = 10000
PATCH_DIR = os.path.join(ROOT, "data", "midog25_atypical", "patches",
                         "MIDOG25_Binary_Classification_Train_Set")


idx = pd.read_csv(os.path.join(ROOT, "outputs", "feature_index.csv"))
idx["y"] = (idx["majority"] == "AMF").astype(np.int64)
row_pos = {r: i for i, r in enumerate(idx["row_id"])}
Xall = np.load(os.path.join(ROOT, "data", "features", "uni2h_fp16.npy")).astype(np.float32)

FEAT_SHA = json.load(open(os.path.join(ROOT, "outputs", "q3_split_manifest.json")))["feature_index_sha256"]


def scale(Xtr, Xte):
    sc = StandardScaler().fit(Xtr)
    return sc.transform(Xtr), sc.transform(Xte)


def fit_predict(Xtr, ytr, Xte, C, cw, seed=0):
    m = LogisticRegression(C=C, class_weight=cw, max_iter=5000,
                           solver="lbfgs", random_state=seed)
    m.fit(Xtr, ytr)
    return m.predict_proba(Xte)[:, 1]


def slide_rows(rows_slide):
    """slide filename -> np.array of row positions (for with-replacement slide bootstrap)."""
    d = {}
    for i, s in enumerate(rows_slide):
        d.setdefault(s, []).append(i)
    return {s: np.array(v) for s, v in d.items()}


def boot_indices(slide_map, rng):
    slides = np.array(sorted(slide_map.keys()))
    pick = slides[rng.integers(0, len(slides), len(slides))]
    return np.concatenate([slide_map[s] for s in pick])


def slide_boot_ci(rows_slide, y, pred, tag, n_boot=N_BOOT):
    """BA bootstrap CI at slide level, with-replacement slide resampling (q3/q4 semantics)."""
    rng = np.random.default_rng([0, zlib.crc32(tag.encode())])
    bas = np.empty(n_boot)
    for b in range(n_boot):
        idxs = boot_indices(slide_rows(rows_slide), rng)
        bas[b] = balanced_accuracy_score(y[idxs], np.asarray(pred)[idxs])
    return float(np.percentile(bas, 2.5)), float(np.percentile(bas, 97.5))


# ---------------------------------------------------------------- (1) split-seed robustness
def split_seeds():
    mel = idx[idx["Tumor"] == "human melanoma"].copy().reset_index(drop=True)
    assert len(mel) == 1150 and (mel["majority"] == "AMF").sum() == 271
    y = mel["y"].to_numpy()
    groups = mel["filename"].to_numpy()
    g = mel.groupby("filename")["majority"].agg(n="size", amf=lambda s: int((s == "AMF").sum()))
    ratio = g["amf"] / g["n"]
    bin_of_slide = pd.cut(ratio, bins=[-1e-9, 0.0, 0.2, 0.4, 1.0],
                          labels=["=0", "(0,0.2]", "(0.2,0.4]", ">0.4"]).astype(str)
    bin_y = mel["filename"].map(bin_of_slide).to_numpy()
    assert set(np.unique(bin_y)) == {"=0", "(0,0.2]", "(0.2,0.4]", ">0.4"}
    Xu = Xall[[row_pos[r] for r in mel["row_id"]]]
    rows_slide = mel["filename"].to_numpy()
    LR_GRID = [dict(C=c, class_weight=cw) for cw in ["balanced", None]
               for c in [1e-4, 1e-3, 1e-2, 1e-1, 1, 10]]

    out = []
    for s in SEEDS:
        outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=s)
        outer_folds = list(outer.split(mel[["row_id"]], bin_y, groups=groups))
        oof = np.full(len(mel), np.nan)
        for k, (tr, te) in enumerate(outer_folds):
            assert set(np.unique(bin_y[tr])) == {"=0", "(0,0.2]", "(0.2,0.4]", ">0.4"}
            assert (y[te] == 1).any() and (y[te] == 0).any()
            # inner-fold axis fixed at random_state=0; only the outer split varies with s
            inner = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=0)
            inner_folds = list(inner.split(np.zeros(len(tr)), bin_y[tr], groups[tr]))
            best, best_gi = -1.0, None
            for gi, hp in enumerate(LR_GRID):
                bas = []
                for itr, ite in inner_folds:
                    Xtr_s, Xte_s = scale(Xu[tr][itr], Xu[tr][ite])
                    p = fit_predict(Xtr_s, y[tr][itr], Xte_s, hp["C"], hp["class_weight"])
                    bas.append(balanced_accuracy_score(y[tr][ite], (p >= THR).astype(int)))
                if float(np.mean(bas)) > best:      # ties keep the first (grid order), as in q3
                    best, best_gi = float(np.mean(bas)), gi
            hp = LR_GRID[best_gi]
            Xtr_s, Xte_s = scale(Xu[tr], Xu[te])
            oof[te] = fit_predict(Xtr_s, y[tr], Xte_s, hp["C"], hp["class_weight"])
        assert not np.isnan(oof).any()
        pred = (oof >= THR).astype(int)
        ba = balanced_accuracy_score(y, pred)
        lo, hi = slide_boot_ci(rows_slide, y, pred, f"q11-splitseed{s}")
        out.append(dict(split_seed=s, ba=ba, ci_lo=round(lo, 3), ci_hi=round(hi, 3)))
        if s == 0:
            assert abs(ba - 0.6356) < 5e-4, f"seed-0 regression anchor failed: {ba}"
    bas = [r["ba"] for r in out]
    out_r = [dict(split_seed=r["split_seed"], ba=round(r["ba"], 4),
                  ci_lo=r["ci_lo"], ci_hi=r["ci_hi"]) for r in out]
    summary = dict(per_seed=out_r, mean=round(float(np.mean(bas)), 4),
                   sd=round(float(np.std(bas, ddof=1)), 4),
                   min=round(float(min(bas)), 4), max=round(float(max(bas)), 4),
                   note="inner-fold axis fixed at random_state=0; only the outer split varies")
    return summary


# ---------------------------------------------------------------- (2) C-sensitivity of transfer
def c_sensitivity():
    mel = idx[idx["Tumor"] == "human melanoma"].copy().reset_index(drop=True)
    assert len(mel) == 1150
    ym = mel["y"].to_numpy()
    gm = mel["filename"].to_numpy()
    g = mel.groupby("filename")["majority"].agg(n="size", amf=lambda s: int((s == "AMF").sum()))
    ratio = g["amf"] / g["n"]
    bin_of_slide = pd.cut(ratio, bins=[-1e-9, 0.0, 0.2, 0.4, 1.0],
                          labels=["=0", "(0,0.2]", "(0.2,0.4]", ">0.4"]).astype(str)
    bin_m = mel["filename"].map(bin_of_slide).to_numpy()
    Xm = Xall[[row_pos[r] for r in mel["row_id"]]]
    rows_m = mel["filename"].to_numpy()
    slide_map_m = slide_rows(rows_m)
    domains = [d for d in idx["Tumor"].unique() if d != "human melanoma"]
    assert len(domains) == 6

    rows = []
    for C in C_GRID:
        # in-domain fixed-C diagonal (5-fold SGKF, bin-stratified, no inner selection; q4 convention)
        oof = np.full(len(mel), np.nan)
        outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
        for tr, te in outer.split(np.zeros(len(mel)), bin_m, groups=gm):
            Xtr_s, Xte_s = scale(Xm[tr], Xm[te])
            oof[te] = fit_predict(Xtr_s, ym[tr], Xte_s, C, "balanced")
        assert not np.isnan(oof).any()
        ba_diag = balanced_accuracy_score(ym, (oof >= THR).astype(int))
        au_diag = roc_auc_score(ym, oof)
        if C == 1e-3:
            # regression anchor: fixed-C diagonal at C=1e-3 must reproduce the frozen q4 value
            assert abs(ba_diag - 0.6409) < 5e-4, f"diagonal anchor failed: {ba_diag}"
        for src in domains:
            sub = idx[idx["Tumor"] == src]
            Xs = Xall[[row_pos[r] for r in sub["row_id"]]]
            ys = sub["y"].to_numpy()
            Xtr_s, Xte_s = scale(Xs, Xm)
            p = fit_predict(Xtr_s, ys, Xte_s, C, "balanced")
            ba_tr = balanced_accuracy_score(ym, (p >= THR).astype(int))
            au_tr = roc_auc_score(ym, p)
            if C == 1e-3:
                frozen = pd.read_csv(os.path.join(ROOT, "outputs", "q4_ba_matrix.csv"),
                                     index_col=0).loc[src, "human melanoma"]
                assert abs(ba_tr - frozen) < 5e-4, f"transfer anchor failed {src}: {ba_tr} vs {frozen}"
            d = ba_diag - ba_tr
            # paired bootstrap on melanoma slides (shared resample for diag & transferred)
            rng = np.random.default_rng([0, zlib.crc32(f"q11-csens-C{C}-{src}".encode())])
            pred_diag = (oof >= THR).astype(int)
            pred_tr = (p >= THR).astype(int)
            ds = np.empty(N_BOOT)
            for b in range(N_BOOT):
                idxs = boot_indices(slide_map_m, rng)
                ds[b] = (balanced_accuracy_score(ym[idxs], pred_diag[idxs])
                         - balanced_accuracy_score(ym[idxs], pred_tr[idxs]))
            rows.append(dict(C=C, source=src, ba_transfer=round(ba_tr, 4),
                             ba_diag=round(ba_diag, 4), dba=round(d, 4),
                             ci_lo=round(float(np.percentile(ds, 2.5)), 3),
                             ci_hi=round(float(np.percentile(ds, 97.5)), 3),
                             auroc_transfer=round(au_tr, 3), auroc_diag=round(au_diag, 3),
                             sig_loss=bool(np.percentile(ds, 2.5) > 0)))
    concl = {}
    for C in C_GRID:
        rr = [r for r in rows if r["C"] == C]
        concl[str(C)] = dict(n_sig_loss=int(sum(r["sig_loss"] for r in rr)),
                             dba_min=round(min(r["dba"] for r in rr), 4),
                             dba_max=round(max(r["dba"] for r in rr), 4))
    assert concl["0.001"]["n_sig_loss"] == 0, "C=1e-3 must reproduce the frozen 0/6 result"
    return dict(pairs=rows, conclusion_by_C=concl)


# ---------------------------------------------------------------- (3) error examples (Fig. S2)
def error_examples():
    oof = pd.read_csv(os.path.join(ROOT, "outputs", "q3_oof_predictions.csv.gz"), compression="gzip")
    main = oof[(oof.fm == "uni2h") & (oof["head"] == "H1_lr") & (oof.seed == 0)].copy()
    assert len(main) == 1150
    mel = idx.set_index("row_id")
    main["y_true"] = main["row_id"].map(mel["y"])
    main["majority"] = main["row_id"].map(mel["majority"])
    main["e1"] = main["row_id"].map(mel["expert1"])
    main["e2"] = main["row_id"].map(mel["expert2"])
    main["e3"] = main["row_id"].map(mel["expert3"])
    main["image_id"] = main["row_id"].map(mel["image_id"])
    main["pred"] = (main["p_amf"] >= THR).astype(int)
    main["err"] = (main["pred"] != main["y_true"]).astype(int)
    slides_amf = main.groupby("filename")["y_true"].sum()
    main["zero_amf_slide"] = main["filename"].map(slides_amf.eq(0))
    main["contested"] = ((main.e1.notna()) & (main.e2.notna()) & (main.e3.notna())
                         & ((main.e1 != main.majority) | (main.e2 != main.majority)
                            | (main.e3 != main.majority)))
    conf = np.abs(main["p_amf"] - 0.5)
    picks = []
    groups = [("FP on zero-AMF slide",
               main[(main.err == 1) & (main.y_true == 0) & (main.zero_amf_slide)]),
              ("FN on AMF crop", main[(main.err == 1) & (main.y_true == 1)]),
              ("misclassified, contested crop", main[(main.err == 1) & (main.contested)])]
    for tag, sub in groups:
        sub = sub.assign(_c=conf[sub.index]).sort_values("_c", ascending=False, kind="mergesort")
        for _, r in sub.head(3).iterrows():
            img = os.path.join(PATCH_DIR, str(r["image_id"]))
            assert os.path.exists(img), img
            picks.append(dict(tag=tag, row_id=int(r["row_id"]), image_id=str(r["image_id"]),
                              filename=r["filename"], y_true=int(r["y_true"]),
                              p_amf=round(float(r["p_amf"]), 3), majority=r["majority"],
                              e1=None if pd.isna(r["e1"]) else r["e1"],
                              e2=None if pd.isna(r["e2"]) else r["e2"],
                              e3=None if pd.isna(r["e3"]) else r["e3"]))
    return picks


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-fig", action="store_true")
    a = ap.parse_args()
    res = dict(split_seeds=split_seeds(), c_sensitivity=c_sensitivity())
    if not a.skip_fig:
        res["error_picks"] = error_examples()
    res["meta"] = dict(protocol_refs=["scripts/q3_nested_cv.py", "scripts/q4_lodo_matrix.py"],
                       split_seeds=SEEDS, inner_axis_random_state=0, C_GRID=C_GRID,
                       N_BOOT=N_BOOT, THR=THR, feature_index_sha256=FEAT_SHA)
    outp = os.path.join(ROOT, "outputs", "q11_robustness_summary.json")
    with open(outp, "w") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    print("saved", outp)
    print(json.dumps(res["split_seeds"], indent=1))
    print(json.dumps(res["c_sensitivity"]["conclusion_by_C"], indent=1))
    for r in res.get("error_picks", [])[:9]:
        print(r)
