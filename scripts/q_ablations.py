#!/usr/bin/env python3

#   导致 A6-A9 全跑在 None-only 网格上）。v2 变更：
#   - 网格作为参数显式传入（GRID_FULL=Q3 同款 / GRID_NONE），无全局变异；
#   - each ablation's OOF predictions are written to outputs/ablations_oof.csv.gz;
#   - 每行报告 slide 级 bootstrap 95%CI；与主配置存在配对关系的项给 ΔBA+配对 CI（§7.2 要求）；
#   - A7 无配对主配置（不同测试集）→ 仅自身 CI；A10=主配置 OOF 分层描述（无 Δ）。
# 统一 UNI2-h + H1 线性探针；Q3 同款外5内3 SGKF（分组+分箱分层）、阈值 0.5、seed 0。
# 用法：python scripts/q_ablations.py [--smoke]
import argparse, hashlib, json, time, zlib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import balanced_accuracy_score

ap = argparse.ArgumentParser()
ap.add_argument("--smoke", action="store_true")
args = ap.parse_args()
SMOKE = args.smoke
THR = 0.5
SPLIT_SEED = 0
N_BOOT = 200 if SMOKE else 2000
import os as _os, sys as _sys

C_LIST = [1e-4, 1e-3, 1e-2, 1e-1, 1, 10]
GRID_FULL = [dict(C=c, class_weight=cw) for cw in ["balanced", None] for c in C_LIST]
GRID_NONE = [dict(C=c, class_weight=None) for c in C_LIST]

idx = pd.read_csv("outputs/feature_index.csv")
idx["y"] = (idx["majority"] == "AMF").astype(np.int64)
row_pos = {r: i for i, r in enumerate(idx["row_id"])}
X224_all = np.load("data/features/uni2h_fp16.npy").astype(np.float32)
X128_all = np.load("data/features/uni2h_128_fp16.npy").astype(np.float32)

mel = idx[idx["Tumor"] == "human melanoma"].copy().reset_index(drop=True)
g = mel.groupby("filename")["majority"].agg(n="size", amf=lambda s: int((s == "AMF").sum()))
mel["bin"] = mel["filename"].map(pd.cut(g["amf"] / g["n"], bins=[-1e-9, 0.0, 0.2, 0.4, 1.0],
                              labels=["=0", "(0,0.2]", "(0.2,0.4]", ">0.4"]).astype(str))

def remap(sub):
    """纪律)：X224（全库序）按 row_id 重映射；X128（melanoma 序）按 mel 内位置。"""

    pos224 = [row_pos[r] for r in sub["row_id"]]
    mel_ids = list(mel["row_id"])
    pos128 = [mel_ids.index(r) for r in sub["row_id"]]
    return X224_all[pos224], X128_all[pos128]

# 主配置 OOF（frozen产物），用于配对 ΔBA
q3 = pd.read_csv("outputs/q3_oof_predictions.csv.gz")
main_oof = q3[(q3["fm"] == "uni2h") & (q3["head"] == "H1_lr") & (q3["seed"] == 0)][
    ["row_id", "p_amf"]].rename(columns={"p_amf": "p_main"})
# 主配置 BA（frozen值，供 ΔBA 参照）
MAIN_BA = 0.6355742226364243

def run_nested(sub, X, strata=None, grouped=True, grid=GRID_FULL, tag=""):
    y = sub["y"].to_numpy()
    groups = sub["filename"].to_numpy()
    st = strata if strata is not None else sub["bin"].to_numpy()
    splitter = StratifiedGroupKFold if grouped else StratifiedKFold
    oof = np.full(len(sub), np.nan)
    for tr, te in splitter(n_splits=5, shuffle=True, random_state=SPLIT_SEED).split(
            np.zeros(len(sub)), st, groups if grouped else None):
        inner = splitter(n_splits=3, shuffle=True, random_state=SPLIT_SEED)
        i_folds = list(inner.split(np.zeros(len(tr)), st[tr], groups[tr] if grouped else None))
        scores = []
        for gi, hp in enumerate(grid):
            bas = []
            for itr, ite in i_folds:
                sc = StandardScaler().fit(X[tr][itr])
                m = LogisticRegression(C=hp["C"], class_weight=hp["class_weight"], max_iter=5000,
                                       solver="lbfgs", random_state=SPLIT_SEED
                                       ).fit(sc.transform(X[tr][itr]), y[tr][itr])
                p = m.predict_proba(sc.transform(X[tr][ite]))[:, 1]
                bas.append(balanced_accuracy_score(y[tr][ite], (p >= THR).astype(int)))
            scores.append((float(np.mean(bas)), gi))
        _, gi = max(scores, key=lambda s: (s[0], -s[1]))
        hp = grid[gi]
        sc = StandardScaler().fit(X[tr])
        m = LogisticRegression(C=hp["C"], class_weight=hp["class_weight"], max_iter=5000,
                               solver="lbfgs", random_state=SPLIT_SEED).fit(sc.transform(X[tr]), y[tr])
        oof[te] = m.predict_proba(sc.transform(X[te]))[:, 1]
    assert not np.isnan(oof).any()
    ba = balanced_accuracy_score(y, (oof >= THR).astype(int))
    print(f"[{tag}] n={len(sub)} BA={ba:.4f}", flush=True)
    return ba, oof

def slide_boot_ci(y, groups, p, n_boot=N_BOOT, seed_extra=b""):
    uniq = np.unique(groups)
    srows = {s: np.where(groups == s)[0] for s in uniq}
    rng = np.random.default_rng([SPLIT_SEED, zlib.crc32(seed_extra)])
    bas = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.choice(len(uniq), size=len(uniq), replace=True)
        idxs = np.concatenate([srows[uniq[i]] for i in pick])
        bas[b] = balanced_accuracy_score(y[idxs], (p[idxs] >= THR).astype(int))
    return np.percentile(bas, [2.5, 97.5])

def paired_dba_ci(sub, p_abl, seed_extra=b""):
    """ΔBA = BA_main − BA_abl（同一重采样索引，§8.2）。主 OOF 按 row_id 对齐到 sub。"""
    pm = sub[["row_id"]].merge(main_oof, on="row_id")["p_main"].to_numpy()
    y = sub["y"].to_numpy()
    groups = sub["filename"].to_numpy()
    uniq = np.unique(groups)
    srows = {s: np.where(groups == s)[0] for s in uniq}
    rng = np.random.default_rng([SPLIT_SEED, zlib.crc32(seed_extra)])
    dbs = np.empty(N_BOOT)
    for b in range(N_BOOT):
        pick = rng.choice(len(uniq), size=len(uniq), replace=True)
        idxs = np.concatenate([srows[uniq[i]] for i in pick])
        dbs[b] = (balanced_accuracy_score(y[idxs], (pm[idxs] >= THR).astype(int))
                  - balanced_accuracy_score(y[idxs], (p_abl[idxs] >= THR).astype(int)))
    return float(np.mean(dbs)), *np.percentile(dbs, [2.5, 97.5])

results, oof_store = [], []
t0 = time.time()
y_mel = mel["y"].to_numpy()
groups_mel = mel["filename"].to_numpy()

X224_mel, X128_mel = remap(mel)

# A3 分辨率
ba, oof = run_nested(mel, X128_mel, tag="A3_126px")
lo, hi = slide_boot_ci(y_mel, groups_mel, oof, seed_extra=b"A3")
dba, dlo, dhi = paired_dba_ci(mel, oof, seed_extra=b"A3")
results.append(dict(ablation="A3_resolution_126px", ba=ba, ci_lo=lo, ci_hi=hi,
                    dba_vs_main=MAIN_BA - ba, dba_ci_lo=dlo, dba_ci_hi=dhi,
                    note="128 不被 patch14 整除→126(9×14)；主配置 224=0.6356（frozen）"))
oof_store.append(dict(ablation="A3_resolution_126px",
                      **{c: v for c, v in zip(["row_id", "y_true", "p_amf"],
                          [mel["row_id"].to_numpy(), y_mel, oof])}))

# A5 类权重 None-only
ba, oof = run_nested(mel, X224_mel, grid=GRID_NONE, tag="A5_class_weight_None")
lo, hi = slide_boot_ci(y_mel, groups_mel, oof, seed_extra=b"A5")
dba, dlo, dhi = paired_dba_ci(mel, oof, seed_extra=b"A5")
results.append(dict(ablation="A5_class_weight_None", ba=ba, ci_lo=lo, ci_hi=hi,
                    dba_vs_main=MAIN_BA - ba, dba_ci_lo=dlo, dba_ci_hi=dhi,
                    note="balanced 侧=Q3 主配置 0.6356（其网格含两口径）"))
oof_store.append(dict(ablation="A5_class_weight_None",
                      **{c: v for c, v in zip(["row_id", "y_true", "p_amf"],
                          [mel["row_id"].to_numpy(), y_mel, oof])}))

# A6 patch 级乱分（泄漏量化披露）
ba, oof = run_nested(mel, X224_mel, grouped=False, tag="A6_row_level_leaky")
lo, hi = slide_boot_ci(y_mel, groups_mel, oof, seed_extra=b"A6")
dba, dlo, dhi = paired_dba_ci(mel, oof, seed_extra=b"A6")
results.append(dict(ablation="A6_row_level_leaky", ba=ba, ci_lo=lo, ci_hi=hi,
                    dba_vs_main=MAIN_BA - ba, dba_ci_lo=dlo, dba_ci_hi=dhi,
                    note="行级乱分（无切片分组）：泄漏可利用幅度的量化披露（非性能保险论证）"))
oof_store.append(dict(ablation="A6_row_level_leaky",
                      **{c: v for c, v in zip(["row_id", "y_true", "p_amf"],
                          [mel["row_id"].to_numpy(), y_mel, oof])}))

# A7 全 7 域（仅嵌套 CV 意义；无配对主配置）
allsub = idx.copy().reset_index(drop=True)
gg = allsub.groupby("filename")["majority"].agg(n="size", amf=lambda s: int((s == "AMF").sum()))
allsub["bin"] = allsub["filename"].map(pd.cut(gg["amf"] / gg["n"], bins=[-1e-9, 0.0, 0.2, 0.4, 1.0],
                                        labels=["=0", "(0,0.2]", "(0.2,0.4]", ">0.4"]).astype(str))
ba, oof = run_nested(allsub, X224_all, tag="A7_full7domains")
y7 = allsub["y"].to_numpy(); g7 = allsub["filename"].to_numpy()
lo, hi = slide_boot_ci(y7, g7, oof, seed_extra=b"A7")
results.append(dict(ablation="A7_full7domains_nested", ba=ba, ci_lo=lo, ci_hi=hi,
                    dba_vs_main=np.nan, dba_ci_lo=np.nan, dba_ci_hi=np.nan,
                    note="全 11,937 行嵌套 CV；6域→j 行=Q4 pool6 补充行；测试集不同故无配对 Δ"))
oof_store.append(dict(ablation="A7_full7domains",
                      **{c: v for c, v in zip(["row_id", "y_true", "p_amf"],
                          [allsub["row_id"].to_numpy(), y7, oof])}))

# A8 剔除 AMF=0 切片
zslides = g[(g["amf"] == 0)].index
mel_a8 = mel[~mel["filename"].isin(zslides)].reset_index(drop=True)
X224_a8, _ = remap(mel_a8)
ba, oof = run_nested(mel_a8, X224_a8, tag="A8_drop_AMF0_slides")
lo, hi = slide_boot_ci(mel_a8["y"].to_numpy(), mel_a8["filename"].to_numpy(), oof, seed_extra=b"A8")
dba, dlo, dhi = paired_dba_ci(mel_a8, oof, seed_extra=b"A8")
results.append(dict(ablation="A8_drop_AMF0_slides", ba=ba, ci_lo=lo, ci_hi=hi,
                    dba_vs_main=MAIN_BA - ba, dba_ci_lo=dlo, dba_ci_hi=dhi,
                    note=f"剔除 {len(zslides)} 张 AMF=0 切片（剩 {mel_a8['filename'].nunique()} 张/"
                         f"{len(mel_a8)} 行）；ΔBA=主配置在同一剩余行上的配对差"))
oof_store.append(dict(ablation="A8_drop_AMF0_slides",
                      **{c: v for c, v in zip(["row_id", "y_true", "p_amf"],
                          [mel_a8["row_id"].to_numpy(), mel_a8["y"].to_numpy(), oof])}))

# A9 剔除分歧行
e = mel[["expert1", "expert2", "expert3"]]
dis_row = e.apply(lambda r: len(set(r.dropna())) >= 2, axis=1)
mel_a9 = mel[~dis_row].reset_index(drop=True)
X224_a9, _ = remap(mel_a9)
ba, oof = run_nested(mel_a9, X224_a9, tag="A9_drop_disagreement_rows")
lo, hi = slide_boot_ci(mel_a9["y"].to_numpy(), mel_a9["filename"].to_numpy(), oof, seed_extra=b"A9")
dba, dlo, dhi = paired_dba_ci(mel_a9, oof, seed_extra=b"A9")
results.append(dict(ablation="A9_drop_disagreement_rows", ba=ba, ci_lo=lo, ci_hi=hi,
                    dba_vs_main=MAIN_BA - ba, dba_ci_lo=dlo, dba_ci_hi=dhi,
                    note=f"剔除 {int(dis_row.sum())} 行专家分歧行；ΔBA=主配置在同一剩余行上的配对差"))
oof_store.append(dict(ablation="A9_drop_disagreement_rows",
                      **{c: v for c, v in zip(["row_id", "y_true", "p_amf"],
                          [mel_a9["row_id"].to_numpy(), mel_a9["y"].to_numpy(), oof])}))

# A10 主配置 OOF 分层描述（无重跑、无 Δ）
q3m = q3[(q3["fm"] == "uni2h") & (q3["head"] == "H1_lr") & (q3["seed"] == 0)].merge(
    idx[["row_id", "expert1", "expert2", "expert3"]], on="row_id")
q3m["n_experts"] = q3m[["expert1", "expert2", "expert3"]].notna().sum(axis=1)
q3m["disagree"] = q3m[["expert1", "expert2", "expert3"]].apply(
    lambda r: len(set(r.dropna())) >= 2, axis=1)
for label, sub_m in [("3experts", q3m[q3m["n_experts"] == 3]),
                     ("2experts", q3m[q3m["n_experts"] == 2]),
                     ("agree_rows", q3m[~q3m["disagree"]]),
                     ("disagree_rows", q3m[q3m["disagree"]])]:
    ba_s = balanced_accuracy_score(sub_m["y_true"], (sub_m["p_amf"] >= THR).astype(int))
    lo, hi = slide_boot_ci(sub_m["y_true"].to_numpy(), sub_m["filename"].to_numpy(),
                           sub_m["p_amf"].to_numpy(), seed_extra=f"A10_{label}".encode())
    results.append(dict(ablation=f"A10_main_oof_on_{label}", ba=ba_s, ci_lo=lo, ci_hi=hi,
                        dba_vs_main=np.nan, dba_ci_lo=np.nan, dba_ci_hi=np.nan,
                        note=f"n={len(sub_m)}（主配置 OOF 分层描述）"))
    print(f"[A10 {label}] n={len(sub_m)} BA={ba_s:.4f}", flush=True)

# A11/A12 声明行
results.append(dict(ablation="A11_majority_tie_rows", ba=np.nan, ci_lo=np.nan, ci_hi=np.nan,
                    dba_vs_main=np.nan, dba_ci_lo=np.nan, dba_ci_hi=np.nan,
                    note="平票行=0（全库 7,127 个 2 专家行 e1==e2 恒成立），敏感性无对象—— 在册"))
results.append(dict(ablation="A12_lora_no_grid", ba=np.nan, ci_lo=np.nan, ci_hi=np.nan,
                    dba_vs_main=np.nan, dba_ci_lo=np.nan, dba_ci_hi=np.nan,
                    note="LoRA-lite 单配置不做网格（§5.2 冻结），消融豁免声明"))

res = pd.DataFrame(results)
res.to_csv("outputs/ablations_s2.csv", index=False)
pd.concat([pd.DataFrame(o) for o in oof_store]).to_csv("outputs/ablations_oof.csv.gz",
                                                       index=False, compression="gzip")
json.dump(dict(smoke=SMOKE, threshold=THR, split_seed=SPLIT_SEED, n_boot=N_BOOT,
               main_ba_frozen=MAIN_BA,
               feature_index_sha256=hashlib.sha256(open("outputs/feature_index.csv", "rb").read()).hexdigest(),
               note="v2 re-run with the grid passed explicitly; A4 see ablation_a4_macenko.json"),

          open("outputs/ablations_manifest.json", "w"), indent=2)
print(f"=== 消融组 v2 完成 ({time.time()-t0:.0f}s, smoke={SMOKE}) ===")
