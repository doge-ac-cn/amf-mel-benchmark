#!/usr/bin/env python3

#   仅主配置 UNI2-h + H1 线性探针；frozen协议/划分/网格（冻结脚本不改，本脚本独立复刻同款逻辑）；
#   阈值：目标灵敏度档 s 的阈值 t_k 只从**该外折的内层 3 折验证预测（合并）**上选——
#     t_k = max{ t : Sens(内层合并, p≥t) ≥ s }（达标的最高阈值=满足目标下旗标最少），
#     应用到该折外层测试预测；**禁止**在外层测试预测上选阈；
#     BA 0.6355742226364243 / AUROC 0.6935926014550248 / Sens 0.5202952029520295 / Spec 0.7508532423208191；
#     断言不过即 sys.exit，不得带病出数。
#   CI：合并外层预测的切片级 bootstrap 10,000 次（与主表同语义）；旗标率/PPV/复核代价为点估计。
#   红线：主标签=官方 majority；阈值表只作描述性报告，不与 0.5 行比显著性；不写"临床可用"。
# T2-a：主配置 OOF 按切片 AMF=0 与否分层 BA + 切片级 bootstrap 2,000 次 CI（A10 同语义，描述性无检验）。
# 用法：python scripts/q8_operating_points.py [--smoke]  （须在仓库根执行）
import argparse, hashlib, json, os, sys, time, zlib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import balanced_accuracy_score, roc_auc_score


ap = argparse.ArgumentParser()
ap.add_argument("--smoke", action="store_true")
args = ap.parse_args()
SMOKE = args.smoke
THR_REF = 0.5
TIERS = [0.5, 0.70, 0.80] + ([0.90] if not SMOKE else [])
N_BOOT = 200 if SMOKE else 10000
N_BOOT_T2A = 100 if SMOKE else 2000
SPLIT_SEED = 0
C_LIST = [1e-4, 1e-3, 1e-2, 1e-1, 1, 10]
GRID_FULL = [dict(C=c, class_weight=cw) for cw in ["balanced", None] for c in C_LIST]

# ---------- 数据（Q3 同款） ----------
idx = pd.read_csv("outputs/feature_index.csv")
idx["y"] = (idx["majority"] == "AMF").astype(np.int64)
row_pos = {r: i for i, r in enumerate(idx["row_id"])}
X224 = np.load("data/features/uni2h_fp16.npy").astype(np.float32)
mel = idx[idx["Tumor"] == "human melanoma"].reset_index(drop=True)
assert len(mel) == 1150
y = mel["y"].to_numpy()
groups = mel["filename"].to_numpy()
g = mel.groupby("filename")["majority"].agg(n="size", amf=lambda s: int((s == "AMF").sum()))
mel["bin"] = mel["filename"].map(pd.cut(g["amf"] / g["n"], bins=[-1e-9, 0.0, 0.2, 0.4, 1.0],
                              labels=["=0", "(0,0.2]", "(0.2,0.4]", ">0.4"]).astype(str))
bin_y = mel["bin"].to_numpy()
X = X224[[row_pos[r] for r in mel["row_id"]]]

# Q3 存档（回归断言锚 + T2-a 数据源）
q3oof = pd.read_csv("outputs/q3_oof_predictions.csv.gz")
arch = q3oof[(q3oof["fm"] == "uni2h") & (q3oof["head"] == "H1_lr") & (q3oof["seed"] == 0)].copy()
arch = arch.set_index("row_id").loc[mel["row_id"]]          # 对齐到 mel 行序
p_arch = arch["p_amf"].to_numpy()
y_arch = arch["y_true"].to_numpy().astype(np.int64)
assert (y_arch == y).all(), "存档 y_true 与账本不一致"
hyp = pd.read_csv("outputs/q3_selected_hypers.csv")
hyp_main = hyp[(hyp["fm"] == "uni2h") & (hyp["head"] == "H1_lr") & (hyp["seed"] == 0)]

def fit_predict(Xtr, ytr, Xte, hp):
    sc = StandardScaler().fit(Xtr)
    m = LogisticRegression(C=hp["C"], class_weight=hp["class_weight"], max_iter=5000,
                           solver="lbfgs", random_state=SPLIT_SEED).fit(sc.transform(Xtr), ytr)
    return m, sc, m.predict_proba(sc.transform(Xte))[:, 1]

def calibrate_threshold(p_val, y_val, s):
    """t = max{ t : Sens(p≥t) ≥ s }（达标最高阈值=满足目标灵敏度下旗标最少）。"""
    P = int(y_val.sum())
    if P == 0:
        return 0.0
    order = np.argsort(-p_val, kind="stable")
    cum_tp = np.cumsum(y_val[order])
    meet = np.where(cum_tp >= s * P)[0]
    if len(meet) == 0:
        return float(p_val[order[-1]])   # 全旗标仍不达（理论不发生）
    j = meet[0]                           # 降序扫描首个达标位置 → 最高阈值
    return float(p_val[order[j]])

outer = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SPLIT_SEED)
             .split(np.zeros(len(mel)), bin_y, groups))
p_test = np.full(len(mel), np.nan)
tk_table = []      # 每折每档 t_k
t0 = time.time()
for k, (tr, te) in enumerate(outer):
    inner = list(StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SPLIT_SEED)
                 .split(np.zeros(len(tr)), bin_y[tr], groups[tr]))
    scores = []
    for gi, hp in enumerate(GRID_FULL):
        bas = []
        for itr, ite in inner:
            _, _, p = fit_predict(X[tr][itr], y[tr][itr], X[tr][ite], hp)
            bas.append(balanced_accuracy_score(y[tr][ite], (p >= THR_REF).astype(int)))
        scores.append((float(np.mean(bas)), gi))
    _, gi = max(scores, key=lambda s: (s[0], -s[1]))
    hp = GRID_FULL[gi]
    rec = hyp_main[hyp_main["fold"] == k].iloc[0]
    assert gi == int(rec["grid_idx"]) and abs(hp["C"] - float(rec["C"])) < 1e-12 \
        and hp["class_weight"] == rec["class_weight"], f"fold{k} 选参漂移 vs Q3 存档"
    _, _, p_k = fit_predict(X[tr], y[tr], X[te], hp)
    p_test[te] = p_k
    # 内层校准预测（选中 hp* 下重训内折，收集内层验证预测）
    pv, yv = [], []
    for itr, ite in inner:
        _, _, p_v = fit_predict(X[tr][itr], y[tr][itr], X[tr][ite], hp)
        pv.append(p_v); yv.append(y[tr][ite])
    pv = np.concatenate(pv); yv = np.concatenate(yv)
    row = dict(fold=k, grid_idx=gi, C=hp["C"], class_weight=hp["class_weight"],
               t_ref_050=THR_REF)
    for s in TIERS[1:]:
        row[f"t_s{int(s*100)}"] = calibrate_threshold(pv, yv, s)
    tk_table.append(row)
    print(f"[fold{k}] gi={gi} t_70={row.get('t_s70'):.4f} t_80={row.get('t_s80'):.4f} "
          f"({time.time()-t0:.0f}s)", flush=True)

# 级 1：重跑概率 vs Q3 存档 ≤1e-12（BLAS 线程归约的 ULP 级非确定性容忍）且 0.5 档决策完全一致；
assert not np.isnan(p_test).any()
max_diff = float(np.abs(p_test - p_arch).max())
assert max_diff <= 1e-12, f"外层预测与 Q3 存档偏差超容忍（max|Δ|={max_diff:.3e}）"
assert np.array_equal(p_test >= THR_REF, p_arch >= THR_REF), "0.5 档决策与存档不一致"
m05 = dict(ba=balanced_accuracy_score(y, (p_test >= THR_REF).astype(int)),
           auroc=roc_auc_score(y, p_test),
           sens=float((p_test[y == 1] >= THR_REF).mean()),
           spec=float((p_test[y == 0] < THR_REF).mean()))
assert m05["ba"] == 0.6355742226364243 and m05["auroc"] == 0.6935926014550248 \
    and m05["sens"] == 0.5202952029520295 and m05["spec"] == 0.7508532423208191, m05
print(f"[回归断言] max|Δ|={max_diff:.2e}(ULP 级) + 0.5 档决策一致 + 四指标逐位复现 ✓", flush=True)

# ---------- 各档指标 ----------
uniq = np.unique(groups)
srows = {s: np.where(groups == s)[0] for s in uniq}
flags_ref = (p_test >= THR_REF)
rows_out, boot_ci = [], {}
for s in TIERS:
    if s == 0.5:
        flags = flags_ref
        tks = [THR_REF] * 5
    else:
        flags = np.zeros(len(mel), dtype=bool)
        tks = []
        for k, (tr, te) in enumerate(outer):
            t_k = tk_table[k][f"t_s{int(s*100)}"]
            tks.append(t_k)
            flags[te] = p_test[te] >= t_k
    sens = float(flags[y == 1].mean()); spec = float((flags[y == 0] == False).mean())
    tp = int((flags & (y == 1)).sum()); fp = int((flags & (y == 0)).sum())
    ppv = tp / max(1, tp + fp)
    rec_cost = (tp + fp) / max(1, tp)
    recovered = int((flags & (y == 1) & ~flags_ref).sum())
    # 旗标数/切片
    per_slide_flags = pd.Series(flags).groupby(groups).sum()
    rng = np.random.default_rng([SPLIT_SEED, zlib.crc32(f"q8/{s}".encode())])
    boot = np.empty((N_BOOT, 3))
    for b in range(N_BOOT):
        pick = rng.choice(len(uniq), size=len(uniq), replace=True)
        idl = np.concatenate([srows[uniq[i]] for i in pick])
        fl = flags[idl]
        boot[b] = (fl[y[idl] == 1].mean(), (fl[y[idl] == 0] == False).mean(),
                   roc_auc_score(y[idl], p_test[idl]))
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    rows_out.append(dict(
        tier=("official_0.5" if s == 0.5 else f"sens_target_{int(s*100)}"),
        threshold_median=float(np.median(tks)), threshold_min=float(min(tks)),
        threshold_max=float(max(tks)),
        sens=sens, sens_ci_lo=float(lo[0]), sens_ci_hi=float(hi[0]),
        spec=spec, spec_ci_lo=float(lo[1]), spec_ci_hi=float(hi[1]),
        auroc=float(boot[:, 2].mean()) if SMOKE else roc_auc_score(y, p_test),
        auroc_ci_lo=float(lo[2]), auroc_ci_hi=float(hi[2]),
        ba=balanced_accuracy_score(y, flags),
        flag_rate=float(flags.mean()),
        flagged_rows=int(flags.sum()),
        per_slide_flags_mean=float(per_slide_flags.mean()),
        per_slide_flags_median=float(per_slide_flags.median()),
        ppv=ppv, reviews_per_caught_amf=rec_cost,
        recovered_vs_050=recovered, tp=tp, fp=fp, fn=int((y == 1).sum() - tp)))
    boot_ci[s] = (lo, hi)
    print(f"[tier {s}] t_med={np.median(tks):.4f} Sens={sens:.4f} Spec={spec:.4f} "
          f"flag={flags.mean():.3f} PPV={ppv:.4f} recovered={recovered}", flush=True)

res = pd.DataFrame(rows_out)
res.to_csv("outputs/q8_operating_points.csv", index=False)
pd.DataFrame(tk_table).to_csv("outputs/q8_thresholds_per_fold.csv", index=False)

# ---------- T2-a：零/非零 AMF 切片分层（Q3 OOF，描述性，2,000 bootstrap） ----------
zero_slides = set(g[g["amf"] == 0].index)
is_zero_slide = pd.Series(groups).isin(zero_slides).to_numpy()
t2a = []
for label, mask in [("zero_amf_slides", is_zero_slide), ("nonzero_amf_slides", ~is_zero_slide)]:
    yy, pp = y[mask], p_test[mask]
    b = balanced_accuracy_score(yy, (pp >= THR_REF).astype(int))
    sens_s = float((pp[yy == 1] >= THR_REF).mean()) if (yy == 1).any() else np.nan
    spec_s = float((pp[yy == 0] < THR_REF).mean()) if (yy == 0).any() else np.nan
    degenerate = (yy == 1).sum() == 0 or (yy == 0).sum() == 0
    rng = np.random.default_rng([SPLIT_SEED, zlib.crc32(f"t2a/{label}".encode())])
    slides_sub = np.unique(groups[mask])
    srows_sub = {s: np.where(groups[mask] == s)[0] for s in slides_sub}
    bas = np.empty(N_BOOT_T2A)
    for b_ in range(N_BOOT_T2A):
        pick = rng.choice(len(slides_sub), size=len(slides_sub), replace=True)
        idl = np.concatenate([srows_sub[slides_sub[i]] for i in pick])
        bas[b_] = balanced_accuracy_score(yy[idl], (pp[idl] >= THR_REF).astype(int))
    lo, hi = np.percentile(bas, [2.5, 97.5])
    note = ("描述性分层（A10 同语义，2,000 次切片级 bootstrap，无配对检验）"
            + ("；注意：该层 y_true 单类，BA 退化为该层特异度本身（BA=spec，假旗标率 1−spec），解读以特异度为准" if degenerate else ""))
    t2a.append(dict(stratum=label, n_rows=int(mask.sum()),
                    n_slides=len(slides_sub), ba=float(b), ci_lo=float(lo), ci_hi=float(hi),
                    sens=sens_s, spec=spec_s, degenerate_ba=bool(degenerate),
                    n_amf=int(yy.sum()), note=note))
    print(f"[T2-a {label}] n={int(mask.sum())} BA={b:.4f} CI=[{lo:.4f},{hi:.4f}] "
          f"sens={sens_s} spec={spec_s:.4f} degenerate={degenerate}", flush=True)
pd.DataFrame(t2a).to_csv("outputs/q8_t2a_zero_vs_nonzero.csv", index=False)

manifest = dict(smoke=SMOKE, tiers=TIERS, n_boot=N_BOOT, n_boot_t2a=N_BOOT_T2A,
                threshold_rule="t_k = max{t : Sens(内层合并验证, p≥t) ≥ s}（每外折仅用内层验证预测）",
                regression_assertion=dict(
                    outer_pred_maxdiff_vs_archive=dict(observed=float(max_diff), tolerance=1e-12),
                    decisions_050_identical=True,
                    ba=0.6355742226364243, auroc=0.6935926014550248,
                    sens=0.5202952029520295, spec=0.7508532423208191, passed=True),
                dtype_chain_note="特征 fp16 存储→float32 计算→sklearn 概率 float64；1.11e-16 为 fp16→float32 "
                                 "cast 链路下的 ULP 级复现残差（float64 全程路径差异更大但决策与指标不变）",
                red_lines="主标签=官方 majority；描述性报告不与 0.5 比显著性；不作临床可用表述",
                index_sha256=hashlib.sha256(open("outputs/feature_index.csv", "rb").read()).hexdigest(),
                wall_sec=round(time.time() - t0, 1))
json.dump(manifest, open("outputs/q8_manifest.json", "w"), indent=2, ensure_ascii=False)
print(f"=== Q8 T1+T2-a 完成 ({time.time()-t0:.0f}s, smoke={SMOKE}) ===")
