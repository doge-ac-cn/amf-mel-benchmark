#!/usr/bin/env python3

# 矩阵语义（ΔBA 定义式）：单元 (i,j) = 源域 i 全量训练模型在目标域 j 全部病例上的 BA；
#   对角 (j,j) = j 域自身分组 CV（5 折 SGKF，同配置同规则）pooled OOF BA；
#   ΔBA(→j 的非对角) = BA_对角(j) − BA(i→j)；对角与非对角均在 j 域全部病例上估计。

#   C=源域内 3 折网格的中位稳定档（由 Q3 selected_hypers 的主配置外折选中值中位数推导，

# 目标域零接触四禁令：无 TTA / 无目标域重加权 / 无阈值调整（0.5 固定）/ 无目标域模型选择。

# 解释量：CKA-ΔBA（42 域对；CKA=协方差版线性 CKA，因各域样本不相交，标准 CKA 的
#   Gram 矩阵不可用——以各域中心化特征协方差矩阵 1536×1536 为数据矩阵计算 Kornblith 线性 CKA，
#   比较特征共现结构；实现与理由见 q4_cka_delta_spearman.json）；Spearman ρ + 7 域 block bootstrap 95%CI
#   + 域级置换检验（置换 ΔBA 矩阵的域标签，保持矩阵结构，10,000 次）。
# 配对 CI（同一重采样索引）：对每个目标 j，按 j 域切片重采样同时计算 BA_对角 与 BA(i→j)。

# 用法：python scripts/q4_lodo_matrix.py [--smoke]  （须在仓库根执行）
import argparse, hashlib, json, os, sys, time, zlib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

if not os.path.isfile("outputs/feature_index.csv"):
    sys.exit("请在仓库根目录执行")
ap = argparse.ArgumentParser()
ap.add_argument("--smoke", action="store_true")
args = ap.parse_args()
SMOKE = args.smoke
N_BOOT = 200 if SMOKE else 10000
N_PERM = 200 if SMOKE else 10000
FM = "uni2h"
THR = 0.5
SPLIT_SEED = 0

# ---------- 数据 ----------
idx = pd.read_csv("outputs/feature_index.csv")
idx["y"] = (idx["majority"] == "AMF").astype(np.int64)
DOMAINS = ["canine lymphoma", "canine cutaneous mast cell tumor", "human breast cancer",
           "canine soft tissue sarcoma", "canine lung cancer", "human neuroendocrine tumor",
           "human melanoma"]
SHORT = {d: s for d, s in zip(DOMAINS, ["lymph", "MCT", "breast", "STS", "lung", "neuro", "melanoma"])}
row_pos = {r: i for i, r in enumerate(idx["row_id"])}
X = np.load("data/features/uni2h_fp16.npy").astype(np.float32)
assert X.shape == (11937, 1536)

def make_lr(C):
    return LogisticRegression(C=C, class_weight="balanced", max_iter=5000, solver="lbfgs",
                              random_state=SPLIT_SEED)

def fit_predict(Xtr, ytr, Xte, C):
    sc = StandardScaler().fit(Xtr)
    m = make_lr(C).fit(sc.transform(Xtr), ytr)
    return m.predict_proba(sc.transform(Xte))[:, 1]


sel = pd.read_csv("outputs/q3_selected_hypers.csv")
main_sel = sel[(sel["fm"] == FM) & (sel["head"] == "H1_lr") & (sel["class_weight"] == "balanced")]
c_vals = sorted(float(c) for c in main_sel["C"])
c_lock = float(np.median(c_vals))
lock = dict(protocol="fixed value option (locked when the transfer matrix was computed)",

            fm=FM, head="H1_lr", C=c_lock, class_weight="balanced", threshold=THR,
            derivation=f"Q3 {FM}/H1_lr balanced 外折选中 C 列表={c_vals} → 中位数（中位稳定档）",
            q3_selected_hypers_sha256=hashlib.sha256(
                open("outputs/q3_selected_hypers.csv", "rb").read()).hexdigest(),
            target_zero_contact="无TTA/无目标域重加权/无阈值调整/无目标域模型选择")
LOCK_PATH = "configs/lodo_apriori.json"
if os.path.isfile(LOCK_PATH):
    existing = json.load(open(LOCK_PATH))
    if abs(float(existing["C"]) - c_lock) > 1e-12:
        sys.exit(f" C 漂移：已有 {existing['C']} vs 重推 {c_lock}——冻结件不可静默改，阻塞呈报")

    if existing.get("q3_selected_hypers_sha256") != lock["q3_selected_hypers_sha256"]:
        sys.exit(" sha256 漂移：q3_selected_hypers.csv 已变更——冻结件不可静默改，阻塞呈报")

    print(f"[lock] 复用既有 C={existing['C']}（读-验-用通过：C+sha256 双断言）", flush=True)

else:
    json.dump(lock, open(LOCK_PATH, "w"), indent=2, ensure_ascii=False)
    print(f"[lock] C={c_lock} (balanced)，来自 Q3 主配置 {len(c_vals)} 个外折选中值（首锁）", flush=True)

# ---------- 各域切片级分箱（分层用） ----------
def add_bins(sub):
    g = sub.groupby("filename")["y"].agg(n="size", amf="sum")
    ratio = g["amf"] / g["n"]
    b = pd.cut(ratio, bins=[-1e-9, 0.0, 0.2, 0.4, 1.0],
               labels=["=0", "(0,0.2]", "(0.2,0.4]", ">0.4"]).astype(str)
    return sub.assign(bin=sub["filename"].map(b))

idx = add_bins(idx)
dom_data = {}
for d in DOMAINS:
    sub = idx[idx["Tumor"] == d].reset_index(drop=True)
    assert sub["y"].nunique() == 2, d
    dom_data[d] = dict(rows=np.array([row_pos[r] for r in sub["row_id"]]), y=sub["y"].to_numpy(),
                       groups=sub["filename"].to_numpy(), bin=sub["bin"].to_numpy(),
                       row_ids=sub["row_id"].to_numpy())
    print(f"[domain {SHORT[d]}] n={len(sub)} slides={sub['filename'].nunique()} amf={int(sub['y'].sum())}")

t0 = time.time()
# ---------- 对角：各域自身分组 CV（同配置，无选参） ----------
diag_pred = {}
for j, d in enumerate(DOMAINS):
    dd = dom_data[d]
    oof = np.full(len(dd["y"]), np.nan)
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SPLIT_SEED)
    for tr, te in cv.split(np.zeros(len(dd["y"])), dd["bin"], dd["groups"]):
        oof[te] = fit_predict(X[dd["rows"][tr]], dd["y"][tr], X[dd["rows"][te]], c_lock)
    assert not np.isnan(oof).any()
    diag_pred[d] = oof
    print(f"[diag {SHORT[d]}] BA={balanced_accuracy_score(dd['y'], (oof>=THR).astype(int)):.4f}", flush=True)

# ---------- 非对角：源域全量训练 → 目标域全量预测（零接触） ----------
lodo_pred = {}   # (src,tgt) -> pred on target rows
for src in DOMAINS:
    ss = dom_data[src]
    sc = StandardScaler().fit(X[ss["rows"]])
    m = make_lr(c_lock).fit(sc.transform(X[ss["rows"]]), ss["y"])
    for tgt in DOMAINS:
        if tgt == src:
            continue
        tt = dom_data[tgt]
        lodo_pred[(src, tgt)] = m.predict_proba(sc.transform(X[tt["rows"]]))[:, 1]
    print(f"[source {SHORT[src]}] 拟合并预测 6 目标完成 ({time.time()-t0:.0f}s)", flush=True)

# ---------- 补充行：6 域合并 → j ----------
pool6_pred = {}
for tgt in DOMAINS:
    src_rows = np.concatenate([dom_data[s]["rows"] for s in DOMAINS if s != tgt])
    src_y = np.concatenate([dom_data[s]["y"] for s in DOMAINS if s != tgt])
    pool6_pred[tgt] = fit_predict(X[src_rows], src_y, X[dom_data[tgt]["rows"]], c_lock)

# ---------- BA / AUROC / ΔBA 矩阵 + 配对 bootstrap（同一重采样索引） ----------
def ba_on(y, p, idxs):
    return balanced_accuracy_score(y[idxs], (p[idxs] >= THR).astype(int))

BA = pd.DataFrame(np.nan, index=DOMAINS, columns=DOMAINS)
AU = pd.DataFrame(np.nan, index=DOMAINS, columns=DOMAINS)
DBA = pd.DataFrame(np.nan, index=DOMAINS, columns=DOMAINS)
DBA_LO, DBA_HI = DBA.copy(), DBA.copy()
BA_LO, BA_HI = DBA.copy(), DBA.copy()

pair_pred_rows = []
for j, tgt in enumerate(DOMAINS):
    tt = dom_data[tgt]
    uniq = np.unique(tt["groups"])
    srows = {s: np.where(tt["groups"] == s)[0] for s in uniq}
    ba_diag = ba_on(tt["y"], diag_pred[tgt], np.arange(len(tt["y"])))
    BA.loc[tgt, tgt] = ba_diag
    AU.loc[tgt, tgt] = roc_auc_score(tt["y"], diag_pred[tgt])
    rng = np.random.default_rng([SPLIT_SEED, zlib.crc32(f"pair/{tgt}".encode())])
    picks = rng.choice(len(uniq), size=(N_BOOT, len(uniq)), replace=True)
    for src in DOMAINS:
        if src == tgt:
            continue
        p = lodo_pred[(src, tgt)]
        ba_src = ba_on(tt["y"], p, np.arange(len(tt["y"])))
        BA.loc[src, tgt] = ba_src
        AU.loc[src, tgt] = roc_auc_score(tt["y"], p)
        DBA.loc[src, tgt] = ba_diag - ba_src
        dbs = np.empty(N_BOOT)
        bas = np.empty(N_BOOT)
        diag_all = diag_pred[tgt]
        for b in range(N_BOOT):   # 配对：对角与 LODO 共享同一重采样索引
            idxs = np.concatenate([srows[uniq[i]] for i in picks[b]])
            dbs[b] = ba_on(tt["y"], diag_all, idxs) - ba_on(tt["y"], p, idxs)
            bas[b] = ba_on(tt["y"], p, idxs)
        lo, hi = np.percentile(dbs, [2.5, 97.5])
        DBA_LO.loc[src, tgt], DBA_HI.loc[src, tgt] = lo, hi
        BA_LO.loc[src, tgt], BA_HI.loc[src, tgt] = np.percentile(bas, [2.5, 97.5])
        for i in range(len(tt["y"])):
            pair_pred_rows.append(dict(src=src, tgt=tgt, row_id=int(tt["row_ids"][i]),
                                       y_true=int(tt["y"][i]), p_amf=float(p[i])))

    for i in range(len(tt["y"])):
        pair_pred_rows.append(dict(src=tgt, tgt=tgt, row_id=int(tt["row_ids"][i]),
                                   y_true=int(tt["y"][i]), p_amf=float(diag_pred[tgt][i])))
    print(f"[target {SHORT[tgt]}] diag={ba_diag:.4f} 完成 ({time.time()-t0:.0f}s)", flush=True)

pool6_row = {t: balanced_accuracy_score(dom_data[t]["y"], (pool6_pred[t] >= THR).astype(int))
             for t in DOMAINS}


n_off = int((~np.eye(len(DOMAINS), dtype=bool) & BA.notna().values).sum())
cam_ba = int(sum(BA_LO.loc[s, t] <= 0.5 <= BA_HI.loc[s, t]
                 for s in DOMAINS for t in DOMAINS if s != t and not np.isnan(BA_LO.loc[s, t])))
cam_dba = int(sum(DBA_LO.loc[s, t] <= 0 <= DBA_HI.loc[s, t]
                  for s in DOMAINS for t in DOMAINS if s != t and not np.isnan(DBA_LO.loc[s, t])))
print(f"[S5] 非对角 {n_off} 单元中 BA 95%CI 含 0.5 的有 {cam_ba} 个 (CAM_BA={cam_ba/n_off:.2f})；"
      f"ΔBA CI 含 0（掉幅不显著）的有 {cam_dba} 个", flush=True)

BA.to_csv("outputs/q4_ba_matrix.csv"); AU.to_csv("outputs/q4_auroc_matrix.csv")
DBA.to_csv("outputs/q4_dba_matrix.csv")
pd.DataFrame([dict(src=s, tgt=t, ba=BA.loc[s, t], ba_ci_lo=BA_LO.loc[s, t], ba_ci_hi=BA_HI.loc[s, t],
                   dba=DBA.loc[s, t], ci_lo=DBA_LO.loc[s, t], ci_hi=DBA_HI.loc[s, t])
              for s in DOMAINS for t in DOMAINS if s != t]).to_csv("outputs/q4_dba_pairs.csv", index=False)
pd.DataFrame([dict(tgt=t, ba_pool6=pool6_row[t], ba_diag=BA.loc[t, t],
                   dba_pool6=BA.loc[t, t] - pool6_row[t]) for t in DOMAINS]
             ).to_csv("outputs/q4_pool6_supplementary.csv", index=False)
pd.DataFrame(pair_pred_rows).to_csv("outputs/q4_lodo_predictions.csv.gz", index=False, compression="gzip")

# ---------- CKA（协方差版线性 CKA，理由见头注/报告） ----------
def center(Xd):
    return Xd - Xd.mean(axis=0, keepdims=True)

covs = {}
for d in DOMAINS:
    Fc = center(X[dom_data[d]["rows"]])
    covs[d] = (Fc.T @ Fc) / (len(Fc) - 1)
    np.fill_diagonal(covs[d], 0.0)   # 主口径去对角；含对角变体作敏感性（见 json sensitivity）
covs_keepdiag = {}
for d in DOMAINS:
    Fc = center(X[dom_data[d]["rows"]])
    covs_keepdiag[d] = (Fc.T @ Fc) / (len(Fc) - 1)
def linear_cka(A, B):
    num = np.linalg.norm(A.T @ B, "fro") ** 2
    den = np.linalg.norm(A.T @ A, "fro") * np.linalg.norm(B.T @ B, "fro")
    return float(num / den)
CKA = pd.DataFrame(np.nan, index=DOMAINS, columns=DOMAINS)
for i, a in enumerate(DOMAINS):
    for j, b in enumerate(DOMAINS):
        CKA.loc[a, b] = linear_cka(covs[a], covs[b]) if i != j else 1.0
CKA.to_csv("outputs/q4_cka_matrix.csv")

# ---------- CKA–ΔBA 关联（42 域对单元） ----------
pairs = [(s, t) for s in DOMAINS for t in DOMAINS if s != t]
cka_v = np.array([CKA.loc[s, t] for s, t in pairs])
dba_v = np.array([DBA.loc[s, t] for s, t in pairs])
from scipy.stats import spearmanr
rho = spearmanr(cka_v, dba_v).statistic
# 7 域 block bootstrap：重采样域（有放回），取重采样集合内的域对
rng = np.random.default_rng(SPLIT_SEED)
dom_idx = {d: i for i, d in enumerate(DOMAINS)}
boot_rhos = []
for _ in range(N_BOOT):
    pick = rng.choice(len(DOMAINS), size=len(DOMAINS), replace=True)
    sel_domains = [DOMAINS[i] for i in dict.fromkeys(pick)]
    pi, pj, pv = [], [], []
    for a in sel_domains:
        for b in sel_domains:
            if a != b:
                pi.append(cka_v[pairs.index((a, b))])
                pj.append(dba_v[pairs.index((a, b))])
    if len(set(pi)) > 2:
        boot_rhos.append(spearmanr(pi, pj).statistic)
ci_lo, ci_hi = np.percentile(boot_rhos, [2.5, 97.5])
# 域级置换检验：置换 ΔBA 矩阵的域标签（保持结构），双侧 p
perm_rhos = []
rngp = np.random.default_rng(SPLIT_SEED + 1)
dba_mat = DBA.values.copy()
cka_mat = CKA.values.copy()
mask = ~np.eye(len(DOMAINS), dtype=bool)
for _ in range(N_PERM):
    perm = rngp.permutation(len(DOMAINS))
    pr = spearmanr(cka_mat[mask], dba_mat[np.ix_(perm, perm)][mask]).statistic
    perm_rhos.append(pr)
p_val = float(np.mean(np.abs(perm_rhos) >= abs(rho)))
# 敏感性：CKA 含对角变体的 ρ
cka_v_kd = np.array([linear_cka(covs_keepdiag[s], covs_keepdiag[t]) for s, t in pairs])
rho_kd = float(spearmanr(cka_v_kd, dba_v).statistic)
res = dict(rho=float(rho), ci_lo=float(ci_lo), ci_hi=float(ci_hi),
           perm_p=p_val, n_pairs=len(pairs), n_boot=N_BOOT, n_perm=N_PERM,
           cka_implementation="covariance-CKA（各域样本不相交，标准 Kornblith 线性 CKA 的 Gram 矩阵不可用；"
                              "以各域中心化特征协方差矩阵(1536×1536,去对角)为数据矩阵计算线性 CKA——"
                              "度量域间特征二阶共变结构相似度，非 Kornblith 原定义，论文按此改述）",
           sensitivity_cka_keepdiag_rho=rho_kd,
           block_bootstrap="7 域有放回重采样→取重采样集合内全部域对→Spearman",
           permutation="ΔBA 矩阵域标签置换（保持 7×7 结构），双侧 p",
           s5_statistic="非对角 BA 的 95%CI 含 0.5 计数（CAM_BA）")
json.dump(res, open("outputs/q4_cka_delta_spearman.json", "w"), indent=2, ensure_ascii=False)
print(f"[CKA-ΔBA] Spearman ρ={rho:.4f} CI=[{ci_lo:.4f},{ci_hi:.4f}] perm p={p_val:.4f}")
print(f"=== Q4 完成 ({time.time()-t0:.0f}s, smoke={SMOKE}) ===")
