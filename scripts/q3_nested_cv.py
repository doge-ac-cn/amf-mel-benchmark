#!/usr/bin/env python3
# Q3 瘤种内基准（C2）——melanoma 域内嵌套交叉验证

#   外 5 内 3 嵌套 CV，StratifiedGroupKFold 病例级（groups=切片 filename）＋AMF 比例分箱分层
#   四头：H1 线性探针（LR）/ H2 MLP / H3 kNN（距离加权）× 2 FM 臂（UNI2-h 1536 / Virchow2 2560，维度按臂不共享头）
#        ＋朴素下界：常数 NMF（BA=0.5 定义性）与 RGB6+LR
#   阈值 0.5 固定（官方 Track 2 评测口径）；BA=AMF 敏感度与 NMF 特异度之均值
#   类不平衡：主协议 class_weight=balanced（网格含 None 对照；平局取先位=balanced，与主协议一致）


#   （LR/kNN）对种子确定 → 每外折选参一次、5 种子复用该折结果；MLP 逐种子逐外折内层选参

#   外层重训=恰好训练"该种子 3 内折最优轮数中位数"轮并取**该轮最终权重**（不在窗口内挑最优 state）
#   CI：10,000 次病例级（切片级）bootstrap（每配置独立 rng 子流；对每种子分别重算 BA 后取种子均值）
#   特征标准化：StandardScaler 仅在训练拟合（防泄漏）
# 用法：python scripts/q3_nested_cv.py [--smoke]  （须在仓库根执行）
import argparse, hashlib, json, os, sys, time, zlib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

if not os.path.isfile("outputs/feature_index.csv"):
    sys.exit("请在仓库根目录执行（找不到 outputs/feature_index.csv）")

ap = argparse.ArgumentParser()
ap.add_argument("--smoke", action="store_true")
args = ap.parse_args()
SMOKE = args.smoke
SEEDS = [0] if SMOKE else [0, 1, 2, 3, 4]
N_BOOT = 200 if SMOKE else 10000
MLP_MAX_EPOCH = 25 if SMOKE else 200        # --smoke 仅降轮数/种子/bootstrap 量，不改结构与网格
OUTER_SPLITS, INNER_SPLITS, SPLIT_SEED = 5, 3, 0
THR = 0.5

# ---------- 数据（账本=outputs/feature_index.csv，row_id 为行主键） ----------
idx = pd.read_csv("outputs/feature_index.csv")
mel = idx[idx["Tumor"] == "human melanoma"].copy().reset_index(drop=True)
assert len(mel) == 1150 and (mel["majority"] == "AMF").sum() == 271
y = (mel["majority"] == "AMF").to_numpy(np.int64)
groups = mel["filename"].to_numpy()
g = mel.groupby("filename")["majority"].agg(n="size", amf=lambda s: int((s == "AMF").sum()))
ratio = g["amf"] / g["n"]
bin_of_slide = pd.cut(ratio, bins=[-1e-9, 0.0, 0.2, 0.4, 1.0],
                      labels=["=0", "(0,0.2]", "(0.2,0.4]", ">0.4"]).astype(str)
mel["bin"] = mel["filename"].map(bin_of_slide)
bin_y = mel["bin"].to_numpy()
assert set(mel["bin"]) == {"=0", "(0,0.2]", "(0.2,0.4]", ">0.4"}

FEATS = {"uni2h": "data/features/uni2h_fp16.npy", "virchow2": "data/features/virchow2_fp16.npy"}
row_pos = {r: i for i, r in enumerate(idx["row_id"])}
X = {fm: np.load(p).astype(np.float32)[[row_pos[r] for r in mel["row_id"]]] for fm, p in FEATS.items()}
assert X["uni2h"].shape == (1150, 1536) and X["virchow2"].shape == (1150, 2560)

# 朴素下界之 RGB 特征（逐裁片 RGB 通道均值/标准差，6 维）
try:
    rgb = np.load("data/features/rgb6.npy")
    assert rgb.shape[0] == 1150
except Exception:
    from PIL import Image
    REPO = "data/midog25_atypical/patches/MIDOG25_Binary_Classification_Train_Set"

    rgb = np.stack([np.asarray(Image.open(f"{REPO}/{i}").convert("RGB"), dtype=np.float32)
                    for i in mel["image_id"]])
    rgb = np.concatenate([(rgb / 255.0).mean(axis=(1, 2)), (rgb / 255.0).std(axis=(1, 2))], axis=1)
    np.save("data/features/rgb6.npy", rgb.astype(np.float32))
X["rgb6"] = rgb

def scaler_fit_transform(Xtr, Xte):
    sc = StandardScaler().fit(Xtr)
    return sc.transform(Xtr), sc.transform(Xte)

# ---------- 头实现 ----------
# LR 网格：class_weight=balanced 占先位（网格平局取先位 → 与 §5.2 主协议一致）
LR_GRID = [dict(C=c, class_weight=cw) for cw in ["balanced", None] for c in
           [1e-4, 1e-3, 1e-2, 1e-1, 1, 10]]
KNN_GRID = [dict(k=k) for k in [5, 15, 51]]
MLP_GRID = [dict(hidden=h, dropout=d, lr=lr) for h in [64, 256] for d in [0.1, 0.3]
            for lr in [1e-4, 3e-4, 1e-3]]

def fit_lr(Xtr, ytr, Xte, hp, seed):
    m = LogisticRegression(C=hp["C"], class_weight=hp["class_weight"], max_iter=5000,
                           solver="lbfgs", random_state=seed)
    m.fit(Xtr, ytr)
    return m.predict_proba(Xte)[:, 1]

def fit_knn(Xtr, ytr, Xte, hp, seed):
    m = KNeighborsClassifier(n_neighbors=hp["k"], weights="distance")
    m.fit(Xtr, ytr)
    return m.predict_proba(Xte)[:, 1]

class MLP(nn.Module):
    def __init__(self, dim, hidden, dropout):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, 2))
    def forward(self, x):
        return self.net(x)

def train_mlp_epochs(model, opt, lossf, xt, yt, dev, epochs, seed):
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(yt), generator=g)
        for s in range(0, len(yt), 256):
            b = perm[s:s + 256]
            opt.zero_grad()
            lossf(model(xt[b].to(dev)), yt[b].to(dev)).backward()
            opt.step()

def eval_mlp(model, Xa, dev):
    model.eval()
    with torch.no_grad():
        return torch.softmax(model(torch.from_numpy(Xa).to(dev)), dim=1)[:, 1].cpu().numpy()

def fit_mlp_inner(Xtr, ytr, Xva, yva, hp, seed, dim):
    """内层选参训练：早停信号=验证折 BA（patience 20），返回（验证折预测, 最优轮数）。"""
    torch.manual_seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = MLP(dim, hp["hidden"], hp["dropout"]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=1e-4)
    n1 = float((ytr == 1).sum()); n0 = float((ytr == 0).sum())
    w = torch.tensor([len(ytr) / (2 * n0), len(ytr) / (2 * n1)], dtype=torch.float32, device=dev)
    lossf = nn.CrossEntropyLoss(weight=w)
    xt, yt = torch.from_numpy(Xtr), torch.from_numpy(ytr)
    best_ba, best_epoch, best_state = -1.0, 0, None
    for ep in range(1, MLP_MAX_EPOCH + 1):
        train_mlp_epochs(model, opt, lossf, xt, yt, dev, 1, seed + ep)
        ba = balanced_accuracy_score(yva, (eval_mlp(model, Xva, dev) >= THR).astype(int))
        if ba > best_ba:
            best_ba, best_epoch = ba, ep
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        elif ep - best_epoch >= 20:
            break
    model.load_state_dict(best_state)
    return eval_mlp(model, Xva, dev), best_epoch

def fit_mlp_fixed(Xtr, ytr, Xte, hp, seed, dim, epochs):
    """外层重训：恰好训练 epochs 轮，取该轮最终权重（无窗口挑最优）。"""
    torch.manual_seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = MLP(dim, hp["hidden"], hp["dropout"]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=1e-4)
    n1 = float((ytr == 1).sum()); n0 = float((ytr == 0).sum())
    w = torch.tensor([len(ytr) / (2 * n0), len(ytr) / (2 * n1)], dtype=torch.float32, device=dev)
    lossf = nn.CrossEntropyLoss(weight=w)
    train_mlp_epochs(model, opt, lossf, torch.from_numpy(Xtr), torch.from_numpy(ytr), dev,
                     int(epochs), seed)
    return eval_mlp(model, Xte, dev)

HEADS = {
    "H1_lr": dict(grid=LR_GRID, fit=fit_lr, deterministic=True),
    "H2_mlp": dict(grid=MLP_GRID, fit=None, deterministic=False),
    "H3_knn": dict(grid=KNN_GRID, fit=fit_knn, deterministic=True),
}

def metric_row(y_true, p):
    pred = (p >= THR).astype(int)
    sens = float(pred[y_true == 1].mean()) if (y_true == 1).any() else np.nan
    spec = float((pred[y_true == 0] == 0).mean()) if (y_true == 0).any() else np.nan
    tp = float(((pred == 1) & (y_true == 1)).sum())
    f1 = 2 * tp / max(1e-12, (pred == 1).sum() + (y_true == 1).sum())  # = 2TP/(2TP+FP+FN)
    return dict(ba=balanced_accuracy_score(y_true, pred), auroc=roc_auc_score(y_true, p),
                sens=sens, spec=spec, f1=f1)

# ---------- 嵌套 CV 主循环 ----------
t_start = time.time()
outer = StratifiedGroupKFold(n_splits=OUTER_SPLITS, shuffle=True, random_state=SPLIT_SEED)
outer_folds = list(outer.split(mel[["row_id"]], bin_y, groups=groups))
BIN_LABELS = ["=0", "(0,0.2]", "(0.2,0.4]", ">0.4"]
fold_rows = []
for k, (tr, te) in enumerate(outer_folds):
    for role, part in [("train", tr), ("test", te)]:
        sub = mel.iloc[part]
        fold_rows.append(dict(fold=k, role=role, n_slides=sub["filename"].nunique(),
                              n_mf=len(part), n_amf=int(y[part].sum()),
                              **{f"rows_{b}": int((sub["bin"] == b).sum()) for b in BIN_LABELS},
                              **{f"slides_{b}": int(sub.loc[sub["bin"] == b, "filename"].nunique())
                                 for b in BIN_LABELS}))
    assert set(mel.iloc[tr]["bin"]) == set(BIN_LABELS), f"外折 {k} 训练侧缺箱"
    assert (y[te] == 1).any() and (y[te] == 0).any(), f"外折 {k} 测试侧单类"
pd.DataFrame(fold_rows).to_csv("outputs/q3_fold_composition.csv", index=False)

def select_and_fit(xkey, fm_label, head, seed=None):
    """逐外折独立内层选参（无跨折缓存）→ 外层重训/预测 → OOF。"""
    Xf = X[xkey]
    oof = np.full(len(mel), np.nan)
    sel_rows = []
    for k, (tr, te) in enumerate(outer_folds):
        inner = StratifiedGroupKFold(n_splits=INNER_SPLITS, shuffle=True, random_state=SPLIT_SEED)
        inner_folds = list(inner.split(np.zeros(len(tr)), bin_y[tr], groups[tr]))
        scores = []
        for gi, hp in enumerate(HEADS[head]["grid"]):
            bas, eps = [], []
            for itr, ite in inner_folds:
                Xtr_s, Xte_s = scaler_fit_transform(Xf[tr][itr], Xf[tr][ite])
                ytr_, yte_ = y[tr][itr], y[tr][ite]
                if head == "H2_mlp":
                    p, ep = fit_mlp_inner(Xtr_s, ytr_, Xte_s, yte_, hp, (seed or 0) * 100 + k,
                                          Xf.shape[1])
                    eps.append(ep)
                else:
                    p = HEADS[head]["fit"](Xtr_s, ytr_, Xte_s, hp, seed or 0)
                bas.append(balanced_accuracy_score(yte_, (p >= THR).astype(int)))
            scores.append((float(np.mean(bas)), gi, (float(np.median(eps)) if eps else None),
                           [int(e) for e in eps]))
        mean_ba, gi, med_ep, ep_list = max(scores, key=lambda s: (s[0], -s[1]))
        hp = HEADS[head]["grid"][gi]
        Xtr_s, Xte_s = scaler_fit_transform(Xf[tr], Xf[te])
        if head == "H2_mlp":
            p = fit_mlp_fixed(Xtr_s, y[tr], Xte_s, hp, (seed or 0) * 100 + k, Xf.shape[1],
                              med_ep if med_ep else 1)
        else:
            p = HEADS[head]["fit"](Xtr_s, y[tr], Xte_s, hp, seed or 0)
        sel_rows.append(dict(fm=fm_label, head=head, seed=(seed if seed is not None else 0), fold=k,
                             grid_idx=gi, mean_inner_ba=round(mean_ba, 4),
                             epochs_median=(int(med_ep) if med_ep is not None else None),
                             epochs_inner=ep_list, **hp))
        oof[te] = p
    assert not np.isnan(oof).any()
    return oof, sel_rows

results, sel_all, oof_rows = [], [], []
for fm in ["uni2h", "virchow2"]:
    for head in ["H1_lr", "H2_mlp", "H3_knn"]:
        per_seed = {}
        seed_list = SEEDS if not HEADS[head]["deterministic"] else [None]
        for seed in seed_list:
            oof, selr = select_and_fit(fm, fm, head, seed)
            m = metric_row(y, oof)
            key = seed if seed is not None else 0
            per_seed[key] = m
            for r in selr:
                r["fm"], r["head"] = fm, head
                sel_all.append(r)
            for i in range(len(mel)):
                oof_rows.append(dict(fm=fm, head=head, seed=key,
                                     row_id=int(mel.iloc[i]["row_id"]), filename=mel.iloc[i]["filename"],
                                     y_true=int(y[i]), p_amf=float(oof[i])))
        ks = sorted(per_seed)
        bas = [per_seed[k]["ba"] for k in ks]
        results.append(dict(fm=fm, head=head, n_seeds=len(bas),
                            ba_mean=float(np.mean(bas)),
                            ba_sd=float(np.std(bas, ddof=1)) if len(bas) > 1 else 0.0,
                            auroc=float(np.mean([per_seed[k]["auroc"] for k in ks])),
                            sens=float(np.mean([per_seed[k]["sens"] for k in ks])),
                            spec=float(np.mean([per_seed[k]["spec"] for k in ks])),
                            f1=float(np.mean([per_seed[k]["f1"] for k in ks]))))
        print(f"[{fm}/{head}] BA={np.mean(bas):.4f}±{(np.std(bas, ddof=1) if len(bas)>1 else 0):.4f} "
              f"AUROC={results[-1]['auroc']:.4f} sens={results[-1]['sens']:.4f} "
              f"spec={results[-1]['spec']:.4f}", flush=True)

# ---------- 朴素下界 ----------
m_const = metric_row(y, np.zeros(len(mel)))
results.append(dict(fm="naive", head="constant_nmf", n_seeds=1, ba_mean=m_const["ba"], ba_sd=0.0,
                    auroc=m_const["auroc"], sens=m_const["sens"], spec=m_const["spec"],
                    f1=m_const["f1"]))
for i in range(len(mel)):
    oof_rows.append(dict(fm="naive", head="constant_nmf", seed=0, row_id=int(mel.iloc[i]["row_id"]),
                         filename=mel.iloc[i]["filename"], y_true=int(y[i]), p_amf=0.0))
print(f"[naive/constant_nmf] BA={m_const['ba']:.4f}（定义性下界）", flush=True)

oof_rgb, selr = select_and_fit("rgb6", "naive", "H1_lr", None)
for r in selr:
    r["fm"], r["head"] = "naive", "rgb6_lr"
    sel_all.append(r)
m_rgb = metric_row(y, oof_rgb)
results.append(dict(fm="naive", head="rgb6_lr", n_seeds=1, ba_mean=m_rgb["ba"], ba_sd=0.0,
                    auroc=m_rgb["auroc"], sens=m_rgb["sens"], spec=m_rgb["spec"], f1=m_rgb["f1"]))
for i in range(len(mel)):
    oof_rows.append(dict(fm="naive", head="rgb6_lr", seed=0, row_id=int(mel.iloc[i]["row_id"]),
                         filename=mel.iloc[i]["filename"], y_true=int(y[i]), p_amf=float(oof_rgb[i])))
print(f"[naive/rgb6_lr] BA={m_rgb['ba']:.4f}", flush=True)

# ---------- 病例级 bootstrap CI（每配置独立 rng 子流；naive/constant 为定义性不进 CI） ----------
print("bootstrap...", flush=True)
oof_df = pd.DataFrame(oof_rows)
uniq = np.unique(groups)
slide_rows = {s: np.where(groups == s)[0] for s in uniq}
boot = {}
for fm, head in [(f, h) for f in ["uni2h", "virchow2"] for h in ["H1_lr", "H2_mlp", "H3_knn"]] + \
                [("naive", "rgb6_lr")]:
    sub = oof_df[(oof_df["fm"] == fm) & (oof_df["head"] == head)]
    seeds_oof = sorted(sub["seed"].unique())
    mats = {int(s): sub[sub["seed"] == s].sort_values("row_id")["p_amf"].to_numpy()
            for s in seeds_oof}
    for mt in mats.values():
        assert len(mt) == len(mel)
    assert mel["row_id"].is_monotonic_increasing, "账本行序漂移：bootstrap 索引对齐失效"
    rng = np.random.default_rng([SPLIT_SEED, zlib.crc32(f"{fm}/{head}".encode())])
    bas = np.empty(N_BOOT)
    for b in range(N_BOOT):
        pick = rng.choice(len(uniq), size=len(uniq), replace=True)
        idxs = np.concatenate([slide_rows[uniq[i]] for i in pick])
        bas[b] = np.mean([balanced_accuracy_score(y[idxs], (mats[s][idxs] >= THR).astype(int))
                          for s in seeds_oof])
    lo, hi = np.percentile(bas, [2.5, 97.5])
    boot[f"{fm}/{head}"] = (float(lo), float(hi))
    print(f"[boot {fm}/{head}] CI=[{lo:.4f}, {hi:.4f}]", flush=True)

res_df = pd.DataFrame(results)
res_df["ci_lo"] = [boot.get(f"{r.fm}/{r.head}", (np.nan, np.nan))[0] for r in res_df.itertuples()]
res_df["ci_hi"] = [boot.get(f"{r.fm}/{r.head}", (np.nan, np.nan))[1] for r in res_df.itertuples()]
res_df["main_config_apriori"] = (res_df["fm"] == "uni2h") & (res_df["head"] == "H1_lr")
res_df.to_csv("outputs/q3_benchmark_table.csv", index=False)
pd.DataFrame(sel_all).to_csv("outputs/q3_selected_hypers.csv", index=False)
oof_df.to_csv("outputs/q3_oof_predictions.csv.gz", index=False, compression="gzip")

manifest = dict(
    split_seed=SPLIT_SEED, outer_splits=OUTER_SPLITS, inner_splits=INNER_SPLITS,
    splitter="sklearn StratifiedGroupKFold(shuffle=True, random_state=0), groups=filename, strata=AMF-ratio-bin",
    bins="[-1e-9,0.0,0.2,0.4,1.0] labels [=0,(0,0.2],(0.2,0.4],>0.4] 右闭未舍入",
    threshold=THR, seeds=SEEDS, n_bootstrap=N_BOOT, smoke=SMOKE,
    feature_index_sha256=hashlib.sha256(open("outputs/feature_index.csv", "rb").read()).hexdigest(),
    heads="H1 LR(6C×2cw,max_iter5000,lbfgs) / H2 MLP(按臂维度 1536/2560→{64,256}→2,ReLU,drop{0.1,0.3},AdamW lr{1e-4,3e-4,1e-3},wd1e-4,batch256,≤200ep) / H3 kNN(k{5,15,51},distance) / 常数NMF / RGB6+LR",
    mlp_earlystop="内层选参：早停信号=内层验证折 BA，patience 20；外层重训：恰好训练内折最优轮数中位数轮，取该轮最终权重",
    selection="内层选参逐外折独立执行（无跨折缓存）；LR/kNN 种子确定→每外折选参一次 5 种子复用；MLP 逐种子逐折（种子偏移 seed*100+fold）",
    scaling="StandardScaler 仅训练折拟合",
    bootstrap="切片级重采样 10,000 次，每配置独立 rng 子流 default_rng([0,crc32(fm/head)])，每种子分别算 BA 取均值；注记：Q4 配对 ΔBA 需另起单一共享重采样索引流（§8.2 同一重采样索引），不复用本边际 CI 子流",
    main_config_apriori="UNI2-h + H1",
)
json.dump(manifest, open("outputs/q3_split_manifest.json", "w"), indent=2, ensure_ascii=False)
print(f"\n=== Q3 完成 ({time.time()-t_start:.0f}s, smoke={SMOKE}) ===")
