#!/usr/bin/env python3
# Q5 锚行 B：官方 Track 2 参考算法（EfficientNetV2-M）同划分复跑
# B1（文献参照上限）：官方发布 fold3 权重在 Q3 外折测试集上推理——官方训练总体覆盖本仓
#   外折"测试侧"裁片（内部折划分未公开不可精确核验），只作带污染披露的文献参照行，
#   禁止与嵌套 CV 行同表比显著性（§7.1 口径）。
# B2（同划分干净锚行）：同架构（timm efficientnetv2_m + 单 logit sigmoid 头）ImageNet 预训练，
#   在 Q3 外折训练侧重训——官方仅公开推理容器（训练超参未公开），训练配置为本仓常规固定配置并披露：
#   AdamW lr 1e-4 wd 1e-4、batch 64、≤30 epoch、早停=内层验证折 BA patience 10、类加权 BCE(pos_weight)、
#   预处理与官方 inference.py 逐字一致（Resize 224 双线性 + ImageNet 归一化，p_atyp=1−sigmoid(logit)）。

#   外层训满 max(5, med_ep) 轮取最终权重——v1 运行 med_ep 分布 10×1+2×2+3×{10,12,12}（12/15 折 <5），
#   小样本+类加权下内层 BA 峰值常在第 1 轮，外层仅训 1 epoch 属欠训练混杂（v1 报告 §主发现3、脚注 ‡）；
#   仅改外层，内层早停信号（内层验证折 BA）不动=单变量修订，保 v1/v2 可比。
# 阈值口径：官方 THRESHOLD=0.5 施于 p_normal（等价 p_atyp 0.5，与我们 AMF 概率阈值一致）。
# 用法：python scripts/q5_reference_anchor.py [--smoke]  （须在仓库根执行）
import argparse, hashlib, json, os, sys, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import timm
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from PIL import Image

if not os.path.isfile("outputs/feature_index.csv"):
    sys.exit("请在仓库根目录执行")
ap = argparse.ArgumentParser()
ap.add_argument("--smoke", action="store_true")
args = ap.parse_args()
SMOKE = args.smoke
SEEDS = [0] if SMOKE else [0, 1, 2]
EPOCH_CAP = 3 if SMOKE else 30
PATIENCE = 10
# 外层重训最低轮数下限（v2 修订：见头注）。smoke 取 2：> med_ep=1，覆盖 max() 路径且保持冒烟快速。
MIN_EPOCH_OUTER = 2 if SMOKE else 5
BATCH = 64
LR, WD = 1e-4, 1e-4
THR = 0.5
SPLIT_SEED = 0
REPO = "data/midog25_atypical/patches/MIDOG25_Binary_Classification_Train_Set"

WEIGHTS = "models/reference_docker/efficientnetv2_m_fold3_best.pth"
IMG_MEAN = (0.485, 0.456, 0.406)
IMG_STD = (0.229, 0.224, 0.225)
dev = "cuda"

idx = pd.read_csv("outputs/feature_index.csv")
mel = idx[idx["Tumor"] == "human melanoma"].copy().reset_index(drop=True)
assert len(mel) == 1150
y = (mel["majority"] == "AMF").to_numpy(np.int64)
groups = mel["filename"].to_numpy()
g = mel.groupby("filename")["majority"].agg(n="size", amf=lambda s: int((s == "AMF").sum()))
bin_of_slide = pd.cut(g["amf"] / g["n"], bins=[-1e-9, 0.0, 0.2, 0.4, 1.0],
                      labels=["=0", "(0,0.2]", "(0.2,0.4]", ">0.4"]).astype(str)
mel["bin"] = mel["filename"].map(bin_of_slide)
bin_y = mel["bin"].to_numpy()
paths = [f"{REPO}/{i}" for i in mel["image_id"]]

_cache = {}
def _raw224(i):
    if i not in _cache:
        im = Image.open(paths[i]).convert("RGB").resize((224, 224), Image.BILINEAR)
        _cache[i] = np.asarray(im, dtype=np.uint8)
    return _cache[i]

def load_batch(row_idx):
    xs = []
    for i in row_idx:
        a = _raw224(i).astype(np.float32) / 255.0
        a = (a - np.array(IMG_MEAN, dtype=np.float32)) / np.array(IMG_STD, dtype=np.float32)
        xs.append(a.transpose(2, 0, 1))
    return torch.from_numpy(np.stack(xs))

outer_folds = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SPLIT_SEED)
                   .split(np.zeros(len(mel)), bin_y, groups))

def build_official():
    """与官方 inference.py 的 BinaryEfficientNetV2M 逐字同构（含 'net.' 前缀，保证 state_dict 键对齐）。"""
    class BinaryEfficientNetV2M(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = timm.create_model("efficientnetv2_m", pretrained=False)
            self.net.classifier = nn.Linear(self.net.classifier.in_features, 1)
        def forward(self, x):
            return self.net(x)
    return BinaryEfficientNetV2M().to(dev)

def sha_weights():
    h = hashlib.sha256()
    with open(WEIGHTS, "rb") as f:
        for c in iter(lambda: f.read(1 << 22), b""):
            h.update(c)
    return h.hexdigest()

# ---------- B1：官方发布权重推理（外折测试集；污染披露行） ----------
t0 = time.time()
official = build_official().to(dev)
official.load_state_dict(torch.load(WEIGHTS, map_location=dev), strict=True)
official.eval()
b1_rows, b1_folds = [], []
with torch.no_grad():
    for k, (tr, te) in enumerate(outer_folds):
        pv = []
        for s in range(0, len(te), 64):
            x = load_batch(te[s:s + 64]).to(dev)
            pv.append((1.0 - torch.sigmoid(official(x).squeeze(1))).float().cpu().numpy())
        pv = np.concatenate(pv)
        b1_folds.append(dict(fold=k, ba=balanced_accuracy_score(y[te], (pv >= THR).astype(int))))
        for i in range(len(te)):
            b1_rows.append(dict(anchor="official_released_fold3", seed=0, fold=k,
                                row_id=int(mel.iloc[te[i]]["row_id"]),
                                filename=mel.iloc[te[i]]["filename"], y_true=int(y[te[i]]),
                                p_amf=float(pv[i])))
b1_all = pd.DataFrame(b1_rows)
b1_ba = balanced_accuracy_score(b1_all["y_true"], (b1_all["p_amf"] >= THR).astype(int))
b1_auroc = roc_auc_score(b1_all["y_true"], b1_all["p_amf"])
print(f"[B1 official_released] pooled OOF-test BA={b1_ba:.4f} AUROC={b1_auroc:.4f} "
      f"（污染披露：官方训练总体覆盖本仓外折测试侧裁片，权重亦见外折训练侧）", flush=True)

# ---------- B2：同架构同划分重训（干净锚行） ----------
def train_eval(tr, va, te, seed, max_epoch=EPOCH_CAP, ret_best=False,
               select="best", use_patience=True):
    """select='best'：早停验证折 BA（内层选参用）；select='last'：训满 max_epoch 取最终权重（外层重训，
     outer folds must not use test-fold signals for early stopping or epoch selection). use_patience=False disables patience。"""

    # timm 1.0.30 无 efficientnetv2_m 裸名预训练权重 → ImageNet 预训练源=Google 官方
    # tf_efficientnetv2_m.in1k（21k→1k；架构同 efficientnetv2_m，CNN 尺寸无关，224 推理与官方一致）
    m = timm.create_model("tf_efficientnetv2_m", pretrained=True)
    m.classifier = nn.Linear(m.classifier.in_features, 1)
    m = m.to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=WD)
    scaler = torch.amp.GradScaler("cuda")
    n1 = int(y[tr].sum()); n0 = len(tr) - n1
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(n0 / max(1, n1), device=dev))
    xt, yt = load_batch(tr), torch.from_numpy(y[tr]).float()
    gtorch = torch.Generator().manual_seed(seed)
    best_ba, best_ep, best_state = -1.0, 0, None
    for ep in range(1, max_epoch + 1):
        m.train()
        perm = torch.randperm(len(yt), generator=gtorch)
        for s in range(0, len(yt), BATCH):
            b = perm[s:s + BATCH]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                logit = m(xt[b].to(dev)).squeeze(1)
                loss = lossf(logit, yt[b].to(dev))
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        if select == "best":
            m.eval()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
                pv = np.concatenate([(1 - torch.sigmoid(m(load_batch(va[s:s+64]).to(dev)
                                          ).squeeze(1)).float()).cpu().numpy()
                                     for s in range(0, len(va), 64)])
            ba = balanced_accuracy_score(y[va], (pv >= THR).astype(int))
            if ba > best_ba:
                best_ba, best_ep = ba, ep
                best_state = {k2: v.detach().clone() for k2, v in m.state_dict().items()}
            elif use_patience and ep - best_ep >= PATIENCE:
                break
    if ret_best:
        return best_ep, best_ba
    if select == "best":
        m.load_state_dict(best_state)
    m.eval()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
        pv = np.concatenate([(1 - torch.sigmoid(m(load_batch(te[s:s+64]).to(dev)
                                  ).squeeze(1)).float()).cpu().numpy()
                             for s in range(0, len(te), 64)])
    return pv, best_ep

b2_res, b2_rows, b2_sel = [], [], []
for seed in SEEDS:
    oof = np.full(len(mel), np.nan)
    for k, (tr, te) in enumerate(outer_folds):
        inner = list(StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SPLIT_SEED)
                     .split(np.zeros(len(tr)), bin_y[tr], groups[tr]))
        eps = [train_eval(tr[i], tr[o], tr[o], seed * 100 + k, ret_best=True)[0]
               for i, o in inner]
        med_ep = int(np.median(eps))
        outer_ep = max(MIN_EPOCH_OUTER, med_ep)
        b2_sel.append(dict(seed=seed, fold=k, epochs_inner=eps, epochs_median=med_ep,
                           epochs_outer=outer_ep))
        pv, _ = train_eval(tr, te, te, seed * 100 + k, max_epoch=outer_ep,
                           select="last", use_patience=False)
        oof[te] = pv
        print(f"[B2 seed{seed} fold{k}] med_ep={med_ep} outer_ep={outer_ep} "
              f"({time.time()-t0:.0f}s)", flush=True)

    ba = balanced_accuracy_score(y, (oof >= THR).astype(int))
    b2_res.append(dict(anchor="effnetv2m_same_split", seed=seed, ba=ba,
                       auroc=roc_auc_score(y, oof)))
    for i in range(len(mel)):
        b2_rows.append(dict(anchor="effnetv2m_same_split", seed=seed, fold=-1,
                            row_id=int(mel.iloc[i]["row_id"]), filename=mel.iloc[i]["filename"],
                            y_true=int(y[i]), p_amf=float(oof[i])))
    print(f"[B2 seed{seed}] BA={ba:.4f}", flush=True)

b2_df = pd.DataFrame(b2_res)
summary = dict(
    smoke=SMOKE, seeds=SEEDS, threshold=THR, split_seed=SPLIT_SEED,
    feature_index_sha256=hashlib.sha256(open("outputs/feature_index.csv", "rb").read()).hexdigest(),
    pretrain_source="tf_efficientnetv2_m.in1k（timm 1.0.30 无 efficientnetv2_m 裸名预训练权重；"
                    "架构同 efficientnetv2_m；注：该检查点原生 384²/0.5 归一化，与本仓 224²/ImageNet "
                    "推理口径存在初始化-推理错配，与官方 inference.py 的 224² 用法一致地保留）",
    env_versions=f"torch {torch.__version__} / timm {timm.__version__}",
    official_weights_sha256=sha_weights(),
    b1_official_released=dict(ba_pooled=float(b1_ba), auroc_pooled=float(b1_auroc),
                              per_fold=b1_folds,
                              contamination_disclosure="官方 fold3 权重在 MIDOG 2025 训练集上训练，"
                              "其训练总体覆盖本仓外折\"测试侧\"裁片（此为 B1 虚高的学理根源；"
                              "内部折划分未公开不可精确核验），仅作文献参照上限，禁止与嵌套 CV 行同表比显著性（§7.1）",
                              magnitude_note="BA 0.919 vs 挑战 pooled 0.908：域内无域移+权重见过本域训练数据，"
                              "略高合理；不得解读为超越冠军方案"),
    b2_same_split=dict(recipe=f"ImageNet 预训练→本仓外折重训；AdamW lr1e-4 wd1e-4 batch64 ≤30ep patience10 类加权BCE；"
                       f"外层重训=训满 max({MIN_EPOCH_OUTER}, 内折中位轮数) 轮取最终权重（select=last，无测试折选择信号；"
                       f"v2 修订：设最低 {MIN_EPOCH_OUTER} 轮下限，v1 运行 med_ep=1 占 10/15 折欠训练，仅改外层、内层信号不动）；"
                       f"预处理=官方 inference.py 逐字（Resize224双线性+ImageNet 归一化，p_atyp=1−sigmoid）",
                       outer_epoch_floor=MIN_EPOCH_OUTER,
                       per_fold_selection=b2_sel,
                       revision_note="v2（2026-12-08）：外层最低轮数下限修订；v1 运行（外层=med_ep，BA 0.4053±0.0094）"
                       "archived as q5_reference_summary_v1_frozen_20261021.json (shipped in outputs/)",
                       ba_mean=float(b2_df["ba"].mean()),
                       ba_sd=float(b2_df["ba"].std(ddof=1)) if len(b2_df) > 1 else 0.0,
                       per_seed=b2_df.to_dict(orient="records")),
    wall_sec=round(time.time() - t0, 1))
json.dump(summary, open("outputs/q5_reference_summary.json", "w"), indent=2, ensure_ascii=False)
pd.concat([b1_all, pd.DataFrame(b2_rows)]).to_csv("outputs/q5_reference_oof.csv.gz",
                                                  index=False, compression="gzip")
print(f"=== Q5-参考锚行 完成 ({time.time()-t0:.0f}s, smoke={SMOKE}) "
      f"B1={b1_ba:.4f} B2={b2_df['ba'].mean():.4f}±{(b2_df['ba'].std(ddof=1) if len(b2_df)>1 else 0):.4f} ===")
