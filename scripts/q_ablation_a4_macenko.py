#!/usr/bin/env python3
# 消融 A4 v2：染色归一——主协议（关）vs Macenko 开（仅源域拟合）vs oracle（目标域拟合，单列不参与主张）

#   （load_rgb /255 → OD → 重构 0-1 clip）；③FM 换 UNI2-h（主配置臂，原误载 Virchow2 混入 FM 效应）。
# Macenko 参考实现（Beer 2014 / StainTools 惯例）：OD 空间 SVD、角度 0.03~π/2、百分位 α=1、
#   浓度 99% 缩放、参考浓度上限 [1.9705, 1.0308]（H,E 序）。
# 仅源域拟合：stain 矩阵只从训练切片采样（每训练切片 1 个完整 224² patch）；oracle 变体=全切片拟合，仅作上界参考。
# 特征：UNI2-h 224²（registry 配方）逐外折重提取；下游=Q3 同款嵌套 LR 网格。
# 用法：python scripts/q_ablation_a4_macenko.py [--smoke]
import argparse, hashlib, json, time, zlib
import numpy as np
import pandas as pd
import torch
import timm
import torch.nn as nn
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import balanced_accuracy_score

ap = argparse.ArgumentParser()
ap.add_argument("--smoke", action="store_true")
args = ap.parse_args()
SMOKE = args.smoke
THR = 0.5
SPLIT_SEED = 0
BATCH = 64
N_BOOT = 200 if SMOKE else 2000
C_LIST = [1e-4, 1e-3, 1e-2, 1e-1, 1, 10]
GRID_FULL = [dict(C=c, class_weight=cw) for cw in ["balanced", None] for c in C_LIST]
import os as _os, sys as _sys

REPO = "data/midog25_atypical/patches/MIDOG25_Binary_Classification_Train_Set"

IMG_MEAN = (0.485, 0.456, 0.406)
IMG_STD = (0.229, 0.224, 0.225)
dev = "cuda"

idx = pd.read_csv("outputs/feature_index.csv")
mel = idx[idx["Tumor"] == "human melanoma"].reset_index(drop=True)
y = (mel["majority"] == "AMF").to_numpy(np.int64)
groups = mel["filename"].to_numpy()
g = mel.groupby("filename")["majority"].agg(n="size", amf=lambda s: int((s == "AMF").sum()))
mel["bin"] = mel["filename"].map(pd.cut(g["amf"] / g["n"], bins=[-1e-9, 0.0, 0.2, 0.4, 1.0],
                              labels=["=0", "(0,0.2]", "(0.2,0.4]", ">0.4"]).astype(str))
bin_y = mel["bin"].to_numpy()

_cache = {}
def load_rgb(rows):
    xs = []
    for i in rows:
        if i not in _cache:
            im = Image.open(f"{REPO}/{mel.iloc[i]['image_id']}").convert("RGB").resize(
                (224, 224), Image.BILINEAR)
            _cache[i] = np.asarray(im, dtype=np.float32) / 255.0   # 0-1 贯通
        xs.append(_cache[i])
    return np.stack(xs)

def od(a):
    """0-1 输入的吸光度（白→0，黑→大）。(a+1)/256 形式仅适用于 0-255 像素——此处曾致语义颠倒。"""
    return -np.log(a + 1e-6)

def estimate_stain(imgs_01, alpha=1, beta=0.15):
    o = od(imgs_01).reshape(-1, 3)
    o = o[(o > beta).all(axis=1)]
    if len(o) < 100:
        return None
    _, _, vt = np.linalg.svd(o, full_matrices=False)
    v = vt[:2].T
    proj = o @ v
    phi = np.arctan2(proj[:, 1], proj[:, 0])
    ang = (phi + 2 * np.pi) % (np.pi / 2)
    keep = (ang > 0.03) & (ang < np.pi / 2 - 0.03)
    if keep.sum() < 10:
        return None
    phi = ang[keep]
    s1 = np.percentile(phi, alpha); s2 = np.percentile(phi, 100 - alpha)
    v1 = v @ np.array([np.cos(s1), np.sin(s1)])
    v2 = v @ np.array([np.cos(s2), np.sin(s2)])
    for vec in (v1, v2):

        if vec.sum() < 0:
            vec *= -1
    return np.stack([v1, v2] if v1[0] < v2[0] else [v2, v1])   # H 先（红通道 OD 更小）

def transform(imgs_01, stain_matrix):
    o = od(imgs_01.reshape(-1, 3))
    conc = np.linalg.lstsq(stain_matrix.T, o.T, rcond=None)[0]
    maxc = np.percentile(conc, 99, axis=1, keepdims=True)
    maxref = np.array([1.9705, 1.0308])[:, None]
    conc = conc / (maxc + 1e-12) * maxref
    rec = np.exp(-np.clip((stain_matrix.T @ conc).T, 0, 10.0))   # OD=-ln(I) 的逆，输出 0-1
    return np.clip(rec.reshape(imgs_01.shape), 0.0, 1.0)

m = timm.create_model("vit_huge_patch14_224", mlp_layer=timm.layers.SwiGLUPacked,
                      act_layer=nn.SiLU, mlp_ratio=2.66667 * 2, reg_tokens=8, class_token=True,
                      no_embed_class=True, init_values=1e-5, embed_dim=1536, depth=24,
                      num_heads=24, dynamic_img_size=True, num_classes=0)

sd = torch.load("models/uni2h/pytorch_model.bin", map_location="cpu", weights_only=True)
m.load_state_dict(sd, strict=True)
m = m.eval().to(dev, dtype=torch.float16)

@torch.no_grad()
def extract(imset):   # [n,224,224,3] 0-1 → CLS 1536
    feats = []
    for s in range(0, len(imset), BATCH):
        a = (imset[s:s+BATCH] - np.array(IMG_MEAN, dtype=np.float32)) / np.array(IMG_STD, dtype=np.float32)
        x = torch.from_numpy(a.transpose(0, 3, 1, 2)).to(dev, dtype=torch.float16)
        o = m(x)
        assert o.ndim == 2 and o.shape[1] == 1536
        feats.append(o.float().cpu().numpy())
    return np.concatenate(feats)

t0 = time.time()
outer = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SPLIT_SEED)
             .split(np.zeros(len(mel)), bin_y, groups))
oof_src, oof_oracle = np.full(len(mel), np.nan), np.full(len(mel), np.nan)
rng = np.random.default_rng(SPLIT_SEED)
for k, (tr, te) in enumerate(outer):
    fit_slides = np.unique(groups[tr])
    px = [load_rgb([np.where(groups == s)[0][rng.integers(len(np.where(groups == s)[0]))]]
                   ).reshape(-1, 3) for s in fit_slides]
    sm_src = estimate_stain(np.concatenate(px))
    o_all = od(load_rgb(list(range(len(mel))))).reshape(-1, 3)
    sm_orc = estimate_stain(o_all[(o_all > 0.15).all(axis=1)][::7])
    assert sm_src is not None and sm_orc is not None, k
    arms = {}
    for name, sm in [("src", sm_src), ("oracle", sm_orc)]:
        tr_im = transform(load_rgb(tr), sm)
        te_im = transform(load_rgb(te), sm)
        Ftr, Fte = extract(tr_im), extract(te_im)
        inner = list(StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SPLIT_SEED)
                     .split(np.zeros(len(tr)), bin_y[tr], groups[tr]))
        scores = []
        for gi, hp in enumerate(GRID_FULL):
            bas = []
            for itr, ite in inner:
                sc = StandardScaler().fit(Ftr[itr])
                mm = LogisticRegression(C=hp["C"], class_weight=hp["class_weight"],
                                        max_iter=5000, solver="lbfgs", random_state=SPLIT_SEED
                                        ).fit(sc.transform(Ftr[itr]), y[tr][itr])
                p = mm.predict_proba(sc.transform(Ftr[ite]))[:, 1]
                bas.append(balanced_accuracy_score(y[tr][ite], (p >= THR).astype(int)))
            scores.append((float(np.mean(bas)), gi))
        _, gi = max(scores, key=lambda s: (s[0], -s[1]))
        hp = GRID_FULL[gi]
        sc = StandardScaler().fit(Ftr)
        mm = LogisticRegression(C=hp["C"], class_weight=hp["class_weight"], max_iter=5000,
                                solver="lbfgs", random_state=SPLIT_SEED).fit(sc.transform(Ftr), y[tr])
        arms[name] = mm.predict_proba(sc.transform(Fte))[:, 1]
    oof_src[te] = arms["src"]; oof_oracle[te] = arms["oracle"]
    print(f"[A4 fold{k}] src/oracle 完成 ({time.time()-t0:.0f}s)", flush=True)

assert not np.isnan(oof_src).any() and not np.isnan(oof_oracle).any()
ba_src = balanced_accuracy_score(y, (oof_src >= THR).astype(int))
ba_orc = balanced_accuracy_score(y, (oof_oracle >= THR).astype(int))
uniq = np.unique(groups); srows = {s: np.where(groups == s)[0] for s in uniq}
rngb = np.random.default_rng([SPLIT_SEED, zlib.crc32(b"A4")])
dbs = np.empty(N_BOOT)
for b in range(N_BOOT):
    pick = rngb.choice(len(uniq), size=len(uniq), replace=True)
    idl = np.concatenate([srows[uniq[i]] for i in pick])
    dbs[b] = 0.6355742226364243 - balanced_accuracy_score(y[idl], (oof_src[idl] >= THR).astype(int))
lo, hi = np.percentile(dbs, [2.5, 97.5])
res = dict(ablation="A4_macenko_source_fit", ba=ba_src, ci_lo_of_dba_vs_main=float(lo),
           ci_hi_of_dba_vs_main=float(hi),
           dba_ci_note="非配对口径：常数主配置冻结值 0.6356 − 重采样 BA_abl 分布（保守、CI 含 0 结论稳健）；"
                       "未与主配置 OOF 同索引配对",
           ba_oracle_target_fit=float(ba_orc),
           oracle_note="oracle=目标域全切片拟合 stain，§7.2 单列上界，不参与任何主张",
           note="Macenko 仅训练切片拟合（每训练切片采样 1 个完整 224² patch）；"
                "主协议（关）=0.6356；FM=UNI2-h 主配置臂",
           smoke=SMOKE, wall_sec=round(time.time()-t0, 1),
           index_sha256=hashlib.sha256(open("outputs/feature_index.csv", "rb").read()).hexdigest())
json.dump(res, open("outputs/ablation_a4_macenko.json", "w"), indent=2, ensure_ascii=False)
pd.DataFrame(dict(row_id=mel["row_id"].to_numpy(), y_true=y, p_amf=oof_src)).to_csv(
    "outputs/ablation_a4_oof.csv.gz", index=False, compression="gzip")
print(f"[A4_macenko src] BA={ba_src:.4f}（主协议关=0.6356；ΔBA CI [{lo:.4f},{hi:.4f}] 非配对保守口径）| "
      f"[oracle] BA={ba_orc:.4f}")
