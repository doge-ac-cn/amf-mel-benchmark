#!/usr/bin/env python3
# Q5 reference arm A: LoRA-lite (Virchow2 backbone; DINOv3 access was denied)

#   等效覆盖 Q/V/K 路径——论文披露此实现注记）；fp16＋梯度检查点；batch 16（规格 8–16 内）；
#   单配置不做网格：AdamW lr 1e-4、wd 1e-4、≤100 epoch、早停=内层验证折 BA 连续 10 epoch 无改善；
#   沿用 Q3 外5内3 嵌套划分（同 seed/同分箱分层）；外层重训=该种子 3 内折最优轮数中位数（Q3 MLP 同规）；
#   头=Virchow2 官方 2560 concat（cls+mean patch，跳 4 寄存器）→ 2-logit 线性头（类加权 CE，与 Q3 臂同构）。
# 定位=文献方法族在同划分下的参照上限（明示非新方法、非 SOTA 主张）。
# 用法：python scripts/q5_lora_lite.py [--smoke]  （须在仓库根执行）
import argparse, hashlib, json, os, sys, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import timm
from peft import LoraConfig, get_peft_model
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
EPOCH_CAP = 3 if SMOKE else 100
PATIENCE = 10
BATCH = 16
LR, WD = 1e-4, 1e-4
THR = 0.5
SPLIT_SEED = 0
REPO = "data/midog25_atypical/patches/MIDOG25_Binary_Classification_Train_Set"

IMG_MEAN = (0.485, 0.456, 0.406)
IMG_STD = (0.229, 0.224, 0.225)
dev = "cuda"

# ---------- 数据：melanoma + Q3 同款折叠 ----------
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
for p in paths[:5]:
    assert os.path.isfile(p)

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

# ---------- 模型：Virchow2（registry 锁定配方）+ LoRA r=8 on qkv + 2560-concat 头 ----------
def build_model(seed=None):
    if seed is not None:
        torch.manual_seed(seed)

    backbone = timm.create_model("vit_huge_patch14_224", mlp_layer=timm.layers.SwiGLUPacked,
                                 act_layer=nn.SiLU, mlp_ratio=5.3375, reg_tokens=4,
                                 init_values=1e-5, global_pool="", dynamic_img_size=True,
                                 num_classes=0)
    from safetensors.torch import load_file
    backbone.load_state_dict(load_file("models/virchow2/model.safetensors"), strict=True)
    lcfg = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0, bias="none",
                      target_modules=["qkv"])   # 不设 task_type：纯模块包装，forward 原样透传 timm
    model = get_peft_model(backbone, lcfg)
    model.base_model.model.grad_checkpointing = True

    return model, nn.Linear(2560, 2)

def freeze_base_unfreeze_lora(model, head):
    """基座全冻结→恢复 LoRA 适配器可训练去）。"""

    for p in model.base_model.model.parameters():
        p.requires_grad_(False)
    for n, p in model.named_parameters():
        if "lora_" in n:
            p.requires_grad_(True)
    trainable = [p for p in model.parameters() if p.requires_grad] + list(head.parameters())
    n_par = sum(p.numel() for p in trainable)
    assert n_par > 1_000_000, f"可训练参数 {n_par} 异常——LoRA 未解冻)"
    return trainable, n_par

def forward_features(model, x):
    out = model(x)                                  # peft 包装后仍返回 token 序列 [B,261,1280]
    assert out.ndim == 3 and out.shape[1] == 261, out.shape
    cls, patch = out[:, 0], out[:, 5:]              # 跳 4 寄存器
    return torch.cat([cls, patch.mean(dim=1)], dim=1)

def train_one(tr_rows, va_rows, y, seed, max_epoch=EPOCH_CAP, ret_best=False):
    """训练一轮：早停=验证折 BA patience 10。返回 (best_state(lora+头), best_head, best_ep, best_ba, n_par)。"""
    model, head = build_model(seed=seed)
    model = model.to(dev)
    head = head.to(dev)
    trainable, n_par = freeze_base_unfreeze_lora(model, head)
    opt = torch.optim.AdamW(trainable, lr=LR, weight_decay=WD)
    scaler = torch.amp.GradScaler("cuda")
    lossf = nn.CrossEntropyLoss(weight=torch.tensor(
        [len(tr_rows) / (2 * (len(tr_rows) - int(y[tr_rows].sum()))),
         len(tr_rows) / (2 * int(y[tr_rows].sum()))], device=dev))
    xt, yt = load_batch(tr_rows), torch.from_numpy(y[tr_rows])
    best_ba, best_ep, best_state, best_head = -1.0, 0, None, None
    gtorch = torch.Generator().manual_seed(seed)
    for ep in range(1, max_epoch + 1):
        model.train(); head.train()
        perm = torch.randperm(len(yt), generator=gtorch)
        for s in range(0, len(yt), BATCH):
            b = perm[s:s + BATCH]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                emb = forward_features(model, xt[b].to(dev))
                loss = lossf(head(emb), yt[b].to(dev))
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update()
        model.eval(); head.eval()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
            pv = []
            for s in range(0, len(va_rows), 64):
                pv.append(head(forward_features(model, load_batch(va_rows[s:s+64]).to(dev)
                                               ).float()).softmax(1)[:, 1].cpu().numpy())
        pv = np.concatenate(pv)
        ba = balanced_accuracy_score(y[va_rows], (pv >= THR).astype(int))
        if ba > best_ba:
            best_ba, best_ep = ba, ep

            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()
                          if "lora_" in k}
            best_head = {k: v.detach().clone() for k, v in head.state_dict().items()}
        elif ep - best_ep >= PATIENCE:
            break
    if ret_best:
        return best_state, best_head, best_ep, best_ba, n_par
    missing, unexpected = model.load_state_dict(best_state, strict=False)
    assert not unexpected and all("lora_" not in k for k in missing), (len(missing), len(unexpected))
    head.load_state_dict(best_head)
    return model, head

@torch.no_grad()
def predict(model, head, rows):
    model.eval(); head.eval()
    pv = []
    with torch.amp.autocast("cuda", dtype=torch.float16):
        for s in range(0, len(rows), 64):
            pv.append(head(forward_features(model, load_batch(rows[s:s+64]).to(dev)
                                           ).float()).softmax(1)[:, 1].cpu().numpy())
    return np.concatenate(pv)

t0 = time.time()
results, oof_rows, meta = [], [], {}
for seed in SEEDS:
    oof = np.full(len(mel), np.nan)
    best_eps = []
    for k, (tr, te) in enumerate(outer_folds):
        inner = list(StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SPLIT_SEED)
                     .split(np.zeros(len(tr)), bin_y[tr], groups[tr]))
        eps = []
        for itr, ite in inner:
            _, _, ep, ba_in, n_par = train_one(tr[itr], tr[ite], y, seed * 100 + k,
                                               ret_best=True)
            meta["n_par"] = int(n_par)
            eps.append(ep)
        med_ep = int(np.median(eps))
        best_eps.append(dict(seed=seed, fold=k, epochs_inner=eps, epochs_median=med_ep))
        # 外层重训：恰好训 med_ep 轮取最终权重（与 Q3 MLP 外层规则同源）
        model, head = build_model(seed=seed * 100 + k)
        model = model.to(dev); head = head.to(dev)
        trainable, n_par = freeze_base_unfreeze_lora(model, head)
        opt = torch.optim.AdamW(trainable, lr=LR, weight_decay=WD)
        scaler = torch.amp.GradScaler("cuda")
        lossf = nn.CrossEntropyLoss(weight=torch.tensor(
            [len(tr) / (2 * (len(tr) - int(y[tr].sum()))),
             len(tr) / (2 * int(y[tr].sum()))], device=dev))
        xt, yt = load_batch(tr), torch.from_numpy(y[tr])
        gtorch = torch.Generator().manual_seed(seed * 100 + k)
        model.train(); head.train()
        for ep in range(med_ep):
            perm = torch.randperm(len(yt), generator=gtorch)
            for s in range(0, len(yt), BATCH):
                b = perm[s:s + BATCH]
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    loss = lossf(head(forward_features(model, xt[b].to(dev))), yt[b].to(dev))
                scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        p = predict(model, head, te)
        oof[te] = p
        print(f"[seed{seed} fold{k}] med_ep={med_ep} inner_eps={eps} "
              f"({time.time()-t0:.0f}s)", flush=True)
    assert not np.isnan(oof).any()
    ba = balanced_accuracy_score(y, (oof >= THR).astype(int))
    au = roc_auc_score(y, oof)
    sens = float((oof[y == 1] >= THR).mean()); spec = float((oof[y == 0] < THR).mean())
    results.append(dict(fm="virchow2", head="lora_r8", seed=seed, ba=ba, auroc=au,
                        sens=sens, spec=spec))
    for i in range(len(mel)):
        oof_rows.append(dict(seed=seed, row_id=int(mel.iloc[i]["row_id"]),
                             filename=mel.iloc[i]["filename"], y_true=int(y[i]),
                             p_amf=float(oof[i])))
    print(f"[lora seed{seed}] BA={ba:.4f} AUROC={au:.4f} sens={sens:.4f} spec={spec:.4f}", flush=True)

res = pd.DataFrame(results)
bas = res["ba"].tolist()
peak_vram = torch.cuda.max_memory_allocated() / 2**30
summary = dict(backbone="virchow2 (DINOv3 access request denied)", lora_r=8,
               target_modules=["qkv(融合投影,覆盖Q/V/K 全路径——按投影粒度如实记录)"],
               lora_alpha=16, lora_alpha_rationale="alpha not fixed by the protocol; 16 = 2r convention (peft 0.21.2 默认实为 8）",
               batch=BATCH, lr=LR, wd=WD, epoch_cap=EPOCH_CAP, patience=PATIENCE,
               seeds=SEEDS, seed_rule="torch.manual_seed(seed*100+fold) 于 build_model；打乱 generator 同源",
               trainable_params_note=f"LoRA 适配器+线性头（基座全冻结）",
               n_par=int(meta.get("n_par", -1)),
               grad_checkpointing=True, precision="基座 fp32 + autocast fp16 + GradScaler",
               peak_vram_gib=round(peak_vram, 2),
               smoke=SMOKE,
               ba_mean=float(np.mean(bas)),
               ba_sd=float(np.std(bas, ddof=1)) if len(bas) > 1 else 0.0,
               per_seed=res.to_dict(orient="records"), wall_sec=round(time.time() - t0, 1))
json.dump(summary, open("outputs/q5_lora_summary.json", "w"), indent=2, ensure_ascii=False)
pd.DataFrame(oof_rows).to_csv("outputs/q5_lora_oof.csv.gz", index=False, compression="gzip")
print(f"=== Q5-LoRA 完成 ({time.time()-t0:.0f}s, smoke={SMOKE}) BA={np.mean(bas):.4f}±{(np.std(bas,ddof=1) if len(bas)>1 else 0):.4f} ===")
