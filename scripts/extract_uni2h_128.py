#!/usr/bin/env python3
# v1 缺陷：以 img_size=126 建模并剥离 pos_embed → timm init_weights 对 pos_embed 做
#   trunc_normal_ 随机初始化（双进程 SHA256 不同、与训练嵌入近正交），分辨率归因被混淆且不可复现。
# v2 修复：以 img_size=224 建 registry 锁定配方并 strict 加载训练 pos_embed，
#   前向喂 126² 输入由 dynamic_img_size 在线插值（9×9 patch 网格）——隔离纯分辨率变量、可复现。
# 产物：data/features/uni2h_128_fp16.npy（melanoma 1,150 行，行序=outputs/feature_index.csv）
import hashlib, json, time
import numpy as np
import pandas as pd
import torch
import timm
import torch.nn as nn
from PIL import Image

import os as _os, sys as _sys

REPO = "data/midog25_atypical/patches/MIDOG25_Binary_Classification_Train_Set"

IN_SIZE = 126   # 128 不被 patch14 整除→最近可整除 9×14
idx = pd.read_csv("outputs/feature_index.csv")
mel = idx[idx["Tumor"] == "human melanoma"].reset_index(drop=True)
paths = [f"{REPO}/{i}" for i in mel["image_id"]]
IMG_MEAN = (0.485, 0.456, 0.406)
IMG_STD = (0.229, 0.224, 0.225)

m = timm.create_model("vit_huge_patch14_224", img_size=224, patch_size=14, depth=24, num_heads=24,
                      init_values=1e-5, embed_dim=1536, mlp_ratio=2.66667 * 2, reg_tokens=8,
                      class_token=True, no_embed_class=True, mlp_layer=timm.layers.SwiGLUPacked,
                      act_layer=nn.SiLU, dynamic_img_size=True, num_classes=0)
sd = torch.load("models/uni2h/pytorch_model.bin", map_location="cpu", weights_only=True)
m.load_state_dict(sd, strict=True)
m = m.eval().to("cuda", dtype=torch.float16)
pe_sha = hashlib.sha256(np.ascontiguousarray(m.pos_embed.detach().cpu().numpy())).hexdigest()[:16]

out = np.empty((len(mel), 1536), dtype=np.float16)
torch.cuda.reset_peak_memory_stats()
t0 = time.time()
with torch.no_grad():
    for s in range(0, len(mel), 64):
        xs = []
        for loc in range(s, min(s + 64, len(mel))):
            a = np.asarray(Image.open(paths[loc]).convert("RGB").resize(
                (IN_SIZE, IN_SIZE), Image.BILINEAR), dtype=np.float32) / 255.0
            a = (a - np.array(IMG_MEAN, dtype=np.float32)) / np.array(IMG_STD, dtype=np.float32)
            xs.append(a.transpose(2, 0, 1))
        x = torch.from_numpy(np.stack(xs)).to("cuda", dtype=torch.float16)
        o = m(x)
        assert o.ndim == 2 and o.shape[1] == 1536, o.shape
        out[s:s + len(xs)] = o.float().cpu().numpy().astype(np.float16)
np.save("data/features/uni2h_128_fp16.npy", out)
arr_sha = hashlib.sha256(np.ascontiguousarray(out)).hexdigest()
with open("data/features/uni2h_128_fp16.npy", "rb") as f:
    file_sha = hashlib.sha256(f.read()).hexdigest()
meta = dict(n=len(mel), dim=1536, input_size=IN_SIZE,
            pos_embed="v2：img_size=224 strict 加载训练 pos_embed，前向 126² 由 dynamic_img_size 在线插值"
                      "(81 patch=9×14；128 不被 14 整除→取最近可整除 126, 双线性)",
            train_pos_embed_sha256_prefix=pe_sha,
            array_sha256=arr_sha, file_sha256=file_sha,
            peak_vram_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2),
            finite=bool(np.isfinite(out.astype(np.float32)).all()),
            wall_sec=round(time.time() - t0, 1))
json.dump(meta, open("outputs/ablation_a3_128_meta.json", "w"), indent=2)
print("A3 特征落位 v2:", json.dumps(meta, ensure_ascii=False))
