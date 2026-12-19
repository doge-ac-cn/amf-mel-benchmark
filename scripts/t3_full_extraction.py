#!/usr/bin/env python3

# 产物：data/features/uni2h_fp16.npy + virchow2_fp16.npy(gitignored; not redistributed)
#       outputs/feature_index.csv（行序账本，git 可追踪派生元数据）
#       logs/features_sha256.txt（特征矩阵指纹）

import json, os, sys, time, hashlib
import numpy as np
import pandas as pd
import torch
import timm
import torch.nn as nn
from PIL import Image

REPO = "data/midog25_atypical/patches/MIDOG25_Binary_Classification_Train_Set"

CSV = "data/midog25_atypical/MIDOG25_Atypical_Classification_Train_Set.csv"

OUT = "data/features"
BATCH = 128
IMG_MEAN = (0.485, 0.456, 0.406)
IMG_STD = (0.229, 0.224, 0.225)
dev = "cuda"

# ---------- 规范行序：去重 CSV 按 image_id 数值序（唯一账本，后续 CV/LODO 全部引用本序） ----------
df = pd.read_csv(CSV).drop_duplicates()
df["img_num"] = df["image_id"].str.removesuffix(".png").astype(int)
df = df.sort_values("img_num", kind="stable").reset_index(drop=True)
df["row_id"] = np.arange(len(df), dtype=np.int64)
assert len(df) == 11937
paths = [f"{REPO}/{i}" for i in df["image_id"]]
for p in paths[:50]:
    assert os.path.isfile(p), p

os.makedirs(OUT, exist_ok=True)
df[["row_id", "img_num", "image_id", "filename", "coordinateX", "coordinateY", "Tumor", "Scanner",
    "Origin", "Species", "expert1", "expert2", "expert3", "majority"]].to_csv(
    "outputs/feature_index.csv", index=False)

def load_batch(idx):
    xs = []
    for i in idx:
        im = Image.open(paths[i]).convert("RGB").resize((224, 224), Image.BILINEAR)
        a = np.asarray(im, dtype=np.float32) / 255.0
        a = (a - np.array(IMG_MEAN, dtype=np.float32)) / np.array(IMG_STD, dtype=np.float32)
        xs.append(a.transpose(2, 0, 1))
    return torch.from_numpy(np.stack(xs))

def sha16(arr):
    return hashlib.sha256(np.ascontiguousarray(arr)).hexdigest()


#   array_sha256 = np.ascontiguousarray(数组缓冲) 的 SHA256（重载 npy 后可复算）
#   file_sha256  = .npy 文件字节级 SHA256（sha256sum 口径，与 array 级差 128B npy 头）
def file_sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 22), b""):
            h.update(c)
    return h.hexdigest()

report = {"n": len(df), "batch": BATCH, "arms": {}}


m_uni = timm.create_model("vit_huge_patch14_224", num_classes=0,
                          img_size=224, patch_size=14, depth=24, num_heads=24, init_values=1e-5,
                          embed_dim=1536, mlp_ratio=2.66667 * 2, reg_tokens=8, class_token=True,
                          no_embed_class=True, mlp_layer=timm.layers.SwiGLUPacked, act_layer=nn.SiLU,
                          dynamic_img_size=True)
m_uni.load_state_dict(torch.load("models/uni2h/pytorch_model.bin", map_location="cpu", weights_only=True), strict=True)
m_uni = m_uni.eval().to(dev, dtype=torch.float16)

m_v2 = timm.create_model("vit_huge_patch14_224", mlp_layer=timm.layers.SwiGLUPacked, act_layer=nn.SiLU,
                         mlp_ratio=5.3375, reg_tokens=4, init_values=1e-5,
                         global_pool="", dynamic_img_size=True, num_classes=0)
from safetensors.torch import load_file
m_v2.load_state_dict(load_file("models/virchow2/model.safetensors"), strict=True)
m_v2 = m_v2.eval().to(dev, dtype=torch.float16)

@torch.inference_mode()
def extract(model, tag, post):
    out = np.empty((len(df), post["dim"]), dtype=np.float16)
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    for s in range(0, len(df), BATCH):
        idx = range(s, min(s + BATCH, len(df)))
        x = load_batch(idx).to(dev, dtype=torch.float16)
        o = model(x)
        if post["mode"] == "cls":
            assert o.ndim == 2 and o.shape[1] == 1536, o.shape
            e = o
        else:  # virchow2: 261 tokens → skip 4 reg → concat[cls, mean(patch)]
            assert o.ndim == 3 and o.shape[1] == 261, o.shape
            e = torch.cat([o[:, 0], o[:, 5:].mean(dim=1)], dim=1)
        out[s:s + len(idx)] = e.half().cpu().numpy()
        if s % (BATCH * 20) == 0:
            print(f"[{tag}] {s}/{len(df)} {time.time()-t0:.0f}s", flush=True)
    dt = time.time() - t0
    peak = torch.cuda.max_memory_allocated() / 2**30
    assert np.isfinite(out.astype(np.float32)).all(), f"{tag} 非有限值"
    print(f"[{tag}] 完成 {out.shape} {dt:.0f}s ({len(df)/dt:.1f} crop/s) peakVRAM={peak:.2f}GiB")
    return out, {"sec": round(dt, 1), "crop_per_sec": round(len(df) / dt, 1),
                 "peak_vram_gib": round(peak, 2), "dim": post["dim"]}

e_uni, r_uni = extract(m_uni, "UNI2-h", {"mode": "cls", "dim": 1536})
e_v2, r_v2 = extract(m_v2, "Virchow2", {"mode": "concat", "dim": 2560})
report["arms"] = {"uni2h": r_uni, "virchow2": r_v2}

np.save(f"{OUT}/uni2h_fp16.npy", e_uni)
np.save(f"{OUT}/virchow2_fp16.npy", e_v2)

h_uni, h_v2 = sha16(e_uni), sha16(e_v2)
fu, fv = file_sha(f"{OUT}/uni2h_fp16.npy"), file_sha(f"{OUT}/virchow2_fp16.npy")
report["array_sha256"] = {"uni2h_fp16.npy": h_uni, "virchow2_fp16.npy": h_v2,
                          "source_csv": hashlib.sha256(open(CSV, "rb").read()).hexdigest()}
report["file_sha256"] = {"uni2h_fp16.npy": fu, "virchow2_fp16.npy": fv}

# 完整性：melanoma 子集行数对账（feature_index 中 Tumor 过滤）
fi = pd.read_csv("outputs/feature_index.csv")
mel_n = int((fi["Tumor"] == "human melanoma").sum())
mel_amf = int(((fi["Tumor"] == "human melanoma") & (fi["majority"] == "AMF")).sum())
report["melanoma_in_index"] = {"n": mel_n, "amf": mel_amf}
ok = mel_n == 1150 and mel_amf == 271
print(f"[对账] index 中 melanoma {mel_n}/AMF {mel_amf} {'PASS' if ok else 'FAIL'}")

os.makedirs("logs", exist_ok=True)
with open("logs/features_sha256.txt", "w") as f:
    f.write(f"# T3 全库特征指纹（2026-10-21；行序=outputs/feature_index.csv，源CSV口径见 outputs/t3_full_extraction_report.json）\n")
    f.write(f"# 语义：array_sha256=数组缓冲哈希(np.ascontiguousarray)；file_sha256=.npy 文件字节级(sha256sum 口径，与 array 级差 128B 头)\n")
    f.write(f"array {h_uni}  uni2h_fp16.npy   ({e_uni.shape[0]}x{e_uni.shape[1]} fp16)\n")
    f.write(f"array {h_v2}  virchow2_fp16.npy ({e_v2.shape[0]}x{e_v2.shape[1]} fp16)\n")
    f.write(f"file  {file_sha(f'{OUT}/uni2h_fp16.npy')}  uni2h_fp16.npy\n")
    f.write(f"file  {file_sha(f'{OUT}/virchow2_fp16.npy')}  virchow2_fp16.npy\n")
with open("outputs/t3_full_extraction_report.json", "w") as f:
    json.dump(report, f, indent=2, ensure_ascii=False)

sys.exit(0 if ok else 1)
