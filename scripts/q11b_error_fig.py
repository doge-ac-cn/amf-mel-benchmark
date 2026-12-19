#!/usr/bin/env python3
# q11b_error_fig.py — supplementary Figure S2 from the deterministic error picks in
# outputs/q11_robustness_summary.json (produced by scripts/q11_robustness.py).
# 3x3 grid: FP on zero-AMF slides, FNs on AMF crops, misclassified contested crops.
# Run from repo root: ~/.venvs/amf-mel/bin/python scripts/q11b_error_fig.py
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ROOT = os.getcwd()
PATCH_DIR = os.path.join(ROOT, "data", "midog25_atypical", "patches",
                         "MIDOG25_Binary_Classification_Train_Set")

FIG = os.path.join(ROOT, "outputs", "figures")
os.makedirs(FIG, exist_ok=True)

res = json.load(open(os.path.join(ROOT, "outputs", "q11_robustness_summary.json")))
picks = res["error_picks"]
tags = ["FP on zero-AMF slide", "FN on AMF crop", "misclassified, contested crop"]
INK = "#1a1a1a"
plt.rcParams.update({"font.size": 9, "figure.dpi": 300})

fig, axs = plt.subplots(3, 3, figsize=(5.4, 5.8))
for gi, tag in enumerate(tags):
    rows = [r for r in picks if r["tag"] == tag]
    assert len(rows) == 3, (tag, len(rows))
    for ci, r in enumerate(rows):
        ax = axs[gi, ci]
        img = Image.open(os.path.join(PATCH_DIR, r["image_id"]))
        ax.imshow(img)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_linewidth(0.6)
        lab = (f"pred {'AMF' if r['y_true'] == 0 else 'NMF'} | p={r['p_amf']:.2f}")
        ax.set_xlabel(lab, fontsize=7.5, labelpad=2)
        if ci == 0:
            ax.set_title(tag, fontsize=9, loc="left", pad=4)
fig.suptitle("The three most confident errors of each type, selected deterministically\n"
             "from the frozen out-of-fold predictions of the primary configuration",
             fontsize=9, y=0.995)
fig.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig(os.path.join(FIG, "figS2_error_examples.png"), bbox_inches="tight", dpi=300)
fig.savefig(os.path.join(FIG, "figS2_error_examples.svg"), bbox_inches="tight")
print("saved figS2_error_examples.png")
for r in picks:
    print(r)
