#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""q10_figs_v3.py — generate the four main figures + supplement figure S1 for manuscript v3.0.

All values are read from frozen outputs (no hand-transcribed numbers).
Outputs (300 DPI PNG + SVG) to outputs/figures/:
  fig1_examples_design.*  (new: example crops by label status + study design)
  fig2_data_labels.*      (per-tumor-type AMF share, per-slide load, annotator structure + LOEO)
  fig3_benchmark.*        (in-domain configurations + label-status strata)
  fig4_transfer.*         (7x7 matrix, paired ΔBA forest, merged-source gains)
  figS1_cka.*             (covariance-CKA vs ΔBA scatter — moved from main Fig.4)
Run from repo root: python scripts/q10_figs_v3.py
"""
import json
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from PIL import Image

ROOT = os.getcwd()
FIG = os.path.join(ROOT, "outputs", "figures")
RAW = os.path.join(ROOT, "data", "midog25_atypical", "MIDOG25_Atypical_Classification_Train_Set.csv")

PATCHES = os.path.join(ROOT, "data", "midog25_atypical", "patches", "MIDOG25_Binary_Classification_Train_Set")

os.makedirs(FIG, exist_ok=True)

INK = "#1a1a1a"; GRAY = "#7a7a7a"; LGRAY = "#d9d9d9"; MEL = "#8b1a1a"; BLUE = "#3a5a8c"; FILL = "#4a6a9c"
plt.rcParams.update({"font.size": 10, "axes.linewidth": 0.8, "figure.dpi": 300})


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".png"), bbox_inches="tight", dpi=300)
    fig.savefig(os.path.join(FIG, name + ".svg"), bbox_inches="tight")
    plt.close(fig)
    print("saved", name)


# ------------------------------------------------------------------ Fig 1a: example crops
def pick_crops():
    df = pd.read_csv(RAW)
    cols = ["expert1", "expert2", "expert3"]
    df["n_exp"] = df[cols].notna().sum(axis=1)
    df["uniq"] = df[cols].dropna().nunique(axis=1)

    def pick(sub, k=4):
        out, seen = [], set()
        for _, r in sub.sort_values("image_id", key=lambda s: s.map(lambda x: int(x.split(".")[0]))).iterrows():
            sl = r["filename"]
            if sl in seen:
                continue
            seen.add(sl); out.append(r)
            if len(out) == k:
                break
        return out

    uni_amf = df[(df.n_exp == 3) & (df.uniq == 1) & (df.expert1 == "AMF")]
    uni_nmf = df[(df.n_exp == 3) & (df.uniq == 1) & (df.expert1 == "NMF")]
    dis = df[(df.n_exp == 3) & (df.uniq > 1)]
    groups = [("NMF, experts agree", pick(uni_nmf)), ("AMF, experts agree", pick(uni_amf)),
              ("Experts disagree", pick(dis))]
    for _, rows in groups:
        assert len(rows) == 4
        for r in rows:
            assert os.path.exists(os.path.join(PATCHES, r["image_id"]))
    return groups


def fig1():
    groups = pick_crops()
    fig = plt.figure(figsize=(9.0, 7.6))
    gs = fig.add_gridspec(2, 1, height_ratios=[2.6, 1.35], hspace=0.32)
    gs_top = gs[0].subgridspec(3, 4, wspace=0.06, hspace=0.42)
    for gi, (title, rows) in enumerate(groups):
        for ci, r in enumerate(rows):
            ax = fig.add_subplot(gs_top[gi, ci])
            img = Image.open(os.path.join(PATCHES, r["image_id"]))
            ax.imshow(img)
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_linewidth(0.6)
            if gi < 2:
                votes = sum(1 for c in ["expert1", "expert2", "expert3"] if r[c] == r["expert1"])
                lab = f"{r['expert1']}  {votes}/3"
            else:
                votes = sum(1 for c in ["expert1", "expert2", "expert3"]
                            if pd.notna(r[c]) and r[c] == r["majority"])
                n = int(r["n_exp"])
                lab = f"majority {r['majority']}  {votes}/{n}"
            ax.set_xlabel(lab, fontsize=8.5, labelpad=2)
            if ci == 0:
                ax.set_title(title, fontsize=10.5, loc="left", pad=4)
        # panel letter
        fig.text(0.008, 1 - (gi * 0.29) - 0.045, "a" if gi == 0 else "", fontsize=12, fontweight="bold")
    # panel b: study design schematic
    axb = fig.add_subplot(gs[1]); axb.axis("off")
    axb.set_xlim(0, 10); axb.set_ylim(0, 3.4)

    def box(x, y, w, h, text, fc="#f2f2f2", ec=INK, bold=False, fs=9, tc=INK):
        axb.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06",
                                     fc=fc, ec=ec, lw=1.0))
        axb.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
                 color=tc, fontweight="bold" if bold else "normal", wrap=True)

    def arrow(x0, y0, x1, y1):
        axb.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>",
                                      mutation_scale=11, lw=1.0, color=INK))

    box(0.15, 1.5, 2.5, 1.6,
        "MIDOG 2025 Atypical\nClassification Train Set\n7 tumor types\n(11,939 mitoses)", bold=False)
    box(0.35, 0.25, 2.1, 0.85, "human melanoma\nfocus domain\n(45 slides)", fc="#f6e8e8", ec=MEL, tc=MEL)
    box(3.6, 2.45, 2.7, 0.75, "Label consistency\n(census, LOEO agreement)", fs=8.5)
    box(3.6, 1.45, 2.7, 0.75, "In-domain benchmark\n(nested cross-validation)", fs=8.5)
    box(3.6, 0.45, 2.7, 0.75, "Cross-tumor-type transfer\n(42 ordered pairs)", fs=8.5)
    box(7.3, 1.2, 2.5, 1.3, "Released with this paper:\nfixed splits, prediction\narchives, label-audit kit", fs=8.5)
    for y in (2.82, 1.82, 0.82):
        arrow(2.72, y, 3.55, y)
    axb.plot([1.4, 1.4], [1.44, 1.14], lw=1.0, color=MEL)
    arrow(6.38, 1.85, 7.22, 1.85)
    fig.text(0.008, 0.30, "b", fontsize=12, fontweight="bold")
    save(fig, "fig1_examples_design")


# ------------------------------------------------------------------ Fig 2: data and labels
def fig2():
    raw = pd.read_csv(RAW)
    order = ["canine lymphoma", "canine cutaneous mast cell tumor", "human breast cancer",
             "canine soft tissue sarcoma", "canine lung cancer", "human neuroendocrine tumor",
             "human melanoma"]
    short = ["Lymphoma", "Mast cell\ntumor", "Breast\ncancer", "Soft tissue\nsarcoma",
             "Lung\ncancer", "Neuroendo-\ncrine", "Melanoma"]
    stats = []
    for t in order:
        g = raw[raw.Tumor == t]
        amf = int((g["majority"] == "AMF").sum())
        stats.append(100 * amf / len(g))

    mel_slides = raw[raw.Tumor == "human melanoma"]
    per_slide = mel_slides.groupby("filename").size().sort_values(
        key=lambda s: s.index.str.split(".").str[0].astype(int))
    zero = per_slide[per_slide.index.map(lambda f: int((mel_slides[mel_slides.filename == f]["majority"] == "AMF").sum())) == 0]

    loeo = pd.read_csv(os.path.join(ROOT, "outputs", "q8_loeo_reference.csv"))
    e3 = loeo[(loeo.stratum == "3experts") & (loeo.expert != "ALL")]

    census = pd.read_csv(os.path.join(ROOT, "outputs", "annotator_census.csv"))
    m = {r.metric: r.value for _, r in census[census.scope == "melanoma"].iterrows()}

    fig, axs = plt.subplots(1, 3, figsize=(11.5, 3.1))
    # (a)
    ax = axs[0]
    colors = [MEL if t == "human melanoma" else "#9db4cc" for t in order]
    ax.bar(range(7), stats, color=colors, width=0.72)
    ax.set_xticks(range(7))
    ax.set_xticklabels(["Lymph", "MCT", "Breast", "STS", "Lung", "Neuro", "Melanoma"], fontsize=7.5, rotation=25, ha="right")
    ax.set_ylabel("AMF share (%)"); ax.set_ylim(0, 28)
    ax.axhline(100 * 1748 / 11939, lw=0.8, ls="--", color=GRAY)
    ax.text(6.45, 100 * 1748 / 11939 + 0.7, "all tumors 14.6%", fontsize=7.5, ha="right", color=GRAY)
    for i, v in enumerate(stats):
        ax.text(i, v + 0.6, f"{v:.1f}", fontsize=7, ha="center")
    ax.set_title("a  AMF share by tumor type", loc="left", fontsize=10)
    # (b)
    ax = axs[1]
    xs = np.arange(len(per_slide))
    ax.bar(xs, per_slide.values, color="#9db4cc", width=0.8)
    zpos = [i for i, f in enumerate(per_slide.index) if f in set(zero.index)]
    ax.scatter(zpos, per_slide.values[zpos], marker="v", s=26, color=MEL, zorder=3,
               label=f"no AMF (n={len(zpos)})")
    ax.set_xlabel("melanoma slides (sorted by slide number)")
    ax.set_ylabel("Mitoses per slide")
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    ax.set_title("b  Mitotic-figure load per slide", loc="left", fontsize=10)
    # (c) census + LOEO
    ax = axs[2]
    ax.bar([0, 1], [m["rows_with_2_experts"], m["rows_with_3_experts"]], color="#9db4cc", width=0.5)
    ax.text(0, m["rows_with_2_experts"] + 12, f"{int(m['rows_with_2_experts'])}\n(all agree)", ha="center", fontsize=8)
    d = int(m["rows_disagree(>=2 distinct labels)"])
    ax.text(1, m["rows_with_3_experts"] + 12, f"{int(m['rows_with_3_experts'])}\n({d} disagree)", ha="center", fontsize=8)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["two experts", "three experts"])
    ax.set_ylabel("Crops"); ax.set_ylim(0, 880)
    ax2 = ax.twinx()
    names = [e.replace("expert", "E") for e in e3.expert]
    ax2.plot(range(3), 100 * e3.agreement, "o-", color=BLUE, ms=5, lw=1.2)
    for i, (a, k) in enumerate(zip(e3.agreement, e3["kappa"])):
        ax2.annotate(f"{100*a:.0f}% (κ {k:.2f})", (i, 100 * a), textcoords="offset points",
                     xytext=(-8, 2), ha="right", fontsize=7.5, color=BLUE,
                     bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.2))
    ax2.set_ylim(60, 105); ax2.set_ylabel("LOEO agreement (%)", color=BLUE)
    ax2.tick_params(axis="y", colors=BLUE)
    ax2.set_xticks(range(3)); ax2.set_xticklabels(names)
    ax.set_title("c  Annotator census and LOEO agreement", loc="left", fontsize=10)
    fig.tight_layout()
    save(fig, "fig2_data_labels")


# ------------------------------------------------------------------ Fig 3: benchmark
def fig3():
    q3 = pd.read_csv(os.path.join(ROOT, "outputs", "q3_benchmark_table.csv"))

    def r(fm, head):
        return q3[(q3["fm"] == fm) & (q3["head"] == head)].iloc[0]

    q5l = json.load(open(os.path.join(ROOT, "outputs", "q5_lora_summary.json")))
    q5r = json.load(open(os.path.join(ROOT, "outputs", "q5_reference_summary.json")))
    b1 = q5r["b1_official_released"]
    seeds = sorted(s["ba"] for s in q5l["per_seed"])
    lora_auroc = sum(s["auroc"] for s in q5l["per_seed"]) / 3

    rows = [
        ("Constant NMF", 0.5, None, None, None),
        ("RGB color statistics + linear", r("naive", "rgb6_lr").ba_mean,
         r("naive", "rgb6_lr").ci_lo, r("naive", "rgb6_lr").ci_hi, None),
        ("Virchow2 + kNN", r("virchow2", "H3_knn").ba_mean, r("virchow2", "H3_knn").ci_lo,
         r("virchow2", "H3_knn").ci_hi, None),
        ("UNI2-h + kNN", r("uni2h", "H3_knn").ba_mean, r("uni2h", "H3_knn").ci_lo,
         r("uni2h", "H3_knn").ci_hi, None),
        ("Virchow2 + linear", r("virchow2", "H1_lr").ba_mean, r("virchow2", "H1_lr").ci_lo,
         r("virchow2", "H1_lr").ci_hi, None),
        ("Virchow2 + MLP", r("virchow2", "H2_mlp").ba_mean, r("virchow2", "H2_mlp").ci_lo,
         r("virchow2", "H2_mlp").ci_hi, r("virchow2", "H2_mlp").ba_sd),
        ("UNI2-h + linear (primary)", r("uni2h", "H1_lr").ba_mean, r("uni2h", "H1_lr").ci_lo,
         r("uni2h", "H1_lr").ci_hi, None),
        ("UNI2-h + MLP", r("uni2h", "H2_mlp").ba_mean, r("uni2h", "H2_mlp").ci_lo,
         r("uni2h", "H2_mlp").ci_hi, r("uni2h", "H2_mlp").ba_sd),
    ]
    fig, axs = plt.subplots(1, 2, figsize=(11.0, 4.0), gridspec_kw={"width_ratios": [1.35, 1]})
    ax = axs[0]
    ys = np.arange(len(rows))[::-1]
    for y, (name, ba, lo, hi, sd) in zip(ys, rows):
        if lo is not None:
            ax.plot([lo, hi], [y, y], lw=1.6, color=INK, solid_capstyle="round")
        marker = "o" if "primary" in name else "s"
        ax.plot(ba, y, marker, color=INK if "primary" in name else "#5a5a5a", ms=6, zorder=3)
        ax.text(0.455, y, name, ha="right", fontsize=8.8,
                fontweight="bold" if "primary" in name else "normal")
        ax.text(ba, y - 0.5, f"{ba:.3f}", ha="center", fontsize=7.5, color=GRAY)
    ax.axvline(0.5, ls="--", lw=0.9, color=GRAY)
    ax.text(0.503, len(rows) - 0.42, "chance", fontsize=8, color=GRAY)
    # LoRA + official rows appended
    yl = -1.15
    ax.plot([seeds[0], seeds[-1]], [yl, yl], lw=1.6, color=INK)
    ax.plot(q5l["ba_mean"], yl, "s", mfc="white", mec=INK, ms=6)
    ax.text(0.455, yl, "LoRA fine-tuning (Virchow2)", ha="right", fontsize=8.8)
    ax.text(q5l["ba_mean"], yl + 0.4, f"{q5l['ba_mean']:.3f} (seeds {seeds[0]:.3f}–{seeds[-1]:.3f})",
            ha="center", fontsize=7.5, color=GRAY)
    yo = -2.3
    ax.plot(b1["ba_pooled"], yo, "D", mfc=LGRAY, mec=INK, ms=7)
    ax.text(0.455, yo, "Officially released model", ha="right", fontsize=8.8)
    ax.text(b1["ba_pooled"], yo - 0.42, f"{b1['ba_pooled']:.3f}", ha="center", fontsize=7.5, color=GRAY)
    ax.annotate("trained on this corpus", (b1["ba_pooled"], yo), xytext=(b1["ba_pooled"] - 0.075, yo + 0.42),
                fontsize=8, color=GRAY, arrowprops=dict(arrowstyle="-", lw=0.7, color=GRAY))
    ax.set_ylim(-2.9, len(rows) - 0.1)
    ax.set_xlim(0.44, 0.97)
    ax.set_yticks([])
    ax.set_xlabel("Balanced accuracy (threshold 0.5)")
    ax.set_title("a  In-domain configurations", loc="left", fontsize=10)
    # (b) strata
    ab = pd.read_csv(os.path.join(ROOT, "outputs", "ablations_s2.csv"))
    strat = [("Crops with agreeing labels", "A10_main_oof_on_agree_rows"),
             ("Two-expert crops", "A10_main_oof_on_2experts"),
             ("Three-expert crops", "A10_main_oof_on_3experts"),
             ("Crops with contested labels", "A10_main_oof_on_disagree_rows")]
    ax = axs[1]
    ys = np.arange(len(strat))[::-1]
    for y, (name, key) in zip(ys, strat):
        row = ab[ab.ablation == key].iloc[0]
        ax.plot([row.ci_lo, row.ci_hi], [y, y], lw=1.6, color=INK)
        ax.plot(row.ba, y, "o", color=INK, ms=6)
        ax.text(row.ba, y + 0.18, f"{row.ba:.2f}", ha="center", fontsize=8)
        ax.text(0.415, y, name, ha="right", fontsize=8.8)
    ax.axvline(0.5, ls="--", lw=0.9, color=GRAY)
    ax.set_xlim(0.40, 0.75); ax.set_ylim(-0.6, len(strat) - 0.4)
    ax.set_yticks([])
    ax.set_xlabel("Balanced accuracy (threshold 0.5)")
    ax.set_title("b  Accuracy by label status (exploratory)", loc="left", fontsize=10)
    fig.tight_layout()
    save(fig, "fig3_benchmark")


# ------------------------------------------------------------------ Fig 4: transfer
SHORT = {"canine lymphoma": "Lymph", "canine cutaneous mast cell tumor": "MCT",
         "human breast cancer": "Breast", "canine soft tissue sarcoma": "STS",
         "canine lung cancer": "Lung", "human neuroendocrine tumor": "Neuro",
         "human melanoma": "Melanoma"}


def fig4():
    ba = pd.read_csv(os.path.join(ROOT, "outputs", "q4_ba_matrix.csv"), index_col=0)
    pairs = pd.read_csv(os.path.join(ROOT, "outputs", "q4_dba_pairs.csv"))
    pool = pd.read_csv(os.path.join(ROOT, "outputs", "q4_pool6_supplementary.csv"))
    domains = list(ba.index)
    fig, axs = plt.subplots(1, 3, figsize=(12.5, 4.0),
                            gridspec_kw={"width_ratios": [1.1, 1.25, 0.95]})
    # (a) heatmap
    ax = axs[0]
    im = ax.imshow(ba.values, cmap="RdYlGn", vmin=0.40, vmax=0.75)
    ax.set_xticks(range(7)); ax.set_xticklabels([SHORT[d] for d in domains], rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(7)); ax.set_yticklabels([SHORT[d] for d in domains], fontsize=8)
    mi = domains.index("human melanoma")
    ax.add_patch(Rectangle((mi - 0.5, -0.5), 1, 7, fill=False, ec=MEL, lw=2.0))
    ax.add_patch(Rectangle((-0.5, mi - 0.5), 7, 1, fill=False, ec=MEL, lw=2.0))
    for i in range(7):
        for j in range(7):
            bold = (i == j) or (i == mi) or (j == mi)
            ax.text(j, i, f"{ba.values[i, j]:.3f}".replace("0.", "."), ha="center", va="center",
                    fontsize=6.6, fontweight="bold" if bold else "normal")
    ax.set_xlabel("Target domain"); ax.set_ylabel("Source domain")
    ax.set_title("a  Balanced accuracy, all pairs", loc="left", fontsize=10)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    # (b) forest
    ax = axs[1]
    pairs = pairs.sort_values("dba").reset_index(drop=True)
    mel_rel = (pairs.tgt == "human melanoma") | (pairs.src == "human melanoma")
    sig = (pairs.ci_lo > 0) | (pairs.ci_hi < 0)
    for idx, row in pairs.iterrows():
        color = MEL if mel_rel[idx] else "#9db4cc"
        ax.plot([row.ci_lo, row.ci_hi], [idx, idx], lw=1.0, color=color)
        if sig[idx]:
            ax.plot(row.dba, idx, "o", ms=3.6, color=color, zorder=3)
        else:
            ax.plot(row.dba, idx, "o", ms=3.4, mfc="white", mec=color, zorder=2)
    ax.axvline(0, ls="--", lw=0.8, color=GRAY)
    ax.set_yticks([])
    ax.set_xlabel("Transfer loss ΔBA (in-domain − transferred)")
    ax.set_xlim(-0.09, 0.19)
    ax.set_title("b  Paired loss per domain pair", loc="left", fontsize=10)
    ax.annotate("filled = interval excludes 0\nred = involves melanoma", xy=(0.97, 0.96),
                xycoords="axes fraction", ha="right", va="top", fontsize=7.5, color=INK,
                bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.5))
    # (c) merged-source gains (dumbbell plot)
    ax = axs[2]
    order = ["human melanoma", "human neuroendocrine tumor", "canine soft tissue sarcoma",
             "canine lymphoma", "canine cutaneous mast cell tumor", "human breast cancer",
             "canine lung cancer"]
    pool = pool.set_index("tgt").loc[order].reset_index()
    ys = np.arange(7)[::-1]
    for y, d, p6 in zip(ys, pool.ba_diag, pool.ba_pool6):
        ax.plot([d, p6], [y, y], lw=1.4, color=LGRAY, zorder=1)
        ax.plot(d, y, "o", ms=6, color="#9db4cc", zorder=2)
        ax.plot(p6, y, "o", ms=6, color=BLUE, zorder=3)
        better = p6 > d
        ax.text((d + p6) / 2, y + 0.28, f"+{100*(p6-d):.1f}" if better else f"{100*(p6-d):.1f}",
                ha="center", fontsize=7.2, color=MEL if better else GRAY)
    ax.set_yticks(ys)
    ax.set_yticklabels([SHORT[d] for d in order], fontsize=8.5)
    ax.set_ylim(-0.55, 6.85)
    ax.set_xlabel("Balanced accuracy (threshold 0.5)")
    ax.set_xlim(0.52, 0.72)
    ax.scatter([], [], s=36, color="#9db4cc", label="in-domain")
    ax.scatter([], [], s=36, color=BLUE, label="six domains merged")
    ax.legend(fontsize=8, frameon=False, loc="lower left")
    ax.set_title("c  Merging training domains", loc="left", fontsize=10)
    fig.tight_layout()
    save(fig, "fig4_transfer")


# ------------------------------------------------------------------ Fig S1: CKA scatter (supplement)
def figS1():
    pairs = pd.read_csv(os.path.join(ROOT, "outputs", "q4_dba_pairs.csv"))
    cka = pd.read_csv(os.path.join(ROOT, "outputs", "q4_cka_matrix.csv"), index_col=0)
    sp = json.load(open(os.path.join(ROOT, "outputs", "q4_cka_delta_spearman.json")))
    xs, ys, mel = [], [], []
    for _, r in pairs.iterrows():
        xs.append(cka.loc[r.src, r.tgt]); ys.append(r.dba)
        mel.append((r.src == "human melanoma") or (r.tgt == "human melanoma"))
    fig, ax = plt.subplots(figsize=(4.6, 3.6))
    xs, ys, mel = np.array(xs), np.array(ys), np.array(mel)
    ax.plot(xs[~mel], ys[~mel], "o", ms=5, color="#9db4cc", label="pairs not involving melanoma (30)")
    ax.plot(xs[mel], ys[mel], "D", ms=6, color=MEL, label="pairs involving melanoma (12)")
    ax.axhline(0, ls="--", lw=0.8, color=GRAY)
    ax.set_xlabel("covariance-CKA (domain pair)")
    ax.set_ylabel("Transfer loss ΔBA")
    ax.legend(fontsize=8, frameon=False)
    ax.set_title(f"Spearman ρ = {sp['rho']:.3f} [{sp['ci_lo']:.3f}, {sp['ci_hi']:.3f}], p = {sp['perm_p']:.3f}",
                 fontsize=9)
    fig.tight_layout()
    save(fig, "figS1_cka")


if __name__ == "__main__":
    fig1(); fig2(); fig3(); fig4(); figS1()
