#!/usr/bin/env python3

# 定义：对每个可用专家 e：e 的标注 vs 其余可用专家多数票的一致率。
#   2 专家行（701，expert3 缺失）：e vs 另一人（每行 2 个比较对）；
#   3 专家行（449）：e vs 另两人多数票；另两人 1:1 平票时该比较对不可评（剔除并计数披露）。
#   有条件处附 Cohen's κ（2×2，AMF/NMF）。
# 用法：python scripts/q8_loeo.py  （须在仓库根执行）
import hashlib, json, os, sys
import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score


CSV = "data/midog25_atypical/MIDOG25_Atypical_Classification_Train_Set.csv"

df = pd.read_csv(CSV).drop_duplicates()
mel = df[df["Tumor"] == "human melanoma"].reset_index(drop=True)
assert len(mel) == 1150
E = ["expert1", "expert2", "expert3"]

rows_out, tie_log = [], {"excluded_tie_pairs": 0}
pairs_store = []

def loeo_row(row):
    """返回 [(expert_name, expert_label, comparator_label, stratum)]；3 专家他人平票→剔除。"""
    labels = {e: row[e] for e in E if pd.notna(row[e])}
    stratum = f"{len(labels)}experts"
    out = []
    for e, lab in labels.items():
        others = [l for k, l in labels.items() if k != e]
        if len(others) == 1:
            comp = others[0]
        else:
            vc = pd.Series(others).value_counts()
            if vc.iloc[0] > len(others) / 2:
                comp = vc.index[0]
            else:
                tie_log["excluded_tie_pairs"] += 1
                continue
        out.append((e, lab, comp, stratum))
    return out

for _, row in mel.iterrows():
    for e, lab, comp, stratum in loeo_row(row):
        rows_out.append(dict(expert=e, stratum=stratum, expert_label=lab, comparator=comp,
                             agrees=int(lab == comp),
                             image_id=row["image_id"], filename=row["filename"]))
loeo = pd.DataFrame(rows_out)

summary_rows = []
for stratum in ["2experts", "3experts"]:
    sub = loeo[loeo["stratum"] == stratum]
    for e in E + ["ALL"]:
        s = sub if e == "ALL" else sub[sub["expert"] == e]
        if len(s) == 0:
            continue
        # κ 逐专家算（ALL 合并行同一裁片出现多次，κ 不定义——只报一致率）
        rec = dict(stratum=stratum, expert=e, n_evaluable=len(s),
                   agreement=round(float(s["agrees"].mean()), 6))
        if e != "ALL" and len(s) > 1:
            y_e = (s["expert_label"] == "AMF").astype(int).to_numpy()
            y_c = (s["comparator"] == "AMF").astype(int).to_numpy()
            rec["kappa"] = round(float(cohen_kappa_score(y_e, y_c)), 6)
        else:
            rec["kappa"] = None
        summary_rows.append(rec)
        print(f"[LOEO {stratum}/{e}] n={len(s)} agree={rec['agreement']:.4f}"
              + (f" κ={rec['kappa']:.4f}" if rec["kappa"] is not None else ""), flush=True)

# 对账（与 annotator_census.csv：701/449/0）
cen = pd.read_csv("outputs/annotator_census.csv")
def cen_v(scope, metric):
    return int(cen[(cen["scope"] == scope) & (cen["metric"] == metric)]["value"].iloc[0])
assert (loeo["stratum"] == "2experts").sum() == 2 * cen_v("melanoma", "rows_with_2_experts")
assert (loeo["stratum"] == "3experts").sum() + tie_log["excluded_tie_pairs"] == 3 * cen_v("melanoma", "rows_with_3_experts")
assert cen_v("melanoma", "rows_with_1_experts") == 0
print(f"[对账] 2专家比较对 {int((loeo['stratum']=='2experts').sum())}=2×701 ✓；"
      f"3专家 449×3={3*449}，可评 {int((loeo['stratum']=='3experts').sum())} + "
      f"平票剔除 {tie_log['excluded_tie_pairs']} ✓", flush=True)

out = pd.DataFrame(summary_rows)
out.to_csv("outputs/q8_loeo_reference.csv", index=False)
loeo.to_csv("outputs/q8_loeo_pairs.csv.gz", index=False, compression="gzip")
json.dump(dict(tie_excluded_pairs=tie_log["excluded_tie_pairs"],
               definition="e vs 其余可用专家多数票；2专家行每行2比较对；3专家行他人平票剔除",
               kappa_note="Cohen's κ 按 2×2（AMF/NMF）逐专家×分层计算；ALL 行不定义 κ",
               external_anchor="κ=0.195 为跨文献外部锚点（ §3.1）；本表不与之比较",

               source_csv_sha256=hashlib.sha256(open(CSV, "rb").read()).hexdigest(),
               index_sha256=hashlib.sha256(open("outputs/feature_index.csv", "rb").read()).hexdigest()),
          open("outputs/q8_loeo_manifest.json", "w"), indent=2, ensure_ascii=False)
print("=== Q8/T2-b LOEO 完成 ===")
