# AMF-MEL — Analysis pipeline and benchmark data

Analysis pipeline and released results for the study *"Atypical mitotic figure classification in human melanoma: in-domain performance and cross-tumor-type transfer with pathology foundation models"*.

The study asks three questions about the human melanoma domain of the public MIDOG 2025 Atypical Classification Train Set: how common atypical mitotic figures (AMFs) are and how consistently experts label them; how accurately frozen pathology foundation-model features classify them; and whether classifiers require melanoma-specific training data. All reported numbers trace to the released result files in `outputs/`, and the analysis chain can be re-run from the released scripts and the public data (feature extraction additionally requires the gated foundation-model weights and a 16 GB GPU).

## Data

The MIDOG 2025 Atypical Classification Train Set (Zenodo record 15188326, CC BY-NC 4.0) is downloaded separately (about 0.43 GB) and unpacked under `data/midog25_atypical/`:

```bash
curl -LO https://midog2025.deepmicroscopy.org/data/MIDOG25_Atypical_Classification_Train_Set.csv
mkdir -p data/midog25_atypical && cp MIDOG25_Atypical_Classification_Train_Set.csv data/midog25_atypical/
curl -LO https://midog2025.deepmicroscopy.org/data/MIDOG25_Atypical_Classification_Train_Set.zip && unzip MIDOG25_Atypical_Classification_Train_Set.zip -d data/midog25_atypical/patches/
```

`data/` in this repository contains the released label CSV (SHA-256 `4fccce2d…`) with checksums. Foundation-model weights (UNI2-h, Virchow2) are gated downloads; loading recipes are in `configs/backbone_registry.json`.

## Repository layout

| Path | Contents |
|---|---|
| `scripts/` | Full analysis pipeline: reconciliation (`t2_reconciliation.py`), feature extraction (`t3_full_extraction.py`), in-domain benchmark (`q3_nested_cv.py`), 7×7 transfer matrix (`q4_lodo_matrix.py`), LoRA and released-model references (`q5_lora_lite.py`, `q5_reference_anchor.py`), ablations (`q_ablations.py`, `q_ablation_a4_macenko.py`), operating points and label consistency (`q8_operating_points.py`, `q8_loeo.py`), figures (`q10_figs_v3.py`), robustness analyses (`q11_robustness.py`, `q11c_allpairs.py`, `q11d_melanoma_ci.py`, `q11b_error_fig.py`) |
| `outputs/` | Released result files: benchmark table, 7×7 matrices with paired intervals, OOF prediction archives, anchor summaries, ablation table, label census, deviant-row list, operating-point and leave-one-expert-out tables, robustness summaries, environment and memory snapshots, final figures |
| `configs/` | Fixed protocol values: backbone registry (fingerprints, licenses, loading recipes), transfer regularization |
| `data/` | Released label CSV (SHA-256 checksummed); place the downloaded image zip here and unzip |
| `docs_amf_definition_excerpt.md` | Verbatim AMF/NMF morphological criteria |

## Reproduction

Environment: Python 3.12, torch 2.14.1, timm 1.0.30, scikit-learn 1.9.1, peft 0.21.2 (`requirements.txt`). Feature extraction requires the gated foundation-model weights and a 16 GB GPU; the linear-model analyses run on CPU from the cached features.

```bash
python scripts/t2_reconciliation.py          # corpus reconciliation
python scripts/t3_full_extraction.py         # feature extraction (gated weights, 16 GB GPU)
python scripts/q3_nested_cv.py               # in-domain benchmark (primary configuration)
python scripts/q4_lodo_matrix.py             # 7x7 transfer matrix
python scripts/q5_lora_lite.py               # LoRA reference
python scripts/q_ablations.py                # sensitivity analyses
python scripts/q8_operating_points.py        # operating points
python scripts/q8_loeo.py                    # leave-one-expert-out agreement
python scripts/q10_figs_v3.py                # generate the figures
python scripts/q11_robustness.py             # robustness analyses
python scripts/extract_uni2h_128.py          # 126-px features for the resolution ablation
python scripts/q_ablation_a4_macenko.py      # stain-normalization ablation
python scripts/q11c_allpairs.py              # all-pairs point estimates
python scripts/q11d_melanoma_ci.py             # supplementary intervals
python scripts/q11b_error_fig.py             # error-example figure
```

`feature_index.csv` maps every crop row to its image and labels; `configs/lodo_apriori.json` records the fixed transfer regularization. Notes: (1) feature extraction (`t3_full_extraction.py`) requires the gated foundation-model weights and a 16 GB GPU; the linear-model analyses run on CPU from the extracted features; (2) the raw audit worksheets of the internal quality-control process are not part of this repository — the audit trail summary is in the manuscript supplementary information (Section S8).

A one-line check of the headline statistics:

```python
import pandas as pd
print(pd.read_csv("data/midog25_atypical/MIDOG25_Atypical_Classification_Train_Set.csv")
      .drop_duplicates().query("Tumor=='human melanoma'").majority.value_counts())
```

## License

Derived tables, fixed splits, evaluation code, and prediction archives are released under **CC BY-NC 4.0** (full legal code: <https://creativecommons.org/licenses/by-nc/4.0/legalcode>), with attribution and the three-expert blinded majority-vote protocol statement. The upstream MIDOG 2025 Atypical Classification Train Set carries the same license. No foundation-model weights, feature matrices, or fine-tuned adapters are redistributed.

## Citation

Citation information and a versioned archive DOI will be added on acceptance.
