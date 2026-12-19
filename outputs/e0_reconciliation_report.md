

> 输入指纹：`data/midog25_atypical/MIDOG25_Atypical_Classification_Train_Set.csv` SHA256=`4fccce2d7cfda65c17650077fa0ee63fea0fe16aca552c8e2dc4dd8e6c89f671`（镜像 CSV，Zenodo v1 口径；a newer Zenodo record version is announced on the record page (version check pending)）

> All assertions must pass for the gate to be green; any FAIL aborts.逐项结果见当次运行日志 `the run log shipped with the release`。



1. ①去重→11,937 + 重复行域归属断言：见运行日志 PASS 行；重复行域归属=`['human breast cancer']`（不触及 melanoma）
2. ②复算 45/1,150/271/879 + 全库 11,939/1,748：全 PASS（见 `outputs/c1_table1_draft.csv`）；Wilson 95%CI=[21.2, 26.1]%
3. Majority tie-breaking rule check: **平票行=0**（melanoma 与全库均无 2 专家 1:1 行——全部 7127 个 2 专家行 e1==e2，与挑战论文"第三人仅在分歧时介入"协议一致）；melanoma majority 与严格多数票不一致 11/1150（**1.0%**；全库 49/11937=0.4%，均系 3 专家行中 majority 取少数派，与官方 'three expert blinded majority vote' 口径存在小偏差）→ 主标签仍取官方 majority 列，the released criteria excerpt (docs_amf_definition_excerpt.md) documents the criteria verbatim
4. ④逐箱切片数 + 分箱可行性：{'=0': np.int64(10), '(0,0.2]': np.int64(15), '(0.2,0.4]': np.int64(14), '>0.4': np.int64(6)}（不足 5 的箱：无）
5. ⑤逐行可用专家数普查：melanoma {2: np.int64(701), 3: np.int64(449)}；全库(去重) {2: np.int64(7127), 3: np.int64(4810)}（详见 `outputs/annotator_census.csv`）
6. 逐切片普查：AMF=0 切片 10/45；单切片 1–239（548.tiff=239）；expert3 缺失 701/1150（61%）；分歧行 172/1150（15.0%）

1. `outputs/c1_table1_draft.csv` — 7 瘤种分项统计全表（Table 1 草表，raw+去重双口径）
2. `outputs/s1_melanoma_perslide.csv` — 黑色素瘤 45 切片逐片明细（S1）
3. `outputs/annotator_census.csv` — 标注者普查（逐行可用专家数/分歧行/平票行，melanoma+全库）
4. `docs_amf_definition_excerpt.md` — verbatim AMF criteria and annotation protocol (repository root)

**对账点**：①1150=MIDOG++域7官方数 ✔ ②Σ=11,939/1,748 ✔ ③去重 11,937=zip PNG 数 ✔
