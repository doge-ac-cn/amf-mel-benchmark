# Verbatim excerpts: AMF/NMF morphological criteria and annotation protocol

Verbatim excerpts of the morphological criteria and annotation-protocol statements used in the study, captured from the official sources (arXiv HTML full texts and the Zenodo record page). Quotation marks mark verbatim text; sources are given per section.

## 1. MIDOG 2025 official challenge paper (arXiv:2606.07368v1, 2026-06-05)

### 1.1 AMF definition (§1)

> "An AMF can be histologically identified in cells exhibiting abnormal division due to chromosome segregation errors [30, 11]. This asymmetric cell division can lead to daughter cells with an abnormal number of chromosomes (aneuploidy)..."

### 1.2 Track 2 task definition (§1)

> "Track 2: Atypical mitotic figure classification. The second task required the binary classification of image patches sized 128×128 px, centered on confirmed MF as either normal or atypical. This track was motivated by the emerging prognostic relevance of AMF and provided the first large-scale, multi-domain, multi-scanner dataset of normal and atypical mitotic figures for public use, comprising 11,939 MF across the seven domains [111] provided by the MIDOG++ [7] dataset."

### 1.3 Training-set annotation (§2.1)

> "...we released an additional public training dataset of AMF, encompassing annotations for all 11,939 MF of the MIDOG++ dataset [111]. **For the annotation process and dataset characteristics of the training datsets we refer to the previous publications.**" (sic, "datsets" as in the original)

### 1.4 Test-set Track 2 annotation protocol (§2.2)

> "The annotations were done **in accordance with the guide for identification of AMF by Donovan et al. [30]**. For all confirmed MF, cell patches (30 microns) were cropped from the image and independently shown to two pathologists (CAB, VW). In case of disagreement, a third expert (TAD) again rendered the final decision."

> [30] = T. A. Donovan, F. M. Moore, C. A. Bertram, R. Luong, P. Bolfa, R. Klopfleisch, H. Tvedten, E. N. Salas, D. B. Whitley, M. Aubreville, et al. (2021) **Mitotic figures—normal, atypical, and imposters: a guide to identification.** Veterinary pathology 58(2), pp. 243–257.

### 1.5 Balanced accuracy (§2.4)

> "For the second track, the main metric was BA (balanced accuracy). ... **The BA is defined as average recall across all classes**, and spans values between 0.5 (chance) to 1.0 (perfect classification)."

### 1.6 Majority vote (Discussion)

> "However, we estimate the impact of this deviation to be low, given that **both annotation workflows conducted final decision through a majority vote by three pathologists**."

## 2. AMi-Br dataset paper (arXiv:2501.04467v2)

### 2.1 Morphological criteria (§2.1)

> "**Normal MFs** were defined by the characteristic morphologies of the different phases (**1. prometaphase, 2. metaphase, 3. ring-shape metaphase, 4. ana- and telophase**), as previously described [donovan2021mitotic]. **AMFs** included the following categories: **1. polar asymmetry (1A. bipolar asymmetry, 1B. tri- and multipolar asymmetry), 2. chromosome segregation abnormalities (including lagging chromosomes and bridging chromosomes) and 3. other atypical morphologies (such as dispersed chromosome fragments)**, based on previous definitions [lashen2022characteristics, ohashi2018prognostic, bertram2023atypical]. **If segregation abnormalities occurred concurrently with polar asymmetry or other AMFs, the MF was assigned to the latter label class.**"

### 2.2 Three-expert blinded protocol (§2.2)

> "All three annotators (CAB, VW and TAD) received image patches (128 × 128 pixels) centered around the original MF annotations and were asked to **independently (blinded to the other annotators) classify them into normal and atypical morphologies**"; "...subclassified all MFs using **a three expert majority vote**."

## 3. MIDOG 2025 Atypical Training Set, Zenodo record page (v1, accessed 2026-10-21)

> "The MIDOG 2025 Atypical Training Set contains atypical and normal mitotic figure subclassification for the entire MIDOG++ dataset, encompassing 11,939 mitotic figures from all 7 domains of MIDOG++ ... **we provide a three expert blinded majority vote result** ..." (the page also announces that a newer version of the record is available)

Official file md5: CSV `73afb530b32854568e14262190d8544a`, zip `c68b09c51dda154aef798e8df094b8dc` — byte-identical to the mirror download used in this study.

## 4. Majority-vote column versus strict per-row majority

Factual note: the official majority column differs from a strict per-row majority vote in 49 of 11,937 deduplicated corpus rows (0.4%) and in 11 of 1,150 melanoma rows (1.0%); all deviant rows carry three expert labels, and the column takes the minority label on them. The official labels are used as-is in this study; the deviant rows are released as `majority_mismatch_rows.csv`. The reason for this deviation cannot be determined from the public files.
