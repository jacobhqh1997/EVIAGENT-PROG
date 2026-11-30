# EVIAGENT-PROG

EVIAGENT-PROG connects perioperative evidence review with multimodal progression-free survival (PFS) modeling for bladder cancer. The Evidence Agent keeps findings linked to their source passages. EviProgNet uses case-specific evidence to guide the combination of CT, whole-slide images (WSIs), narrative text, and tabular observations.

This repository contains selected Python components for reading the method. Data loading, language-model integration, image feature extraction, and experiment orchestration are supplied by the caller in a full implementation.

## Workflow

1. **Select records for an assessment.** The three landmarks are before surgery, completion of surgery, and final pathology. Use information available by the corresponding cutoff. Add the operative record at the second landmark and the signed pathology report and linked WSI at the third.
2. **Retrieve and verify evidence.** Select source passages for each field through lexical and semantic retrieval. Keep the document identifier, source offsets, and observation context with each finding. The controller routes unsupported or conflicting outputs to source rechecking or expanded retrieval. A clinician can compare a finding with the linked source and resolve issues that require review.
3. **Prepare the observed inputs and guidance.** Keep CT region features, WSI patch features, text embeddings, and typed tabular observations in separate streams. Build modality context, cross-modal relations, and a patient state profile from grounded observations. Use explicit masks for unavailable or ineligible streams. An available radiology report can contribute text even when the corresponding CT volume is unavailable.
4. **Fuse the four streams.** Context-guided modality calibration (CMC) conditions the streams on modality evidence. For CT, the spatial features are pooled into the tumor, a 5 mm peritumoral rim, and the remaining valid context. For WSI, tissue probabilities and patch coordinates guide spatial reading. Relation-guided feature interaction (RFI) exchanges features between active modality pairs. Patient-conditioned multimodal fusion (PMF) weights the available streams using the patient state profile.
5. **Update the PFS estimate.** A four-interval discrete survival head gives conditional event probabilities and a survival curve. Fit interval boundaries on unique training patients with observed events, and reuse the same boundaries for all landmarks. Apply the same fitted model when the available evidence changes.

## Core files

| Component                | Files                                                                                                                                                                                      | Responsibilities                                                                                                                                   |
| ------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------- |
| Evidence Agent           | [interface.py](eviagent/interface.py), [retrieval.py](eviagent/retrieval.py), [controller.py](eviagent/controller.py), [evidence.py](eviagent/evidence.py)                                     | Assessment landmarks, passage ranking, repair decisions, exact source linking, and a deterministic example of compiling the three guidance groups. |
| CT and WSI               | [ct_regions.py](eviagent/ct_regions.py), [wsi_encoder.py](eviagent/wsi_encoder.py), [prior_query_compiler.py](eviagent/prior_query_compiler.py), [spatial_prior.py](eviagent/spatial_prior.py) | Regional pooling, WSI spatial encoding, and image queries derived from linked observations.                                                        |
| EviProgNet               | [guided_fusion.py](eviagent/guided_fusion.py), [contract_fusion.py](eviagent/contract_fusion.py), [prior_encoder.py](eviagent/prior_encoder.py)                                               | Spatial CMC, pairwise RFI, masked PMF, and typed observation encoding.                                                                             |
| Survival and comparisons | [survival.py](eviagent/survival.py), [ablation.py](eviagent/ablation.py)                                                                                                                     | Discrete survival likelihood, ranking score, interval survival, and modality or guidance switches.                                                 |

## Model interface

The model receives an in-memory package for one patient at one assessment. The four observed inputs use separate masks. The three guidance groups use the keys `intra` (modality context), `inter` (cross-modal relations), and `gen` (patient state). For spatial WSI reading, the caller provides aligned patch features, tissue probabilities, and coordinates. For CT, the caller provides aligned region masks or the three prepooled region tokens. Outcome labels and follow-up are used separately by the survival loss.

The repository contains code and documentation only.
