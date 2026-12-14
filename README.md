# SFM-PD-SHAP

Code accompanying the article *Speech Foundation Models for Multi-Task Parkinson's Disease Detection: A Cross-Architecture Layer-Wise Benchmarking and Post-Hoc SHAP-Acoustic Subsystem Attribution Framework* (Expert Systems).

The pipeline benchmarks nine frozen speech foundation models (SFMs) layer by layer: Wav2Vec2, HuBERT and WavLM at Base and Large scales, and Whisper at Base, Small and Medium scales. The SFMs are evaluated on three PC-GITA tasks (sustained vowel /a/, /pa-ta-ka/ diadochokinesis (DDK) and sentence reading) and compared with three reference systems: task-specific acoustic features (primary baseline), a generic acoustic feature set applied identically to all tasks (secondary baseline) and a duration-only reference (log recording duration).

Evaluation uses nested speaker-level cross-validation (CV):
- **Outer loop:** stratified 10-fold CV over the 100 speakers.
- **Inner loop:** 5-fold CV over the 90 training speakers of each outer fold. It selects the layer, the classifier and the model.
- **Seed:** 42.

Out-of-fold SHAP values are then mapped to the Respiration & Phonation, Prosody & Speech Timing and Articulation subsystems. The mapping controls for recording duration and for subsystem size.

## Data

PC-GITA (100 Colombian Spanish speakers, 50 PD / 50 HC) is available from its authors upon request. Its owners distribute it under a data-use agreement, and it is **not** included here. This repository contains no audio, embeddings or speaker-level files. The fold assignments are regenerated deterministically by the code.

## Installation

```bash
python -m venv .venv && source .venv/bin/activate   # or a conda environment (Python 3.12)
pip install -r requirements.txt
```

## Paths

| Variable | Meaning |
|---|---|
| `PD_AUDIO_DIR` | Folder with `a-data/`, `pataka/` and `loslibros/` (PC-GITA layout) |
| `PD_BASE_DIR` | Working folder for hidden-state caches, pooled embeddings and results (`results_cv/`) |

When both variables are unset, the code assumes a Kaggle notebook: it looks for the same audio folders under `/kaggle/input` and writes to `/kaggle/working/parkinson`.

## Scripts

| Script | Purpose |
|---|---|
| `common.py`, `common_cv.py` | Shared configuration (models, tasks, paths); outer (10) and inner (5) speaker-level folds; metrics; layer-selection rules |
| `step0_durations.py` | Recording durations and PD vs HC duration comparison (Mann–Whitney) |
| `step1_extract.py` | Hidden-state extraction from the frozen SFMs (all layers) |
| `step1_extract_baseline.py` | Generic acoustic feature set (57 / 60 / 57 features; secondary baseline); holds all extraction settings |
| `step1_extract_baseline_task.py` | Task-specific feature sets (55 / 56 / 57 features) and their subsystem assignment |
| `step2_train_cv.py` | All layers × 4 classifiers (RBF-SVM, linear SVM, random forest, XGBoost), temporal mean pooling |
| `step2_baseline_cv.py` | Acoustic baselines and duration-only reference on the same folds (`--features taskspecific`, `handcrafted`, `duration`) |
| `step2b_duration_probe.py` | Cross-validated ridge probe that decodes log-duration from the pooled embeddings |
| `step2c_save_pooled.py` | Pooled embeddings of every layer, used for SHAP |
| `step3_stats.py` | Layer and system selection (stability-aware rule, cvF1-only rule, final layer); fold statistics; Nadeau–Bengio CIs; corrected resampled *t*-tests; DeLong and McNemar tests; Holm correction |
| `step4_shap_cv.py` | Out-of-fold SHAP for the selected SFM system and the task-specific baseline, with a reproduction check of the explained models |
| `step5_shap_mapping.py` | Duration-controlled SHAP-to-subsystem mapping (permutation threshold τ), permutation enrichment tests, and the unthresholded mapping used for comparison |
| `run_sfm_kaggle.py` | Resumable driver for the GPU part (extraction → training → cache removal) |
| `check_protocol.py` | Consistency checks on folds and predictions (no speaker overlap at any level) |
| `figures/fig1_layer_profiles.py` … `fig4_shap_top_features.py` | Figures 1–4 of the article |
| `figures/tableA3_rule_comparison.py` | Appendix Table A3 (stability-aware vs cvF1-only selection) |

## Running order

```bash
for t in vowel_a ddk sentence; do python step0_durations.py --task $t; done
for t in vowel_a ddk sentence; do
  python step1_extract_baseline.py --task $t        # generic features (first: the next step reads them)
  python step1_extract_baseline_task.py --task $t   # task-specific features
  python step2_baseline_cv.py --task $t --features taskspecific
  python step2_baseline_cv.py --task $t --features handcrafted
  python step2_baseline_cv.py --task $t --features duration
done
python run_sfm_kaggle.py                       # GPU: 9 models x 3 tasks (SFM results)
python run_sfm_kaggle.py --tasks vowel_a --probe   # duration probe (Appendix Table A2)
python run_sfm_kaggle.py --save-pooled         # pooled embeddings for SHAP
for t in vowel_a ddk sentence; do
  python step3_stats.py --task $t
  python check_protocol.py --task $t
  python step4_shap_cv.py --task $t
  python step5_shap_mapping.py --task $t
done
for f in figures/fig*.py; do python $f --out figures_out; done
python figures/tableA3_rule_comparison.py
```

All outputs are written to `$PD_BASE_DIR/results_cv/<task>/`.

## Correspondence with the article

| Article item | Produced by | Output file(s) in `results_cv/<task>/` |
|---|---|---|
| Table 1 (models, checkpoints, layers evaluated) | `common.py` (`MODELS`, `LAYER_SWEEP`) | — |
| Table 2 (cohort) | not produced by this code (PC-GITA metadata) | — |
| Table 3 (selected systems, references, paired tests) | `step3_stats.py` | `summary_<task>.csv`, `tests_<task>.csv` (family `primary`), `system_choices_<task>.csv` |
| Table 4 (BA per SFM and classifier, cross-classifier CoV) | `step3_stats.py` | `cov_classifiers_<task>.csv`, `tests_<task>.csv` (family `model vs task-specific`) |
| Effect of model scale | `step3_stats.py` | `tests_<task>.csv` (family `larger vs smaller`) |
| Selected vs final layer | `step3_stats.py` | `tests_<task>.csv` (family `selected layer vs last layer`) |
| Table 5 (SHAP shares and enrichment) | `step4_shap_cv.py`, `step5_shap_mapping.py` | `shap/subsystems_<task>.csv` (mappings `controlled` and `direct`), `shap/mapping_<task>.csv` (τ, duration and unassigned mass, median \|r\|) |
| Figure 1 | `figures/fig1_layer_profiles.py` | `layer_profile_<task>.csv`, `cov_classifiers_<task>.csv` |
| Figure 2 | `figures/fig2_classifier_sensitivity.py` | `cov_classifiers_<task>.csv` |
| Figure 3 | `figures/fig3_shap_enrichment.py` | `shap/subsystems_<task>.csv` |
| Figure 4 | `figures/fig4_shap_top_features.py` | `shap/features_<task>.csv` |
| Recording duration (Section 5.3) | `step0_durations.py`, `step2_baseline_cv.py --features duration` | `durations_<task>.csv` (in `results_cv/`) |
| Appendix Table A1 (task-specific features, extraction settings) | `step1_extract_baseline.py`, `step1_extract_baseline_task.py` | `cache_baseline_task/<task>/subsystems.json` (in `$PD_BASE_DIR`) |
| Appendix Table A2 (duration probe, sustained vowel) | `step2b_duration_probe.py` | `duration_probe_<model>.csv` (median and range of R² over the probed layers) |
| Appendix Table A3 (layer-selection rules, incl. inner-fold CoV of the selected layer) | `step3_stats.py`, `figures/tableA3_rule_comparison.py` | `summary_<task>.csv`, `tests_<task>.csv` (family `rule cvf1_cov vs cvf1`), `inner_<model>.csv` |
| Appendix Table A4 (mapping comparison) | `step5_shap_mapping.py` | `shap/subsystems_<task>.csv` (mappings `unthresholded` and `controlled`) |

## Notes on the acoustic features

- **VOT** (DDK) is a proxy: the mean latency from a detected onset to the next voiced segment. Stop bursts are not segmented, so it is not a segmental voice onset time.
- **GNE** is a simplified in-house version of the original measure. Its values are not comparable with those of Praat.

## Reproducibility note

All splits use seed 42. They are generated once per task and shared by every system, which makes paired tests possible. Random forest and SVM refits reproduce the stored predictions to machine precision. XGBoost refits on the sustained vowel (more than 256 training rows) can differ slightly across platforms because of its quantile sketch. In that case `step4_shap_cv.py` reports the discrepancy and explains the refitted model.

## Citation

If you use this code, please cite the article named at the top of this page.

## Licence

MIT, see `LICENSE`.
