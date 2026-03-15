# Missing-Modality Evaluation Report

This report provides (1) worst-case AUC under missing modalities and (2) per-missing-pattern breakdown (full, image-missing, text-missing, structured-missing) for each available dataset-technique evaluation.

## 1) Worst-case AUC table

| Technique | VQA-RAD | PathVQA | MIMIC | ReXGradient |
|---|---:|---:|---:|---:|
| baseline | 0.5766 | 0.5043 | 0.4240 | 0.6115 |
| gating_10ep | 0.9049 | 0.7406 | 0.7670 | 0.8486 |
| gating_proj_10ep | 0.9525 | 0.7378 | 0.5858 | 0.8497 |
| gating_proj_distill_10ep | 0.7968 | 0.4028 | 0.6910 | 0.8527 |
| gating_50ep | 0.9392 | 0.7582 | 0.7405 | 0.8770 |
| phaseA_shaspec_gating_50ep | 0.9553 | 0.8671 | 0.7730 | 0.8999 |
| phaseA_shaspec_gating_150ep | NA | NA | 0.7933 | 0.9208 |

## 2) Per-missing-pattern breakdown

| Technique | Dataset | Full | Missing Image | Missing Text | Missing Structured | Worst-case | Source |
|---|---|---:|---:|---:|---:|---:|---|
| baseline | vqarad | 0.9836 | 0.9768 | 0.5766 | 0.9822 | 0.5766 | `experiments/compiled_eval/baseline_vqarad_summary.csv` |
| baseline | pathvqa | 0.8184 | 0.8242 | 0.5043 | 0.8203 | 0.5043 | `experiments/compiled_eval/baseline_pathvqa_summary.csv` |
| baseline | mimic | 0.7298 | 0.7327 | 0.4240 | 0.7294 | 0.4240 | `experiments/compiled_eval/baseline_mimic_summary.csv` |
| baseline | rexgradient | 0.8849 | 0.8839 | 0.6115 | 0.8707 | 0.6115 | `experiments/compiled_eval/baseline_rexgradient_summary.csv` |
| gating_10ep | vqarad | 0.9196 | 0.9335 | 0.9440 | 0.9049 | 0.9049 | `experiments/compiled_eval/gating10_vqarad_summary.csv` |
| gating_10ep | pathvqa | 0.7425 | 0.7406 | 0.7465 | 0.7407 | 0.7406 | `experiments/compiled_eval/gating10_pathvqa_summary.csv` |
| gating_10ep | mimic | 0.7754 | 0.7670 | 0.7719 | 0.7682 | 0.7670 | `experiments/compiled_eval/gating10_mimic_summary.csv` |
| gating_10ep | rexgradient | 0.8490 | 0.8486 | 0.8524 | 0.8523 | 0.8486 | `experiments/compiled_eval/gating10_rexgradient_summary.csv` |
| gating_proj_10ep | vqarad | 0.9525 | 0.9587 | 0.9616 | 0.9641 | 0.9525 | `experiments/compiled_eval/gatingproj10_vqarad_summary.csv` |
| gating_proj_10ep | pathvqa | 0.7411 | 0.7378 | 0.7400 | 0.7414 | 0.7378 | `experiments/compiled_eval/gatingproj10_pathvqa_summary.csv` |
| gating_proj_10ep | mimic | 0.5858 | 0.5868 | 0.5908 | 0.5877 | 0.5858 | `experiments/compiled_eval/gatingproj10_mimic_summary.csv` |
| gating_proj_10ep | rexgradient | 0.8497 | 0.8501 | 0.8541 | 0.8513 | 0.8497 | `experiments/compiled_eval/gatingproj10_rexgradient_summary.csv` |
| gating_proj_distill_10ep | vqarad | 0.7979 | 0.7968 | 0.7985 | 0.7968 | 0.7968 | `experiments/plan4/eval_gating_proj_distill_vqarad.csv` |
| gating_proj_distill_10ep | pathvqa | 0.4046 | 0.4282 | 0.4037 | 0.4028 | 0.4028 | `experiments/plan4/eval_gating_proj_distill_pathvqa.csv` |
| gating_proj_distill_10ep | mimic | 0.7235 | 0.7175 | 0.7252 | 0.6910 | 0.6910 | `experiments/plan4/eval_gating_proj_distill_mimic.csv` |
| gating_proj_distill_10ep | rexgradient | 0.8527 | 0.8566 | 0.8542 | 0.8572 | 0.8527 | `experiments/plan4/eval_gating_proj_distill_rexgradient.csv` |
| gating_50ep | vqarad | 0.9454 | 0.9474 | 0.9448 | 0.9392 | 0.9392 | `experiments/compiled_eval/gating50_vqarad_summary.csv` |
| gating_50ep | pathvqa | 0.7955 | 0.7582 | 0.8011 | 0.7942 | 0.7582 | `experiments/compiled_eval/gating50_pathvqa_summary.csv` |
| gating_50ep | mimic | 0.7643 | 0.8139 | 0.7863 | 0.7405 | 0.7405 | `experiments/compiled_eval/gating50_mimic_summary.csv` |
| gating_50ep | rexgradient | 0.8770 | 0.8828 | 0.8840 | 0.8776 | 0.8770 | `experiments/compiled_eval/gating50_rexgradient_summary.csv` |
| phaseA_shaspec_gating_50ep | vqarad | 0.9666 | 0.9802 | 0.9782 | 0.9553 | 0.9553 | `experiments/missingness_eval/shaspec50_vqarad_summary.csv` |
| phaseA_shaspec_gating_50ep | pathvqa | 0.8768 | 0.8864 | 0.8741 | 0.8671 | 0.8671 | `experiments/missingness_eval/shaspec50_pathvqa_summary.csv` |
| phaseA_shaspec_gating_50ep | mimic | 0.8003 | 0.8122 | 0.7986 | 0.7730 | 0.7730 | `experiments/missingness_eval/shaspec50_mimic_summary.csv` |
| phaseA_shaspec_gating_50ep | rexgradient | 0.9025 | 0.8999 | 0.9087 | 0.9029 | 0.8999 | `experiments/missingness_eval/shaspec50_rexgradient_summary.csv` |
| phaseA_shaspec_gating_150ep | mimic | 0.8039 | 0.7933 | 0.8134 | 0.7950 | 0.7933 | `experiments/missingness_eval/shaspec150_mimic_summary.csv` |
| phaseA_shaspec_gating_150ep | rexgradient | 0.9209 | 0.9208 | 0.9224 | 0.9269 | 0.9208 | `experiments/missingness_eval/shaspec150_rexgradient_summary.csv` |

## Notes

- `phaseA_shaspec_gating_150ep` is currently available for MIMIC and ReXGradient only (as requested long-run scope).
- These results use the same evaluator scenarios: `full`, `miss_img`, `miss_txt`, `miss_struct`, and `worst_case` as minimum scenario AUC.