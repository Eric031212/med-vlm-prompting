# Results

Aggregate tables behind every number, figure and table in the paper. They were written by the analysis scripts in `medvqa-main/scripts/` from the test runs and the judge outputs. The raw runs are not included (they contain dataset questions and the full generated text). `per_question/` holds the judged answers of every test run.

Conventions:
- Accuracy and differences are in percentage points; `lenient` is the reported metric (judge-unresolved answers count as wrong).
- `lo`, `hi`: 95% bootstrap interval with images as the resampling unit; `p`: image-clustered sign-flip test; `p_holm`: Holm-corrected within the family named below.
- Model keys: `gemma3-4b`, `medgemma4b`, `qwen25vl7b`, `huatuo7b`, `lingshu7b`, `gemma3-27b`, `medgemma27b`. Datasets: `vqarad` (351), `slake` (1,061), `pathvqa` (1,000).
- Strategy keys in files: `S0` = B0, `S1` = B1, `S2` = B2 (chain-of-thought), `B3s` = self-written guide, `C0` = no image; `C0n` = no image and no "uncertain" option; `B0n`, `B1u` = the 2x2 cells.

| File | Content | Produced by |
|---|---|---|
| `main_table_all_tiers.csv` | Strict and lenient accuracy (overall, closed, open) for every model x dataset x strategy | `v3_test_analysis.py`, `prereg_27b.py` |
| `v3_4b7b/primary_comparisons_final.csv` | 4B/7B confirmatory contrasts (within-model and medical - general); Holm family of 68 | `v3_test_analysis.py` (+5 attention contrasts) |
| `v3_4b7b/main_table.csv`, `primary_comparisons.csv`, `meta.json` | 4B/7B outputs as written by the script (63 contrasts) | `v3_test_analysis.py` |
| `v3_4b7b/paraphrase_range.csv`, `paraphrase_dev_selected.csv` | Accuracy range over 10 paraphrases of B1 and B2 | `v3_test_analysis.py` |
| `v3_4b7b/seed_spread.csv` | Spread over three sampled runs | `v3_test_analysis.py`, `vote.py` |
| `v3_4b7b/rerun_2026-11-16/` | Re-run of the 4B/7B analysis on the final judge files (one cell changes; see its README) | `v3_test_analysis.py` |
| `v3_27b/contrasts.csv`, `meta.json` | 27B pre-registered hypotheses H1-H4; Holm family of 28 | `prereg_27b.py` |
| `abstention/prereg_2x2_contrasts.csv` | 2x2 control: F0, F1, A0, A1, I per model x dataset, and medical - general at B0n and B1u; Holm family of 129 | `abstention_2x2.py` |
| `abstention/prereg_2x2_cells.csv` | Accuracy, abstention rate, coverage and accuracy on answered questions per cell | `abstention_2x2.py` |
| `abstention/prereg_2x2_descriptive.csv` | Closed/open accuracy per cell; share of items fixed by B0n/B1u that B0 had abstained on | `abstention_2x2_descriptive.py` |
| `abstention/decomposition_test.csv`, `fixed_items_test.csv`, `abstention_rule.json` | Descriptive split of B1 - B0 by whether B0 abstained (rule frozen on dev) | `abstention_decomposition.py` |
| `abstention/c0_refusal_test.csv` | No-image control C0: lenient accuracy, refusal rate, accuracy on answered questions (descriptive) | `c0_refusal.py` |
| `c0n/c0n_contrasts.csv` | C0n: N = C0n - C0, V = B0n - C0n and medical - general at C0n; Holm family of 54 | `c0n_control.py` |
| `c0n/c0n_cells.csv`, `c0n_baselines.csv`, `c0n_meta.json` | Accuracy of C0, C0n and B0n (overall, closed, open); majority dev answer scored on the test questions | `c0n_control.py` |
| `c0n/c0n_posthoc_checks.csv` | Output checks of the C0n test runs, which have no dev run | `c0n_posthoc_checks.py` |
| `c0n/c0n_refusal_posthoc.csv` | Declining in the model's own words under C0 and C0n (exploratory, defined after seeing the outputs) | `c0n_refusal_compare.py` |
| `attention/test_2x2.csv`, `test_2x2_27b.csv`, `sink_rule.json` | SLAKE attention probe: looked at target vs placebo, accuracy by where the model looked (exploratory) | `attention_analysis.py` |
| `guidance/comparisons.csv`, `by_looked.csv` | Oracle crop vs placebo crop (exploratory, own Holm family of 10) | `guidance_analysis.py` |
| `seed_vote/*.json` | Three-seed majority vote, lenient | `vote.py` |
| `p2_4b/*.csv` | Second paraphrase set for the 4B tier | `p2_4b_analysis.py` |
| `reparse/*.json` | Pre-registered re-parse of chain-of-thought outputs (MedGemma) | `reparse_thoughts.py`, `judge.py` |
| `derived/within_27b.csv`, `reparse_contrast.csv` | 27B within-model contrasts and the re-parse contrast used in the figures (exploratory, outside Holm families) | `figures/scripts/compute_*.py` |

## Per-question scores (`per_question/`)

One gzip file per test run, `<model>-<dataset>-test-<tag>.scored.jsonl.gz`, 143 runs and 618,742 rows. Each row is one question under one strategy:
`sample_id`, `strategy`, `image_id` (the dataset's image name or a hash of the image), `answer_type`, `answer` (the parsed model answer),
`route` (how the answer was scored: by a rule or by the judge), `judge_label`, `strict`, `lenient`. The files are the judge's `scored.jsonl` with the `reference` field removed, so that no dataset answers are redistributed.
`medvqa-main/scripts/unpack_scored.py` puts them where the analysis scripts read them.

Tags: `v3c` main strategies at 4B/7B (`-s1` to `-s3`: sampled runs; `v3cp*`: paraphrases; `v3g`: crops); `v3h`, `v3hpos` 27B; `v3u` the 2x2 cells B0n and B1u;
`v3n` C0n. Not included: development runs, the full generated text
(needed only to re-parse chain-of-thought outputs), and the attention maps.
