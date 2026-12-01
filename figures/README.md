# Figures and tables

Every plot and LaTeX table of the paper is drawn from `../results/` by the scripts here; no number is typed by hand. The regenerated outputs are identical to the paper's.

```bash
pip install -r requirements.txt     # plus a LaTeX installation (text.usetex, Computer Modern)
cd scripts
for f in fig*.py; do python "$f"; done
python make_tables.py
```

| Script | Output (`out/`) | Content |
|---|---|---|
| `fig01_teaser_2x2.py` | `F01_teaser_2x2` | A0 vs F0 per model and dataset (teaser) |
| `fig03_2x2_cells.py` | `F03_2x2_cells` | The four cells of the 2x2 control |
| `fig04_reasoning_forest.py` | `F04_reasoning_forest` | B2 - B1 and B3s - B1, all tiers, with the re-parse |
| `fig05_paraphrase.py` | `F05_paraphrase` | Accuracy range over 10 paraphrases, B1 vs chain-of-thought |
| `fig06_medical_general.py` | `F06_medical_general` | Medical - general under B0, B0n, B1u, B1 |
| `fig08_attention.py` | `F08_attention` | Attention probe: target vs placebo; accuracy by where the model looked |
| `fig10_laterality.py` | `F10_laterality` | Mirror test: answer swap rates, 4B vs 27B |
| `fig11_accuracy_matrix.py` | `F11_accuracy_matrix` | Lenient accuracy matrix |
| `fig12_crop_seed.py` | `F12a_oracle_crop`, `F12b_seed_spread` | Oracle crop vs placebo; seed spread |
| `fig13_abstention.py` | `F13_abstention_decomposition` | B1 - B0 split by whether B0 answered "uncertain" (descriptive) |
| `make_tables.py` | `../tables/*.tex` | Main accuracy, strict accuracy, 2x2 contrasts and cells, A1 (`tab_a1`), medical - general, selective view, no-image refusal, C0n, B5 (`tab_b5`), all 28 pre-registered 27B contrasts (`tab_prereg27`) |

`style.py` holds fonts, widths and the colour scheme (one Okabe-Ito hue per model family; light = general, dark = medical, brown = benchmark-tuned); `common.py` holds loaders. `compute_27b_within.py` and `compute_reparse_contrast.py` wrote `results/derived/` from the run files and are included for completeness (they need the runs, which are not distributed).

The pipeline figure and the attention-map gallery of the paper show dataset images and are therefore not part of this repository.
