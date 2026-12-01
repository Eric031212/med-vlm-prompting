# What Do Medical VQA Comparisons Measure?

**Prompt, Abstention Policy, Parser and Benchmark Exposure in a Size-Matched Evaluation**

Hongtao Xie (Brown University) and Jiaxi Yang (Zhejiang Lab). Submitted to MIDL 2027 (under review).

> Code, prompts, configs, per-question scores and result tables for the paper.

**Three ways to reproduce the paper, from cheapest to most complete**

| Goal | What you need | Where |
|---|---|---|
| Redraw every figure and table | Python, LaTeX; a few minutes | [Reproducing the paper's figures and tables](#reproducing-the-papers-figures-and-tables) |
| Recompute every statistic from the per-question scores | the three public datasets; no GPU | [Data](#data), then [Scoring and analysis](#scoring-and-analysis) |
| Re-run the models and the judge | GPUs, a Gemini API key | [Setup](#setup), [Data](#data), [Running the models](#running-the-models) |

<p align="center"><img src="figures/out/F01_teaser_2x2.png" width="100%" alt="A0 vs F0 per model and dataset"></p>

*What the short-answer prompt buys. The gain B1 − B0 (grey tick) is the sum of two pre-registered contrasts: A0, the effect of deleting the sentence that allows the answer "uncertain" (diamonds), and F0, the effect of the short-answer rule when neither prompt has that sentence (circles). Bars: 95% image-cluster bootstrap intervals. Filled: significant after Holm correction over 129 contrasts. Right of each panel: share of questions answered "uncertain" under B0. † benchmark-tuned reference.*

## Summary

Medical visual question answering (VQA) scores are used to rank vision-language models and to claim that medical training helps, but each score also depends on factors that are rarely examined: the prompt, whether the prompt lets the model decline, the answer parser, and whether the model was trained on the benchmark. We examine them for **seven open-weight models in three size tiers (4B, 7B, 27B)**, each tier pairing a general model with a medical model of the same architecture, on **VQA-RAD, SLAKE and PathVQA**. Prompts, parsers and decoding are frozen on development data (one follow-up control, C0n, has no development run), and all confirmatory contrasts are paired and corrected for multiplicity. The test questions were not unseen for every condition: see "Earlier rounds" below.

Main findings:

- A short-answer prompt (B1) raises the accuracy of the three general models (Gemma 3 4B, Gemma 3 27B, Qwen2.5-VL) by 6 to 25 points over a direct prompt (B0).
- A **pre-registered 2×2 control** shows that most of this gain is not an effect of the answer format: deleting one sentence, `If the evidence is insufficient, answer "uncertain".`, recovers 5 to 25 points, while the format rule alone adds −1 to +9. The interaction is negative in all 9 cells of the general models and significant in 8: the format rule helps mainly because it also pushes out the answer "uncertain". Only MedGemma 1.5 4B, which almost never declines, gains from the format rule itself.
- The same sentence inflates the apparent benefit of medical training. MedGemma 27B is 16.5 to 30.5 points ahead of Gemma 3 27B under the direct prompt. When neither prompt offers the option, it is significantly ahead after correction only on SLAKE, which is in its training data (VQA-RAD: +6.0, interval [+0.6, +11.4], not significant after Holm correction; PathVQA: +1.5).
- Reasoning text before the answer (chain-of-thought, a self-written guide) is never significantly better than the short-answer prompt in 21 model–dataset cells; one apparent harm of chain-of-thought at 27B disappears under a different parser rule.
- The no-image control C0 mostly measures refusal: five models decline on 60 to 99% of questions, so its low accuracy does not show what can be answered from the question alone. Deleting the same sentence there (**C0n**) raises accuracy in 20 of 21 cells, significantly in 19; the 7B models gain 21 to 40 points and come close to the majority-answer rate on yes/no questions. With neither prompt offering the option, the image helps in all 21 cells, significantly in 19. Without the image MedGemma 27B is still ahead of Gemma 3 27B (+12.3 / +13.8 / +17.6), more than with it, while Gemma 3 27B declines in its own words far more often; deleting the sentence therefore does not make the two models equally willing to answer, and the 27B gap that remains with the image cannot be attributed to exposure alone.
- Probes of image use (attention on the annotated region, an oracle crop, a mirror test) gave no positive result.

## Study design

| Tier | General model | Medical model(s) |
|---|---|---|
| 4B | Gemma 3 4B (`google/gemma-3-4b-it`) | MedGemma 1.5 4B (`google/medgemma-1.5-4b-it`) |
| 7B | Qwen2.5-VL 7B (`Qwen/Qwen2.5-VL-7B-Instruct`) | HuatuoGPT-Vision 7B (zero-shot on these benchmarks); Lingshu 7B † (benchmark-tuned reference) |
| 27B | Gemma 3 27B (`google/gemma-3-27b-it`) | MedGemma 27B (`google/medgemma-27b-it`) |

All models run locally with greedy decoding and pinned Hugging Face revisions (`medvqa-main/configs/*.yaml`).

| Benchmark | Test questions used | Dev questions |
|---|---|---|
| VQA-RAD | 351 of 451 (100 inspected in a pilot are excluded) | 200 |
| SLAKE (English) | 1,061 | 200 |
| PathVQA | 1,000 of 6,719 (stratified sample, drawn once) | 200 |

Dev and test share no image. Every prompt, parser rule and token cap was fixed on dev and signed off before the test run; the runner refuses a test run whose protocol hash differs from a signed-off dev run. The exception is C0n, which was run without a dev run (`--waive-dev-gate`, recorded in the run protocol).

**Earlier rounds.** The test questions had been used before this protocol was fixed. An earlier round ran the direct, short-answer, chain-of-thought and no-image prompts on the same test questions for the 4B and 7B models, with strict scoring and under two prompt packagings; the strict accuracies of its native-packaging runs equal those of B0, B1, B2 and C0 here. At 4B and 7B these four strategies are therefore replications, chosen with those results known. The self-written guide, the 27B tier, both controls (2×2 and C0n) and all lenient scores are new on these questions. The paper describes the earlier rounds in an appendix; their runs are not part of this repository.

**Strategies.** "Option" is the sentence `If the evidence is insufficient, answer "uncertain".`

| ID | Name | Option | What the model is asked to do |
|---|---|---|---|
| B0 (`S0`) | Direct | yes | Give a short answer with no explanation |
| B0n | Direct | no | B0 with the option sentence deleted |
| B1u | Short-answer rule | yes | B1 with the option sentence inserted |
| B1 (`S1`) | Short-answer rule | no | Closed: one word, yes or no. Open: the shortest possible answer |
| B2 (`S2`) | Chain-of-thought | no | Reason step by step, then `Answer: ...` under the B1 rule |
| B3s | Self-written guide | no | Call 1: a ≤60-word guide on what is asked and where to look. Call 2: answer under the B1 rule |
| C0 | No image | yes | B0 without the image |
| C0n | No image | no | C0 with the option sentence deleted |

Prompts are in `medvqa-main/prompts/` (`S*.txt`, `B0n.txt`, `B1u_*.txt`, `B3s_*.txt`, `C0.txt`, `C0n.txt`). Diagnostic probes: ten paraphrases of B1 and B2 (`prompts/P/`), a three-seed vote, a left/right mirror test, last-layer attention on SLAKE organ boxes, and an oracle crop vs a placebo crop.

**Scoring.** *Strict*: exact match after normalisation. *Lenient* (reported): also correct if a yes/no rule resolves it or a text-only judge (`gemini-3.5-flash-lite`; sees question, reference and answer, but not the image or the condition) labels it equivalent. "uncertain" is scored wrong, as in standard VQA scoring.

**Statistics.** Paired contrasts on the same questions; 95% bootstrap CIs and sign-flip *p* values, both clustered by image; Holm correction within four families (68 contrasts for 4B/7B; 28 pre-registered for 27B; 129 pre-registered for the 2×2 control; 54 for C0n). Everything else is labelled exploratory.

## Results

**Lenient accuracy (%) in the four cells of the 2×2 control**, B0 / B0n / B1u / B1 (from `results/abstention/prereg_2x2_cells.csv`):

| Model | VQA-RAD | SLAKE | PathVQA |
|---|---|---|---|
| Gemma 3 4B | 24.2 / 39.9 / 42.2 / 42.5 | 39.5 / 44.9 / 50.5 / 50.0 | 11.0 / 24.7 / 33.6 / 34.1 |
| MedGemma 1.5 4B | 32.8 / 38.7 / 50.4 / 53.0 | 50.0 / 49.8 / 54.9 / 56.7 | 15.9 / 17.7 / 33.8 / 36.6 |
| Qwen2.5-VL 7B | 50.1 / 57.3 / 52.7 / 56.1 | 46.2 / 56.3 / 54.9 / 59.4 | 10.4 / 31.9 / 19.8 / 34.0 |
| HuatuoGPT-Vision 7B | 53.0 / 58.7 / 57.0 / 57.8 | 48.1 / 57.8 / 57.3 / 60.5 | 22.4 / 32.6 / 25.7 / 35.4 |
| Lingshu 7B † | 63.2 / 62.4 / 63.2 / 62.7 | 75.7 / 76.5 / 74.4 / 74.9 | 53.4 / 54.8 / 50.5 / 50.2 |
| Gemma 3 27B | 29.9 / 54.4 / 51.6 / 55.3 | 46.8 / 56.8 / 57.6 / 58.2 | 14.6 / 33.0 / 32.9 / 36.9 |
| MedGemma 27B | 60.4 / 60.4 / 60.4 / 59.8 | 68.0 / 68.0 / 67.4 / 67.8 | 31.1 / 34.5 / 35.0 / 35.5 |

**Contrasts** (lenient points; **bold** = Holm-significant over 129). A0 = B0n − B0 (remove the option), F0 = B1 − B0n (add the format rule without the option). From `results/abstention/prereg_2x2_contrasts.csv`:

| Model | VQA-RAD A0 | VQA-RAD F0 | SLAKE A0 | SLAKE F0 | PathVQA A0 | PathVQA F0 | B0 abstains (VQA-RAD / SLAKE / PathVQA) |
|---|---|---|---|---|---|---|---|
| Gemma 3 4B | **+15.7** | +2.6 | **+5.4** | **+5.1** | **+13.7** | **+9.4** | 32% / 15% / 34% |
| MedGemma 1.5 4B | **+6.0** | **+14.2** | -0.3 | **+7.0** | +1.8 | **+18.9** | 0% / 0% / 1% |
| Qwen2.5-VL 7B | +7.1 | -1.1 | **+10.1** | **+3.1** | **+21.5** | +2.1 | 26% / 29% / 74% |
| HuatuoGPT-Vision 7B | +5.7 | -0.9 | **+9.7** | +2.7 | **+10.2** | +2.8 | 17% / 21% / 47% |
| Lingshu 7B † | -0.9 | +0.3 | +0.8 | -1.6 | +1.4 | **-4.6** | 0% / 0% / 1% |
| Gemma 3 27B | **+24.5** | +0.9 | **+10.0** | +1.4 | **+18.4** | **+3.9** | 41% / 14% / 36% |
| MedGemma 27B | +0.0 | -0.6 | +0.0 | -0.2 | **+3.4** | +1.0 | 0% / 0% / 4% |

**The no-image control without the option** (lenient accuracy, C0 / C0n; N = C0n − C0, V = B0n − C0n; **bold** = Holm-significant over 54). From `results/c0n/`:

| Model | VQA-RAD C0 / C0n | N | V | SLAKE C0 / C0n | N | V | PathVQA C0 / C0n | N | V |
|---|---|---|---|---|---|---|---|---|---|
| Gemma 3 4B | 5.4 / 16.2 | **+10.8** | **+23.6** | 5.2 / 15.4 | **+10.2** | **+29.5** | 1.3 / 11.5 | **+10.2** | **+13.2** |
| MedGemma 1.5 4B | 6.3 / 9.4 | **+3.1** | **+29.3** | 9.6 / 4.1 | **-5.5** | **+45.6** | 4.0 / 4.6 | +0.6 | **+13.1** |
| Qwen2.5-VL 7B | 2.0 / 36.5 | **+34.5** | **+20.8** | 0.4 / 25.8 | **+25.4** | **+30.4** | 1.0 / 29.1 | **+28.1** | +2.8 |
| HuatuoGPT-Vision 7B | 4.0 / 44.2 | **+40.2** | **+14.5** | 2.5 / 28.3 | **+25.8** | **+29.5** | 0.6 / 31.8 | **+31.2** | +0.8 |
| Lingshu 7B † | 16.8 / 40.2 | **+23.4** | **+22.2** | 8.4 / 29.4 | **+21.0** | **+47.1** | 4.5 / 25.5 | **+21.0** | **+29.3** |
| Gemma 3 27B | 1.1 / 12.5 | **+11.4** | **+41.9** | 0.0 / 5.0 | **+5.0** | **+51.8** | 1.8 / 12.4 | **+10.6** | **+20.6** |
| MedGemma 27B | 6.0 / 24.8 | **+18.8** | **+35.6** | 1.5 / 18.8 | **+17.2** | **+49.2** | 8.1 / 30.0 | **+21.9** | **+4.5** |

C0n was registered after the C0 results were known and before any C0n output existed, and it has **no development run** (the test runs are marked `dev_gate_waived`). It does not measure pure guessing: Gemma 3 and MedGemma still often decline in their own words (exploratory measure, defined after seeing the outputs: `results/c0n/c0n_refusal_posthoc.csv`). HuatuoGPT-Vision − Qwen2.5-VL on PathVQA is borderline (Holm *p* = .048; .055 with another resampling seed). Some B0n cells ran on other GPUs than C0n.

**The four pre-registered 27B hypotheses** (28 contrasts, Holm over 28; all values in `results/v3_27b/contrasts.csv` and `figures/tables/tab_prereg27.tex`):

| | Hypothesis | Outcome |
|---|---|---|
| H1 | The B1 − B0 gain shrinks from 4B to 27B | MedGemma: −20.8 / −6.9 / −16.3, all significant. Gemma 3: +7.1 / +0.9 / −0.8, none significant |
| H2 | The harm of reasoning text weakens or reverses | No contrast above zero. Three significantly negative, all MedGemma 27B: chain-of-thought on SLAKE (a parser artefact) and the self-written guide on SLAKE and PathVQA |
| H3 | Medical training gives a clear gain | Significant on all three datasets under B0, only on SLAKE under B1 |
| H4 | Laterality improves with size | Only the decrease for MedGemma on SLAKE is significant (−50.0 points of swap rate); size and model version change together |

The Gemma 3 27B results were known when the hypotheses were registered.

<p align="center"><img src="figures/out/F06_medical_general.png" width="90%" alt="Medical minus general under the four cells"></p>

*Medical − general accuracy under the four cells. Filled: Holm-significant in its family.*

The full accuracy table for every strategy is `results/main_table_all_tiers.csv`; refusal rates of the no-image control are in `results/abstention/c0_refusal_test.csv`.

## Figures

Every figure is drawn from `results/` by a script in `figures/scripts/` (PDF and PNG in `figures/out/`). "Significant" always means Holm-corrected within the family of the contrast; † marks the benchmark-tuned reference.

**The four cells of the 2×2 control.** Solid: prompts without the "uncertain" option (B0n → B1). Dashed: prompts with it (B0 → B1u). Parallel lines mean no interaction; for Gemma 3 the dashed line is steeper because the format rule also suppresses abstention.

<p align="center"><img src="figures/out/F03_2x2_cells.png" width="92%" alt="Four cells of the 2x2 control per model and dataset"></p>

**Where the B1 − B0 gain comes from (descriptive).** Hatched: questions that B0 answered with "uncertain". Solid: questions B0 answered. This split motivated the control.

<p align="center"><img src="figures/out/F13_abstention_decomposition.png" width="92%" alt="Descriptive decomposition of the B1 - B0 gain"></p>

**Text before the answer.** Chain-of-thought (circles) and the self-written guide (squares) compared with B1. Filled: significant. Grey dashed: MedGemma 27B chain-of-thought after the pre-registered re-parse.

<p align="center"><img src="figures/out/F04_reasoning_forest.png" width="92%" alt="Chain-of-thought and self-written guide compared with B1"></p>

**Sensitivity to wording (exploratory).** Minimum to maximum accuracy over ten paraphrases of the short-answer instruction (dark) and of the chain-of-thought instruction (light). Tick: median. Cross: original prompt.

<p align="center"><img src="figures/out/F05_paraphrase.png" width="92%" alt="Accuracy range over ten paraphrases"></p>

**Seed spread (exploratory).** Range over three sampled runs (temperature 0.7) of B1 and of chain-of-thought, and the greedy result.

<p align="center"><img src="figures/out/F12b_seed_spread.png" width="92%" alt="Accuracy range over three sampled runs"></p>

**Lenient accuracy matrix.** Every model and dataset under B0, B1, B2, B3s and C0.

<p align="center"><img src="figures/out/F11_accuracy_matrix.png" width="92%" alt="Lenient accuracy matrix"></p>

**Attention probe on SLAKE (exploratory at 27B).** (a) Share of questions on which attention is concentrated in the annotated target box and in a placebo box. (b) Accuracy when the model looked at the target and when it looked elsewhere.

<p align="center"><img src="figures/out/F08_attention.png" width="92%" alt="Attention probe"></p>

**Oracle crop (exploratory) and mirror test.** Left: accuracy with the full image only, with an added placebo crop, and with an added crop of the annotated target. Right: share of side-naming answers that change side when the image is mirrored, at 4B and 27B.

<p align="center"><img src="figures/out/F12a_oracle_crop.png" width="54%" alt="Oracle crop vs placebo crop"> <img src="figures/out/F10_laterality.png" width="40%" alt="Mirror test swap rates"></p>

The pipeline figure and the attention-map gallery of the paper show dataset images and are therefore not included here.

## Repository layout

```text
medvqa-main/         All code of the study
  scripts/           data:      vqarad_download.py, vqarad_audit.py, download_datasets.sh, prepare_data.py, make_subsets.py, make_crops.py
                     inference: run_strategies.py (runner), strategies.py (prompts + parsers), signoff_dev.py, vote.py, attention.py
                     scoring:   score.py, judge.py
                     analysis:  v3_test_analysis.py (4B/7B), prereg_27b.py (27B), abstention_2x2.py (2x2 control), c0n_control.py (no image, no option),
                                attention_analysis.py, guidance_analysis.py, laterality.py, calibration.py, ...
  configs/           one YAML per model (pinned revisions); *-27b-1gpu.yaml for a single large GPU; judge.yaml
  prompts/           every prompt, verbatim (prompts/P/: the paraphrases)
  tests/             unit and pipeline tests (fake model, no GPU)
results/             Aggregate result tables behind every number in the paper (see results/README.md)
  per_question/     Per-question answers and scores of every test run (143 runs, gzip; see results/README.md)
preregistration/     Registration files of the 2x2 control and of the no-image control (the names of the institution and of the job scheduler are redacted and marked; nothing else is changed)
figures/             Scripts that draw every plot and LaTeX table of the paper from results/ (see figures/README.md)
```

Data, runs and judge outputs are written inside `medvqa-main/` (`data/`, `runs/`, `judge/`, `analysis/`) and are not tracked.

## Reproducing the paper's figures and tables

No model run is needed: every plot and table is drawn from `results/`.

```bash
pip install -r figures/requirements.txt   # matplotlib, numpy; a LaTeX installation is needed (usetex)
cd figures/scripts
for f in fig*.py; do python "$f"; done     # -> figures/out/*.pdf, *.png
python make_tables.py                      # -> figures/tables/*.tex
```

## Setup

Python 3.11+ (developed with 3.13).

```bash
cd medvqa-main
pip install -r requirements.txt          # local models (GPU): torch, transformers, accelerate
pip install -r requirements-judge.txt    # LLM judge and analysis
```

Some models are gated on Hugging Face (Gemma 3, MedGemma): accept their terms and run `hf auth login`. The judge reads its key from the environment and never writes it to disk:

```bash
read -s GEMINI_API_KEY && export GEMINI_API_KEY
```

## Data

Datasets are not included. All steps run inside `medvqa-main/`; selection rules use fixed seeds, so the dev/test manifests are reproduced exactly.

```bash
cd medvqa-main
# VQA-RAD: official OSF release (CC0), SHA-256 verified; the audit also rebuilds the pilot's 100 inspected
# test questions (seed 42), which are excluded from the primary test set (test_untouched, 351 questions)
python scripts/vqarad_download.py && python scripts/vqarad_audit.py
# SLAKE and PathVQA: pinned Hugging Face dataset revisions
bash scripts/download_datasets.sh
# unified inputs, references and manifests (dev 200 per dataset; PathVQA test_sample 1,000)
for d in vqarad slake pathvqa; do python scripts/prepare_data.py $d; done
python scripts/make_subsets.py           # position-question subsets for the mirror test
python scripts/make_crops.py dev test    # SLAKE target and placebo crops for the oracle-crop probe
```

Gold answers are written to `references.jsonl`, separate from the model inputs; the runner reads only the question and the image.

## Running the models

The runner takes a model config, a dataset, a manifest and a comma-separated list of strategies. Every stage result is cached by content hash, so interrupted runs resume. Run dev first, sign it off, then test: a test run is refused unless a signed-off dev run with the identical protocol hash exists.

```bash
cd medvqa-main
python scripts/run_strategies.py --config configs/gemma3-4b.yaml --dataset slake --manifest dev \
  --strategies S0,S1,S2,B3s,C0 --run-id gemma3-4b-slake-dev-v1 --harness native
python scripts/signoff_dev.py --run-id gemma3-4b-slake-dev-v1 --reviewer "<name>" --notes "checked loops, parse failures, cap hits"
python scripts/run_strategies.py --config configs/gemma3-4b.yaml --dataset slake --manifest test \
  --strategies S0,S1,S2,B3s,C0 --run-id gemma3-4b-slake-test-v1 --dev-run gemma3-4b-slake-dev-v1 --harness native
```

The test manifests used in the paper are `test_untouched` (VQA-RAD), `test` (SLAKE) and `test_sample` (PathVQA). Run IDs follow `<model>-<dataset>-<dev|test>-<tag>`; the analysis scripts expect the tags below.

**The 2×2 abstention × format control** adds two strategies to existing B0/B1 runs: `B0n` (B0 without the "uncertain" sentence) and `B1u` (B1 with it). They use the same parsers and token caps as their parents; `B1u` keeps a bare "uncertain" as an abstention.

```bash
python scripts/run_strategies.py --config configs/gemma3-4b.yaml --dataset slake --manifest dev \
  --strategies B0n,B1u --run-id gemma3-4b-slake-dev-v3u --harness native
python scripts/signoff_dev.py --run-id gemma3-4b-slake-dev-v3u --reviewer "<name>" --notes "<what was checked>"
python scripts/run_strategies.py --config configs/gemma3-4b.yaml --dataset slake --manifest test \
  --strategies B0n,B1u --run-id gemma3-4b-slake-test-v3u --dev-run gemma3-4b-slake-dev-v3u --harness native
```

**The no-image control without the option** (`C0n`) was run on test without a dev run; the flag records this in `freeze.json`:

```bash
python scripts/run_strategies.py --config configs/gemma3-4b.yaml --dataset slake --manifest test \
  --strategies C0n --run-id gemma3-4b-slake-test-v3n --harness native --waive-dev-gate "<reason>"
```

Other probes: `B4` seed vote (`scripts/vote.py`), paraphrases `P1_*`/`P2_*`, oracle crop `G_target`/`G_placebo`, mirror test `S1F`, attention maps (`scripts/attention.py`). Run `python scripts/<name>.py --help` for options.

## Scoring and analysis

To recompute the statistics without running any model, unpack the released per-question scores and run the analysis scripts
(they also read the dataset manifests, so do the steps under "Data" first):

```bash
cd medvqa-main
python scripts/unpack_scored.py            # results/per_question/*.gz -> judge/runs/<run_id>/scored.jsonl
python scripts/c0n_control.py              # for example; writes analysis/c0n/
```

To score new runs from scratch:

```bash
cd medvqa-main
python scripts/judge.py plan      --source . --pattern '*-test-*'                    # dry run and cost estimate
python scripts/judge.py judge     --source . --split test --pattern '*-test-*' --execute
python scripts/judge.py summarize --source . --pattern '*-test-*'
python scripts/v3_test_analysis.py     # 4B/7B: accuracy tables and the 68-contrast Holm family
python scripts/prereg_27b.py           # 27B: pre-registered hypotheses H1-H4 (28 contrasts)
python scripts/abstention_2x2.py       # 2x2 control: F0, F1, A0, A1, I and medical - general (129 contrasts)
python scripts/abstention_2x2_descriptive.py
python scripts/c0_refusal.py           # no-image control: refusal rate and accuracy on answered questions
python scripts/c0n_control.py          # no image, no option: N, V and medical - general (54 contrasts)
python scripts/c0n_posthoc_checks.py   # output checks (caps, loops, abstention)
python scripts/c0n_refusal_compare.py  # exploratory: declining in the model's own words
cd scripts && python c0n_verify.py     # independent re-implementation of the 54 contrasts
```

These scripts write the tables collected in `results/`.

## Tests

```bash
cd medvqa-main && python -m unittest discover -s tests -q
```

The tests use a fake model (`scripts/fake_model.py`) and need no GPU; the pipeline tests read the VQA-RAD manifests, so run the VQA-RAD data steps first.

## Strategy IDs in the code

| Code | Paper | Meaning |
|---|---|---|
| `S0` | B0 | direct prompt with the "uncertain" option |
| `S1` | B1 | short-answer format rule |
| `B0n`, `B1u` | B0n, B1u | 2×2 control cells |
| `S2` | B2 | chain-of-thought |
| `B3s` | B3s | self-written guide (two calls) |
| `C0`, `C0n`, `B5` | C0, C0n, B5 | no image |
| `P1_*`, `P2_*` | P1, P2 | paraphrases of B1 and B2 |
| `G_target`, `G_placebo` | G | full image plus oracle or placebo crop |
| `S1F` | S1F | B1 on the mirrored image |

## License

Code: MIT (see `LICENSE`). The repository contains no dataset files, images or model weights; these keep their own licenses and terms (VQA-RAD: CC0; see the SLAKE and PathVQA dataset cards) and must be downloaded from the official sources.
