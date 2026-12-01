# Pre-registration: abstention × format control (2×2)

Written 2026-11-16, before any B0n/B1u output exists (dev or test). Plan: `../notes/2026-11-16_prompt_abstention_control.md`. Motivation and the descriptive decomposition: `ABSTENTION_DECOMPOSITION_2026-11-16.md`.

This file may be amended only before the first test job is submitted. Any amendment is listed in the Amendments section with its date and reason.

## Design

The two new cells change one sentence each: `If the evidence is insufficient, answer "uncertain".`

| | abstention sentence present | abstention sentence absent |
|---|---|---|
| no format rule | B0 = `S0` (existing runs) | **B0n** = `S0` without the sentence (`prompts/B0n.txt`) |
| format rule | **B1u** = `S1_closed`/`S1_open` + the sentence, placed before the last sentence as in `S0` (`prompts/B1u_*.txt`) | B1 = `S1` (existing runs) |

Everything else is the frozen V3 protocol:
- native harness, greedy decoding;
- B0n uses the cap, parser and no-stop rule of S0;
- B1u uses the cap and first-line stop of S1.

B1u's only parser difference is that a bare first line "uncertain" is kept as "uncertain" (scored wrong) instead of becoming a parse failure (also scored wrong). Accuracy is unaffected; abstentions become countable. `tests/test_v3.py::AbstentionControlTest` checks that each new prompt differs from its parent by exactly that sentence.

## Runs

- **Run IDs:** `<model>-<ds>-{dev,test}-v3u`, strategies `B0n,B1u`. Test manifests are the V3 primary ones: VQA-RAD `test_untouched` (351), SLAKE test (1,061), PathVQA `test_sample` (1,000).
- **Existing S0/S1 cells:**
  - 4B and 7B: `<model>-<ds>-test-v3c`.
  - 27B: `<model>-<ds>-test-v3h`.
  - The weights revisions are the same as in those runs (`HANDOFF.md` §4). If a revision differs, all four cells are re-run for that model and this is reported.
- **Order:**
  1. Gemma 3 4B and MedGemma 1.5 4B;
  2. Qwen2.5-VL-7B and HuatuoGPT-Vision-7B;
  3. Gemma 3 27B and MedGemma 27B;
  4. Lingshu-7B.

  Tiers 1–2 are reported first if time runs short. Tiers that are not run are reported as not run, and the Holm family shrinks to the contrasts that were run (stated in the report).
- **Gate:** each test run needs a signed-off dev run with an identical protocol (`scripts/signoff_dev.py`). Dev checks are parse failures, cap hits, loops and the B1u abstention rate.
- **Changes after dev:** if dev shows a defect, one revision is allowed before test, and it is recorded here.

## Scoring

- **Lenient accuracy:** strict match OR equivalent according to the frozen judge (`configs/judge.yaml`, `gemini-3.5-flash-lite`). "Uncertain", empty and failed answers are wrong and never judged. Unresolved judge items count as wrong.
- **Abstention:** the frozen rule in `analysis/abstention/abstention_rule.json`, defined on dev before this file was written.

## Primary contrasts (one Holm family)

Per model × dataset, in lenient points, on the same questions:

| ID | Contrast | Meaning |
|---|---|---|
| F0 | B1 − B0n | format effect without an abstention option |
| F1 | B1u − B0 | format effect with an abstention option |
| A0 | B0n − B0 | effect of removing the abstention option, no format rule |
| A1 | B1 − B1u | effect of removing the abstention option, with format rule |
| I | (B1 − B0n) − (B1u − B0) | interaction |

Note that I = F0 − F1 = A1 − A0.

Medical − general, per pair and dataset, at B0n and at B1u:
- MedGemma 1.5 4B − Gemma 3 4B;
- MedGemma 27B − Gemma 3 27B;
- Huatuo − Qwen;
- Lingshu − Qwen.

**Family size, full set:** 7 models × 3 datasets × 5 within-model contrasts (105), plus 4 pairs × 3 datasets × 2 cells (24), for 129 contrasts in total.

**Statistics:**
- **Within-model contrasts:** paired difference with an image-clustered bootstrap 95% CI (5,000 resamples) and a sign-flip test (20,000 flips, seed 42), as in `scripts/v3_test_analysis.py::paired`. The interaction is the per-question value (B1 − B0n − B1u + B0), tested with the same cluster bootstrap and sign flip.
- **Medical − general:** the two models answer the same questions, so this uses the same paired test, as in the V3 `ACROSS` contrasts of `v3_test_analysis.py`.
- **Correction:** Holm over the whole family. Results are significant at Holm p < .05.

## Predictions (stated before seeing data)

- **P1. General models (Gemma 4B/27B, Qwen, Huatuo):**
  - A0 > 0: removing the sentence alone raises B0.
  - F0 is much smaller than the reported B1 − B0.
  - F1 > 0, because B1u still forbids long answers, but most of the original gain is attributed to A.
- **P2. MedGemma 1.5 4B:** A0 ≈ 0 and A1 ≈ 0 (it rarely abstains), and F0 ≈ F1 ≈ B1 − B0.
- **P3. Lingshu and MedGemma 27B:** all contrasts ≈ 0.
- **P4. Medical − general:** the gaps at B0n are smaller than at B0 for pairs whose general model abstains.

If B1u abstains much less than B0, the format rule itself suppresses abstention. This will be reported as a descriptive result, not as a test.

## Descriptive results (all four cells)

For each cell, the report will give abstention rate, coverage, accuracy on answered questions, closed/open accuracy and the share of B0n/B1u "fixed" items that were B0 abstentions.

## Amendments

None yet.
