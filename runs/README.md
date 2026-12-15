# Saved evaluation outputs

Licence: CC BY-SA 4.0 (see `data/LICENSE`). These files contain gold questions, answers and model output derived from Wikipedia text (see `data/README.md`).

Every number in the README and in `docs/evaluation-report.md` comes from these files (default seed 461). Two commands regenerate the tables from the saved traces in seconds, without loading the model:

```bash
python3 code/eval_qa.py report                      # reproduces eval2_report.txt
python3 code/eval_generation.py --part summary      # reproduces the tables in eval1_k.txt
```

| File | Contents |
| :- | :- |
| `eval1_k.txt` | Decoder sweep: mean / median perplexity, length, running time and answer rate for best-of-k (k = 1, 5, 10, 20, 50) and beam search (width 1, 3, 5, 10) on 110 fact prefixes; the most frequent generic continuations |
| `eval1_k_rows.tsv` | One row per prefix × decoder × parameter: continuation, perplexity, seconds, extracted answer, correct |
| `eval1_weights.txt` | Dev perplexity of five interpolation-weight settings and the continuations each produces |
| `eval1_weights_rows.tsv` | One row per prefix × weight setting |
| `eval2_rows_{sample,bestofk_k20,beam_k3}.tsv` | Question answering on the gold set, one row per question: the rule that fired, the captured field and entity, the outcome, the reply, the time, and every prefix tried with its continuations, answer and confidence (JSON) |
| `eval2_tune_rows_*.tsv` | The same on the threshold-tuning set |
| `eval2_report.txt` | Every QA table: overall and per-type precision / recall / accuracy, threshold sweep, baseline, per-rule table, error analysis with examples |
| `check_fast_sampler.txt` | Checks, on the real model, that the optimised probability code reproduces the original exactly (beam search) or with identical per-word probabilities (sampling), plus the speed-up |

The rows were produced on a Windows 11 laptop with Python 3.11.
- The running times in `eval1_k.txt` are wall-clock times on that machine.
- Line endings in the gold set changed on commit, so the gold-set hash in `eval2_report.txt` differs from a fresh clone's (see `data/README.md`); every metric is identical.
