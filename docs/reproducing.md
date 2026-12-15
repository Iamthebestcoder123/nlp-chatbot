# Reproducing the results

Run everything from the repository root (`python3` on Linux/macOS, `python` on Windows). Each command that loads the model needs about 2.1 GB of RAM and 20–50 s to load. Random runs are seeded (`--seed`, default 461).

```bash
# Unit tests (no model, ~1 s)
python3 -m unittest discover -s tests -v

# Evaluation 1: generation
python3 code/eval_generation.py --part weights > runs/eval1_weights.txt   # dev perplexity of 5 weight settings (~15 min)
python3 code/eval_generation.py --part k       > runs/eval1_k.txt         # best-of-k / beam sweep, 110 prefixes (~8 min)
python3 code/eval_generation.py --part summary                            # re-print the sweep tables from the saved rows

# Evaluation 2: question answering (threshold-tuning set, then gold set, per decoder)
python3 code/eval_qa.py run --gen sample        --set tune
python3 code/eval_qa.py run --gen sample
python3 code/eval_qa.py run --gen bestofk --k 20 --set tune
python3 code/eval_qa.py run --gen bestofk --k 20
python3 code/eval_qa.py run --gen beam --k 3    --set tune
python3 code/eval_qa.py run --gen beam --k 3
python3 code/eval_qa.py report > runs/eval2_report.txt                    # every QA table (no model, seconds)

# Check that the optimised probability code matches the reference implementation
python3 code/check_fast_sampler.py > runs/check_fast_sampler.txt

# Rebuild the gold set (reproduces data/gold/*.csv; they were frozen before evaluation)
python3 code/make_gold.py

# Threshold tuning on fact-derived questions (earlier project stage)
python3 code/tune_threshold.py
```

The timings above were measured on a Windows 11 laptop with 16 GB of RAM.

**Evaluation settings.**
- k = 20 for best-of-k and width 3 for beam search, chosen in Evaluation 1.
- The chatbot's interactive default is beam width 5 with confidence threshold −1.42.
