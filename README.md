# NLP Chatbot: Question Answering with an Interpolated 5-gram Language Model

A command-line chatbot that answers factual questions about countries and cities, built from scratch in pure Python with no machine-learning libraries:

- **an ELIZA-style rule layer** turns a question into a declarative sentence prefix (*"What is the capital of Switzerland?"* → `the capital of switzerland is`);
- **a statistical 5-gram language model**, trained on the 914-article training split of a corpus of 1,014 Wikipedia articles, continues the prefix;
- **the answer is extracted, type-checked and scored**, and the bot abstains ("I'm not sure") when its confidence is too low.

The project also includes a full **evaluation framework**:
- perplexity-based tuning of the decoding parameters;
- a 202-question gold set, generated semi-automatically from the corpus's fact sentences (`code/make_gold.py`), with hand-written unanswerable questions;
- precision / recall / accuracy against a baseline;
- a per-rule usefulness analysis;
- a categorised error analysis.

> Individual course project for **CMPUT 461 (Natural Language Processing), University of Alberta, Fall 2026**, built over four milestones (data collection → language model → chatbot → evaluation). It was developed with substantial assistance from **Claude Code** (Anthropic): most of the implementation and the first drafts of the documentation were AI-assisted, under my direction and review. See [Acknowledgements](#acknowledgements-and-ai-assistance).

---

## Key features

- **Interpolated 5-gram language model from scratch**: n-gram counting, maximum-likelihood estimates and linear interpolation, with no NLP or ML libraries.
  - Interpolation weights are **context-dependent** and tuned with **EM (deleted interpolation)** on a held-out split.
  - The model is stored compactly: 5.17 M 5-gram counts, 20 MB, LZMA-compressed.
- **Three decoding strategies:**
  - sampling by binning;
  - best-of-k sampling (lowest perplexity);
  - beam search.
- **Rule-based question understanding:** 52 ordered regular-expression rules covering 14 fact types (capital, population, area, currency, leader, …), plus greetings and conversational follow-ups (*"and its population?"*, *"what about France?"*).
- **Answer extraction with type checks** (a population must be a number, an area must be *N square kilometres*), and a **confidence threshold** that makes the bot abstain instead of guessing.
- **Instrumented pipeline:** every answer records which rule fired, every prefix tried, each continuation and its confidence.
- **Reproducible evaluation:** every number below is recomputed from saved traces by a script, with no hand-entered results.

## Architecture

```
question ──► text.clean_question ──► rules.match ──────────► prefix templates
                                     (52 ordered regexes)     "the capital of {e} is"
                                              │
                                   text.entity_variants      (corpus tokenisation,
                                              │               "the" / ", State" variants)
                                              ▼
              generators.generate ◄── model.InterpolatedLM (5-gram, EM-tuned weights)
              (beam / best-of-k / sampling)
                                              │
                                   text.extract + type_ok    (answer span, type check)
                                              │
                  confidence = mean ln P(answer span) ≥ threshold ?  ──► answer
                                                                └────► "I'm not sure …"
```

| Module | Responsibility |
| :- | :- |
| `code/ngram_lm.py` | n-gram counts (orders 1–5) packed into integers; MLE; compact LZMA save/load |
| `code/interpolation.py` | interpolation weight schemes; EM tuning (deleted interpolation) |
| `code/model.py` | `InterpolatedLM`: probabilities, full distributions, exact top-k |
| `code/generators.py` | the three decoders and a single `generate()` entry point |
| `code/rules.py` | the rule file: 52 regex rules → prefix templates, one comment per rule |
| `code/text.py` | normalisation matching the corpus tokenizer, answer extraction, type checks |
| `code/chatbot.py` | the chatbot: rules → prefixes → generation → extraction → confidence → reply |
| `code/eval_generation.py` | Evaluation 1: perplexity of weight settings and decoder parameters |
| `code/eval_qa.py` | Evaluation 2: precision / recall / accuracy, threshold sweep, rule table, error analysis |
| `code/make_gold.py` | builds the gold question set from the corpus's fact sentences |

## NLP and statistical techniques

- **N-gram language modelling** with `<s>` padding and `</s>`. Words seen once become `<unk>` (vocabulary: 73,818 predicted types).
- **Linear interpolation** of orders 1–5. The weights are **bucketed by context**: by the highest order whose context was seen in training and a log₂ bin of that context's count. They are fitted with **expectation–maximisation** on a held-out split, and every distribution sums to one.
- **Perplexity** as the intrinsic evaluation metric.
- **Decoding:**
  - inverse-CDF sampling ("binning") over the vocabulary;
  - best-of-k selection by perplexity;
  - beam search ranked by total log-probability.
- **Pattern-based question understanding** (ELIZA-style) and **template-based answer generation**.
- **Calibrated abstention:** an answer-confidence score (mean log-probability of the answer span), with the threshold tuned on a separate question set.
- **Extrinsic QA evaluation:** a gold set with ~17% unanswerable questions, strict answer normalisation, precision / recall / accuracy, and a most-common-answer baseline.

## Technologies

- **Python 3.9+, standard library only.** No `pip install` is needed; `requirements.txt` is intentionally empty.
- `unittest` for the tests (32 tests). The tests use small hand-made corpora and don't need the model.
- Data: English Wikipedia articles (via the MediaWiki API), cleaned and tokenised in an earlier stage of the project.

## Installation and usage

```bash
git clone https://github.com/Iamthebestcoder123/nlp-chatbot.git
cd nlp-chatbot
python3 -m unittest discover -s tests -v     # 32 tests, ~1 s, no model needed
python3 code/chatbot.py                      # talk to the chatbot; type "bye" to quit
```

Requirements: about **2.1 GB of RAM** to load the model, which takes about 20–50 s. Answers then take about 1–5 s.

```bash
python3 code/chatbot.py --gen 2 --k 10        # answer with best-of-10 sampling (--gen 1|2|3)
python3 code/chatbot.py --debug               # show prefixes, continuations and confidences
python3 code/chatbot.py --script questions.txt  # read questions from a file
python3 code/generate.py --gen 3 --k 5 the capital of canada is   # the decoders on their own
python3 code/eval_qa.py report                # recompute every QA table from the saved traces (seconds)
```

The full list of experiment commands is in [`docs/reproducing.md`](docs/reproducing.md).

## Example interaction

This transcript is unedited output of `python code/chatbot.py --script …` with the default settings (beam search, width 5, threshold −1.42):

```
You: What is the capital of Switzerland?
Bot: The capital of Switzerland is Bern.

You: What continent is Warsaw in?
Bot: The continent of Warsaw is Europe.

You: What province is Jiaxing in?
Bot: The province of Jiaxing is Zhejiang.

You: Which country is Dunedin located in?
Bot: The country of Dunedin is New Zealand.

You: And its population?
Bot: I'm not sure what the population of Dunedin is.

You: How many people live in Calgary?
Bot: The population of Calgary is 1,306,784.

You: What is the capital of Canada?
Bot: I'm not sure what the capital of Canada is.

You: What is the capital of Qwertyland?
Bot: I'm not sure. I don't think I have ever read about Qwertyland, so I can't tell you its capital.

You: Who wrote Hamlet?
Bot: I can only talk about countries and cities: capitals, populations, areas, currencies, languages, leaders and more. Try asking "What is the capital of Kenya?"
```

The abstentions are real behaviour, not cherry-picked away.
- *"And its population?"* resolves the pronoun to Dunedin, but the model is not confident about the number, so it declines.
- For Canada, the model does generate *ottawa*, but with a confidence of −1.49, just below the −1.42 threshold.

## Evaluation and verified results

All figures come from files in `runs/` and are recomputed by the scripts.
- `python code/eval_qa.py report` reproduces every metric in `runs/eval2_report.txt`. Only the printed gold-set SHA-256 checksum differs on a fresh clone. The recorded value was computed on the original file with Windows (CRLF) line endings, and Git normalises line endings to LF, so the same content hashes differently (see [`data/README.md`](data/README.md)).
- `python code/eval_generation.py --part summary` reproduces the tables in `runs/eval1_k.txt`.

The full write-up is [`docs/evaluation-report.md`](docs/evaluation-report.md).

**Evaluation 1: generation (perplexity).**

*Interpolation weights* (dev split: 15,034 sentences, 358,135 tokens):

| Weights | Dev perplexity | Training-fact prefixes answered correctly (beam 5) |
| :- | -: | -: |
| Context-dependent, EM-tuned (used) | **145.33** | 37 / 60 |
| One global EM vector | 157.56 | 13 / 60 |
| Uniform | 153.72 | 42 / 60 |
| High orders first (.05 .10 .15 .30 .40) | 168.87 | **44 / 60** |

The best weights for perplexity are *not* the best for question answering. Prose perplexity rewards trusting short contexts, while recalling a fact rewards trusting the 5-gram.

*Decoder parameters* (110 fact prefixes, 100 of them held out): mean perplexity of continuations.

| k | 1 | 5 | 10 | **20** | 50 |
| :- | -: | -: | -: | -: | -: |
| Best-of-k | 256.4 | 38.0 | 22.8 | **15.4** | 9.9 |

| Beam width | 1 | **3** | 5 | 10 |
| :- | -: | -: | -: | -: |
| Beam search | 4.79 | **3.77** | 3.90 | 9.85 |

- Beam search is U-shaped: wide beams collapse to the empty sentence `. </s>`, because ranking by total log-probability favours short outputs.
- Low perplexity also turned out to reward generic continuations (*"a city in the united states ."*) that answer nothing.

**Evaluation 2: question answering** (202-question gold set: 168 answerable, 34 that should be declined; thresholds chosen on a separate 50-question tuning set):

| System | Precision | Recall | Accuracy |
| :- | -: | -: | -: |
| Baseline: most common answer per question type | 0.092 | 1.000 | 0.119 |
| Sampling (gen1) | 0.250 | 0.006 | 0.173 |
| Best-of-20 (gen2) | 0.644 | 0.255 | 0.347 |
| **Beam search, width 3 (gen3)** | 0.598 | 0.462 | **0.446** |

- **On entities from the training split, beam search reaches precision 0.69 and recall 0.68.** At the stricter threshold −1.42, its precision is 0.87 overall and 0.93 on training entities.
- **On held-out entities it answers nothing correctly** at any thresholded setting. An n-gram model retrieves facts it has seen; it does not generalise to unseen ones.
- **All 28 questions about entities absent from the corpus were correctly declined:** fictional places, real places the corpus doesn't cover, and off-topic questions. Of the 6 inapplicable questions about entities that *are* in the corpus (*"What state is Canada in?"*), some were answered wrongly; those count as false positives.
- **Error analysis (112 errors):**
  - 58% come from prefixes that never occur in training;
  - 22% are generic drift (the decoder producing a generic phrase such as *"a city in the united states ."* instead of an answer);
  - 9% are cases where the right answer appeared in a candidate but wasn't selected.

## Known limitations

- **No generalisation:** the model answers only facts whose exact sentence occurs in training. Held-out entities get 0 correct answers.
- **Rare words are unreachable:** words seen once in training become `<unk>`. 48% of population figures and many leader names are therefore impossible to generate.
- **Rule coverage:** some natural phrasings match no rule (*"In which country is X?"*, *"Which city in X has the most people?"*), and one catch-all rule can capture the wrong span as the entity.
- **The confidence score measures fluency, not truth.** Fluent wrong answers can pass the threshold, and correct ones can fall just below it (the Canada example above).
- **Memory and speed:** the pure-Python model needs about 2.1 GB of RAM.
- **Not included:** the data-collection pipeline and the training script from earlier milestones, so the saved model can't be retrained from this repository alone.

## Future improvements

- Keep every token that appears in a fact sentence in the vocabulary, so rare answers become reachable.
- Validate the generated fact sentences against their source pages, and add paraphrased fact templates.
- Tune the interpolation weights for answer accuracy rather than prose perplexity.
- Write rules from collected user phrasings, and add per-field answer type checks.
- Replace the n-gram model with a neural or retrieval-based component, then compare against this baseline.
- Package the training pipeline so the model can be rebuilt end to end.

## Repository layout

```
code/      chatbot, language model, decoders, rules, evaluation scripts
tests/     unit tests (no model needed)
data/      corpus (Wikipedia-derived), gold question sets, saved model; see data/README.md
runs/      saved evaluation outputs (traces and tables) behind every reported number
docs/      evaluation report and reproduction commands
```

## Acknowledgements and AI assistance

- **Course and authorship.** This was an individual project for CMPUT 461 at the University of Alberta, Fall 2026, and is published here with the course instructor's permission.
- **AI assistance.** The project was developed with **Claude Code** (Anthropic). I used it to plan the work, write and debug most of the code and tests, run the experiments, and draft the documentation. I directed the work, reviewed the results, and wrote parts of the analysis (the rule-usefulness reflection and the conclusions in the evaluation report) myself.
- **Data.** The corpus is derived from English Wikipedia articles, used under the Creative Commons Attribution-ShareAlike 4.0 licence; see [`data/README.md`](data/README.md).

## Licence

| What | Licence |
| :- | :- |
| Source code (`code/`, `tests/`) | **MIT**, see [`LICENSE`](LICENSE). The MIT licence covers only these two folders |
| Corpus, gold sets and model (`data/`), and evaluation traces (`runs/`) | **CC BY-SA 4.0**, see [`data/LICENSE`](data/LICENSE): adapted from Wikipedia; attribution in [`data/README.md`](data/README.md) and the article list in [`data/SOURCES.md`](data/SOURCES.md) |
| Documentation (`README.md`, `docs/`) | Not licensed for reuse (all rights reserved); it quotes short corpus excerpts, which remain CC BY-SA 4.0 |

GitHub labels the whole repository "MIT" because it reads only the root `LICENSE` file. The data, the model and the evaluation traces are **not** MIT-licensed; they remain under CC BY-SA 4.0.
