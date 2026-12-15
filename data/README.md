# Data

| Path | What | Used by |
| :- | :- | :- |
| `model/ngram5.lm.xz` | The trained language model: vocabulary (73,818 predicted types; words seen once map to `<unk>`) and all 5.17 M 5-gram counts, LZMA-compressed (20 MB). Lower orders are derived on load | every script |
| `model/weights.json` | Interpolation weights tuned by EM on the dev split (`bucketed` = context-dependent, used; `global` = one vector) | every script |
| `corpus/facts.tsv` | Every fact sentence with its split, source page and field, e.g. `train  Canada  capital  the capital of canada is ottawa .` | gold set, evaluations, tests |
| `corpus/{train,dev,test}.facts.txt` | The same fact sentences, one per line, per split | reference |
| `corpus/train.all.txt` | The training split (prose + facts, 34 MB): checks whether a prefix occurs in training (error analysis) | `eval_qa.py report` |
| `corpus/dev.all.txt` | The dev split: perplexity of interpolation-weight settings | `eval_generation.py --part weights` |
| `gold/gold.csv` | The evaluation gold set: 202 questions (168 answerable, 34 that should be declined); see [How the gold set was made](#how-the-gold-set-was-made) | `eval_qa.py` |
| `gold/tune.csv` | A separate 50-question set used only to choose the confidence threshold | `eval_qa.py` |

## Where the corpus comes from

- **Source.** 1,014 English Wikipedia articles about countries and cities, downloaded through the MediaWiki API (https://en.wikipedia.org/w/api.php) in an earlier stage of the project. That collection code is not included here.
- **Processing.** The articles were cleaned, lower-cased and tokenised (punctuation split off), then split 90/5/5 **by page**, so held-out entities never appear in training. Infobox fields were turned into one templated fact sentence each (`the capital of canada is ottawa .`).
- **Model.** The model was trained on the training split only: 914 of the 1,014 articles. The other 100 (50 dev, 50 test) are held out.

## How the gold set was made

The gold set was **generated semi-automatically** by `code/make_gold.py`, not written question by question.
- **Answerable questions (168)** are generated from the corpus's templated fact sentences (`corpus/facts.tsv`): the script picks fact sentences and turns each into a question using several hand-written phrasings per fact type. The gold answer is the value stated in the fact sentence.
- **Unanswerable questions (34)** were hand-written: fictional places, real places the corpus doesn't cover, inapplicable questions and off-topic questions.
- The script was run once, and its output was frozen before any chatbot run on it. The tuning set was built the same way, from different pages.
- "Hand-written" means written individually rather than generated from fact sentences. Like the rest of the project, they were written with Claude Code's assistance.

## Gold set columns

`id`, `question`, `gold_answer` (as the corpus states it), `question_type` (one of 14 fact fields, or `none`), `answer_in_corpus` (`yes` / `no`), `entity`, `entity_split` (`train` / `heldout` / `none`), `unanswerable_kind` (`fictional`, `not_in_corpus`, `not_applicable`, `off_topic`), `phrasing`, `source_fact`.

**Checksum.** The gold set was frozen before any evaluation run. The evaluation prints its SHA-256. The value recorded in `runs/eval2_report.txt` (`b4097b…`) is from the original file with Windows (CRLF) line endings; a Git checkout normalises line endings to LF, so a fresh clone prints a different hash (`de9e07…`) for identical content.

## Licence and attribution

The licence notice is in [`LICENSE`](LICENSE) in this folder. The text in `corpus/`, and the gold questions and answers derived from it, are adapted from **Wikipedia** articles by Wikipedia contributors (https://en.wikipedia.org); the 1,014 source articles are listed, with links, in [`SOURCES.md`](SOURCES.md). They are licensed under the **Creative Commons Attribution-ShareAlike 4.0 International licence** (CC BY-SA 4.0, https://creativecommons.org/licenses/by-sa/4.0/). Changes made: text extraction, cleaning, lower-casing, tokenisation, splitting, and conversion of infobox fields into templated sentences. Under the ShareAlike terms, these files may be redistributed only under CC BY-SA 4.0 (or a compatible licence).

The language model in `model/` consists of n-gram counts computed from that text. It is distributed under the same CC BY-SA 4.0 terms as a precaution. The evaluation traces in `runs/` contain gold questions, answers and model continuations derived from the same text, and are also CC BY-SA 4.0. The source code in `code/` and `tests/` is licensed separately (MIT, see `../LICENSE`). The MIT licence does not apply to anything in `data/` or `runs/`.
