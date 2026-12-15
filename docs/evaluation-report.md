> **About this document.** This is the evaluation report I submitted for the final milestone of the CMPUT 461 project (University of Alberta, Fall 2026), kept unchanged apart from this note. "Milestone 1–3" refer to the earlier project stages: data collection, the language model, and the chatbot. Paths such as `runs/` refer to this repository. The report was drafted with Claude Code; I rewrote §2.3 ("Reflection") and §3 myself.

# Milestone 4: Evaluating the chatbot

The system under test is the Milestone 3 chatbot. An ordered list of 52 ELIZA-style rules turns a question into a declarative prefix (*What is the capital of Canada?* → `the capital of canada is`). The Milestone 2 interpolated 5-gram model continues the prefix with one of three generators: gen1 samples by binning, gen2 keeps the best of k samples, gen3 runs beam search. An extractor pulls out the answer, and a confidence threshold (the mean ln P per token of the answer span) decides whether to answer or say "I'm not sure". Every number below comes from a file in `runs/`.

**Changes made for this milestone.** `chatbot.py` now records, for every question, the rule that fired and every prefix, continuation and confidence. Two speed-ups were added (`runs/check_fast_sampler.txt`):
- **beam search:** bit-identical output, 5× faster;
- **gen1:** the bins are laid out in two levels; every word's probability is unchanged (to 1e-16), but the same seed gives different draws than in Milestone 3.

## 1. Evaluation 1: generation, measured by perplexity

### 1.1 Interpolation weights

**Settings.**
- **A** is the Milestone 2 choice: one weight vector per (highest seen order, log₂ context-count) bucket, tuned by EM on dev.
- **B–E** are single weight vectors, renormalised over the orders whose context was seen, so each is a proper distribution.

**Continuations.** Each setting continues 100 fact prefixes (60 training facts, 40 held-out) with beam search, width 5, as the chatbot does. Source: `runs/eval1_weights.txt`.

| Setting (λ₁ … λ₅) | Dev PPL | Training facts answered correctly | Held-out | Generic continuation | Median continuation PPL |
| :- | -: | -: | -: | -: | -: |
| **A. context-dependent EM (chosen)** | **145.33** | 37/60 | 0/40 | 43% | 3.75 |
| B. one global EM vector (.20 .53 .22 .04 .004) | 157.56 | 13/60 | 0/40 | 63% | 5.89 |
| C. uniform (.2 each) | 153.72 | 42/60 | 0/40 | 40% | 2.66 |
| D. high orders first (.05 .10 .15 .30 .40) | 168.87 | **44/60** | 0/40 | 39% | 1.78 |
| E. low orders first (.40 .30 .15 .10 .05) | 165.39 | 35/60 | 0/40 | 54% | 6.19 |

(B without renormalisation, as reported in Milestone 2: 166.93.)

**Discussion: the best weights for perplexity are not the best for continuations.**
- The chosen weights (A) are still clearly the best on dev perplexity: 145 against 154–169 for every fixed vector.
- But the setting with the *worst* perplexity among the alternatives, D, which puts 70% of the weight on orders 4 and 5, gets the most training facts right: 44/60 against 37/60. It is followed by uniform (C, 42/60). A loses to D on *the currency of latvia is* (*riga* vs *the euro*) and on *the deputy prime minister of qatar is* (*doha* vs *mohammed bin abdulrahman*).
- The reason is what dev perplexity measures. Dev perplexity averages over 358k tokens of mostly *unseen* prose: 80% of dev 5-grams never occur in training, so the weights that minimise it lean on the bigram and unigram (A puts only 0.12 on λ₅ when the 4-word context was seen once).
- A fact prefix is the opposite case. Its 4-word context was seen, usually exactly once, in the one sentence that holds the answer. Trusting the 5-gram there means copying that sentence, which is what we want for question answering and exactly what dev perplexity punishes.
- B shows the other extreme. Its λ₅ = 0.004 effectively turns it into a trigram model, which forgets the entity and produces *the city .* for 26 of the 100 prefixes.
- On held-out facts no setting gets anything right, because there is nothing to copy.
- We kept A for the evaluation below, because it is the model of Milestones 2–3 and the one whose threshold was tuned. The weights would be the first thing to change, though: a question-answering system should tune λ on *fact-prefix accuracy*, not on prose perplexity.

### 1.2 k for the two generators

**Set-up.** 110 fact-sentence prefixes cut before the answer (`the calling code of libya is`): 100 held-out (test split) and 10 training facts as a contrast, spread over the 14 fields, all words in the vocabulary.
- gen2 draws 50 seeded samples per prefix; best-of-k is the best of the *first* k, so every k sees the same draws, and its time is the time of those k draws.
- gen3 is run separately for each width.
- Perplexity is exp(−mean ln P) of the generated tokens (`</s>` included) under the generating model; continuations are capped at 12 tokens, as in the chatbot.

| Generator | k | Mean PPL | Median PPL | Mean tokens | Ends with `</s>` | Seconds / prefix | Generic* | Correct (train / held-out) |
| :- | -: | -: | -: | -: | -: | -: | -: | -: |
| gen2 best-of-k | 1 | 256.4 | 101.7 | 10.1 | 40% | 0.05 | 2% | 0/10 · 1/100 |
| gen2 best-of-k | 5 | 38.0 | 30.4 | 8.5 | 60% | 0.24 | 5% | 1/10 · 1/100 |
| gen2 best-of-k | 10 | 22.8 | 18.5 | 7.6 | 72% | 0.47 | 6% | 1/10 · 0/100 |
| **gen2 best-of-k** | **20** | **15.4** | **12.0** | 6.9 | 75% | 0.95 | 16% | 1/10 · 0/100 |
| gen2 best-of-k | 50 | 9.9 | 9.3 | 5.9 | 85% | 2.36 | 23% | 5/10 · 0/100 |
| gen3 beam | 1 | 4.79 | 5.32 | 8.7 | 94% | 0.07 | 86% | 8/10 · 0/100 |
| **gen3 beam** | **3** | **3.77** | **3.80** | 7.4 | 99% | 0.26 | 82% | 6/10 · 0/100 |
| gen3 beam | 5 | 3.90 | 3.80 | 6.5 | 99% | 0.48 | 81% | 6/10 · 0/100 |
| gen3 beam | 10 | 9.85 | 9.40 | 2.8 | 100% | 0.89 | 87% | 6/10 · 0/100 |

\* the identical continuation was produced for ≥ 3 different prefixes. Source: `runs/eval1_k.txt`, rows in `runs/eval1_k_rows.tsv`.

**Shape of the curves.**

**Best-of-k** falls monotonically, 256 → 38 → 23 → 15 → 10 (never worse for a larger k: the draws are nested). It falls steeply and then flattens, like the minimum of k random draws: −85% from 1 to 5, only −35% from 20 to 50, for 2.5× the time (time is linear in k). We chose **k = 20**: past it the gain is mostly genericness, with 23% of the winners at k = 50 being continuations shared by ≥ 3 prefixes.

**Beam search** is U-shaped: 4.79 (width 1), **3.77 (3)**, 3.90 (5), 9.85 (10). In 120 of 330 steps a wider beam gave a higher perplexity, because the beam ranks by *total* log probability while perplexity is per token, and a wider beam finds shorter, more probable sentences:
- greedy gives *the largest city in the world .* for 51 of 110 prefixes;
- width 3 gives *a city in the united states .* for 47;
- width 10 gives the empty `. </s>` for 69 (ln P ≈ −5.3 in total, so it beats any real answer, but PPL 14 per token).

Width 3 escapes greedy's dead ends (*the currency of kenya is the only technical university …*) without reaching the empty sentence, at a third of width 10's cost. We chose **width 3**.

**Why the generators differ.** Best-of-k only *filters* random walks through a distribution whose tail holds 70–90% of the mass, so even k = 50 stays far behind beam search (9.9 vs 3.8) at 9× its time. Beam search *searches* the high-probability region directly. The price is that it lands on the same few phrases: 82–87% of its continuations are generic, against 2–23% for best-of-k.

**The warning: low perplexity, useless answer.** The scoring model is the generating model, so the measure rewards what it finds most typical:
- `a city in the united states .` (PPL 3.5, for 52 different prefixes);
- `also based in the city .` (PPL 3.05, for the capital, population, demonym and calling code of Ireland alike);
- the empty `. </s>`.

None of them answers anything. Held-out prefixes get almost the same perplexity as training facts (3.8–4.0 vs 3.1 with beam search), yet 0 of 100 contain the answer. Low perplexity means fluent *for this model*, not true or on topic.

## 2. Evaluation 2: question answering

### 2.1 Set-up

**Gold set.** `data/gold/gold.csv` has 202 questions.
- **Answerable (168).** 12 per question type for all 14 types the rules handle, 8 about training-split entities and 4 about held-out (test-split) entities. Each type has 4–5 hand-written phrasings, used in rotation. The answers come from the Milestone 1 fact sentences.
- **Should be declined (34, 16.8%).**
  - 8 fictional places (*Gondor*, *Elbonia*);
  - 10 real places the corpus never gives that fact for (*Moose Jaw*; checked by searching all three splits);
  - 8 fields that do not apply (*the capital of Calgary*, *the mayor of Australia*);
  - 8 off-topic questions (*Who wrote Hamlet?*).
- **Built before any run.** The set was written, reviewed and committed before the chatbot was run on any of it. Every run prints its sha256 to prove it was not edited.
- **Threshold tuning.** A separate 50-question set about other entities (`tune.csv`) was used only to choose the confidence threshold.
- **Held-out questions count as answerable.** Their answers are in the corpus, so the assignment's definitions make an abstention on one a false negative, even though the model never saw those pages.

**Matching.** `eval_qa.normalize_answer` is applied to both the produced and the gold answer:
- NFC, lowercase, tokenised like the corpus;
- punctuation and the articles *the / a / an* removed;
- thousands separators and a leading *+* removed;
- *km2 / square kilometers* → *square kilometres*, *m / meters* → *metres*.

Two answers match only if the resulting token sequences are **equal**. So *maltese* ≠ *maltese , english and maltese sign language*, *25.0* ≠ *25*, and there are no synonyms. The produced answer is the span the chatbot extracted, the text it puts into its reply sentence. Unit tests: `tests/test_normalize.py`.

**Runs.**
- Each question is asked in a fresh conversation.
- Generators: gen1, gen2 with k = 20 and gen3 with width 3, the values chosen in Evaluation 1.
- The chatbot generates up to the highest threshold of the sweep. The answer-or-abstain decision is then replayed from the saved traces for every lower threshold. This is exact for beam search; for the samplers it is what a run at that threshold would have computed on the same draws.
- **Baseline:** answer every question with the most common training-fact answer for its gold type (*asia* for continent, *euro* for currency, …), and abstain on off-topic ones.

### 2.2 Precision, recall and accuracy

Thresholds were chosen on the tuning set, maximising accuracy over the swept values. Source: `runs/eval2_report.txt`.

| System | Threshold | P | R | Acc | TP | FP | FN | TN | s / question |
| :- | -: | -: | -: | -: | -: | -: | -: | -: | -: |
| Baseline: most common answer per type | – | 0.092 | 1.000 | 0.119 | 18 | 178 | 0 | 6 | 0 |
| gen1 sample | −1.42 | 0.250 | 0.006 | 0.173 | 1 | 3 | 164 | 34 | 0.1 |
| gen2 best-of-20 | −1.80 | 0.644 | 0.255 | 0.347 | 38 | 21 | 111 | 32 | 1.6 |
| **gen3 beam, width 3** | −2.00 | 0.598 | **0.462** | **0.446** | 61 | 41 | 71 | 29 | 0.5 |

**By entity split** (gen3, threshold −2.00):

| Entities | n | P | R | Acc | TP / FP / FN / TN |
| :- | -: | -: | -: | -: | :- |
| training split | 118 | 0.69 | 0.68 | 0.53 | 61 / 27 / 29 / 1 |
| held-out split | 56 | 0.00 | 0.00 | 0.00 | 0 / 14 / 42 / 0 |
| not in corpus (declined) | 28 | – | – | 1.00 | 0 / 0 / 0 / 28 |

**By question type** (P / R / Acc, at the chosen thresholds; gen1 is omitted: it answered 4 questions in total):

| Type | n | Baseline | gen2 best-of-20 | gen3 beam 3 |
| :- | -: | :-: | :-: | :-: |
| capital | 16 | 0 / 0 / 0 | .67 / .60 / .56 | **.80 / .73 / .69** |
| continent | 13 | .54 / 1 / .54 | .83 / .45 / .46 | **.89 / .73 / .69** |
| elevation | 15 | 0 / 0 / 0 | 1 / .42 / .53 | **1 / .50 / .60** |
| official_language | 14 | .14 / 1 / .14 | .75 / .27 / .36 | .45 / .83 / .50 |
| currency | 13 | .31 / 1 / .31 | 0 / 0 / .08 | .56 / .62 / .46 |
| subdivision | 13 | 0 / 0 / 0 | 1 / .42 / .46 | .86 / .50 / .46 |
| calling_code | 12 | .08 / 1 / .08 | 1 / .25 / .25 | 1 / .42 / .42 |
| population | 17 | 0 / 0 / 0 | 1 / .17 / .41 | 1 / .17 / .41 |
| leader | 18 | 0 / 0 / 0 | .25 / .11 / .39 | .25 / .29 / .39 |
| largest_city | 13 | 0 / 0 / 0 | .50 / .18 / .15 | .71 / .45 / .38 |
| area | 14 | 0 / 0 / 0 | 1 / .17 / .29 | 1 / .25 / .36 |
| country | 13 | .15 / 1 / .15 | .43 / .38 / .31 | .40 / .57 / .31 |
| demonym | 13 | 0 / 0 / 0 | .33 / .10 / .15 | .40 / .22 / .23 |
| government | 12 | .17 / 1 / .17 | 0 / 0 / 0 | 0 / 0 / 0 |
| none (off-topic) | 6 | – / – / 1 | – / – / 1 | – / – / 1 |

**Threshold sweep** (P / R / Acc / number answered; − = the threshold's minus sign):

| Threshold | −1.00 | −1.20 | −1.42 (M3) | −1.60 | −1.80 | −2.00 | none |
| :- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| gen3 beam 3 | 1.00 / .02 / .19 / 4 | .96 / .14 / .29 / 25 | .87 / .33 / .43 / 61 | .80 / .40 / **.47** / 76 | .74 / .42 / **.47** / 85 | .60 / .46 / .45 / 102 | .57 / .47 / .44 / 106 |
| gen2 best-of-20 | .60 / .02 / .18 / 5 | .76 / .10 / .25 / 21 | .85 / .20 / .33 / 39 | .73 / .25 / .35 / 52 | .64 / .26 / .35 / 59 | .56 / .27 / .33 / 68 | .29 / .55 / .32 / 144 |
| gen1 sample | 0 / 0 / .17 / 1 | 0 / 0 / .17 / 1 | .25 / .01 / .17 / 4 | .17 / .01 / .17 / 6 | .14 / .01 / .17 / 7 | .17 / .01 / .18 / 12 | .02 / .03 / .14 / 99 |

**What the numbers say.**
- **The model is doing something, but only on training entities.** The baseline's recall is 1.0 because it answers everything, but its precision is 0.09 and its accuracy 0.12. Most of its 18 hits are *asia* for continents. Beam search is 4× more accurate overall, with precision 0.69 and recall 0.68 on training entities.
- **Held-out entities: zero correct.** That holds for every generator at every threshold. The single exception is one lucky best-of-20 sample with no threshold at all. At the chosen thresholds, all 56 held-out questions are wrong or abstained. Every wrong answer on them is a fluent guess that got past the threshold (*Which country is Daegu located in?* → *india*).
- **Threshold trade-off.** Lowering the threshold trades precision for recall smoothly. For beam search, precision goes from 1.00 at −1.0 (4 answers) to 0.87 at Milestone 3's −1.42 (61 answers) to 0.60 at −2.0 (102 answers); recall goes from 0.02 to 0.46.
- **The threshold chosen on the tuning set did not transfer perfectly.** The 50-question tuning set chose −2.0 (tuning accuracy 0.52), but on the gold set −1.6 and −1.8 are slightly better (0.465 vs 0.446). Fifty questions are too few to place the threshold to ±0.2. We report the tuned value rather than the one that looks best here.
- **Between generators:**
  - **gen1** hardly ever produces a well-typed, confident answer (4 answers at −1.42, 1 correct). A single random walk almost never lands on the answer.
  - **gen2** is the most precise at moderate thresholds (0.85 at −1.42), but its recall is about half of beam search's at 3× the time.
  - **gen3** dominates on accuracy and recall at every threshold below −1.2.
- **Government is 0/12 for every generator.** Its answers (*unitary parliamentary republic*) are long, and the model prefers to continue *the government of serbia is* with the capital (*belgrade*). The 4-word history *government of serbia is* was seen once, and the backoff *of serbia is* points to the capital.

### 2.3 Which rules do the work

gen3, threshold −2.00. All 52 rules plus "no rule", from `runs/eval2_report.txt` §5. Rules with no correct answer and the never-fired rules are grouped.

| Rule | Matched | Answered | Correct | Precision |
| :- | -: | -: | -: | -: |
| capital_of | 10 | 5 | 4 | 0.80 |
| largest_city_of | 7 | 5 | 4 | 0.80 |
| continent_in | 7 | 5 | 4 | 0.80 |
| subdivision_in | 7 | 5 | 4 | 0.80 |
| country_in | 7 | 7 | 4 | 0.57 |
| elevation_howhigh | 7 | 3 | 3 | 1.00 |
| currency_used_in | 6 | 4 | 3 | 0.75 |
| leader_title | 14 | 7 | 2 | 0.29 |
| language_spoken | 7 | 6 | 2 | 0.33 |
| calling_code_of, generic_of, language_of, elevation_poss, calling_code_dial, continent_of, continent_on, subdivision_of, capital_poss (2 correct each) | 32 | 20 | 18 | 0.90 |
| population_of, demonym_called, demonym_of, area_of, elevation_of, currency_does_use, population_howmany, largest_city_poss, language_speak, currency_of, area_km, calling_code_poss, capital_where (1 correct each) | 55 | 21 | 13 | 0.62 |
| government_type, government_of, government_how | 9 | 8 | 0 | 0.00 |
| country_where (*where is X*) | 3 | 3 | 0 | 0.00 |
| generic_poss, leader_poss | 6 | 3 | 0 | 0.00 |
| area_howbig, population_howmany2, population_poss, population_populous, leader_generic | 10 | 0 | 0 | – |
| **(no rule matched)** | 15 | 0 | 0 | – |
| **never fired:** greeting, goodbye, thanks, help, followup_field, followup_entity, area_poss, subdivision_generic, country_of, country_inwhich | 0 | 0 | 0 | – |

**Reflection.**

*Where the correct answers come from.*

- The correct answers are distributed across a relatively large number of rules because the gold set uses four to five different question phrasings per type. As a result, 19 rules account for 80% of the 61 correct answers.
- However, the five best-performing rules (`capital_of`, `largest_city_of`, `continent_in`, `subdivision_in`, and `country_in`) account for approximately one-third of all correct answers. The 15 rules that achieved a precision of 1.0 share two common characteristics:
  - They convert questions directly into the corresponding Milestone 1 fact template, *the F of E is*.
  - They target fields with relatively short answers, such as capital cities, continents, provinces, calling codes, and elevations.
- Comparing the generated prefixes with the original Milestone 1 fact sentences helps explain why these rules perform well. The generated prefixes exactly match the beginning of the corresponding training sentences. For example:
  - *the province of jiaxing is | zhejiang .* matches the training sentence *the province of jiaxing is zhejiang .*
  - *the largest city of the comoros is | moroni .* matches the training sentence *the largest city of the comoros is moroni .*
- These rules do not rely on complex transformations. Instead, their effectiveness comes from accurately reconstructing the beginning of the training sentences, including articles such as *the* in *the comoros*, which are recovered through entity variants.

*Rules that fire frequently but have low accuracy.*

- The `leader_title` rule was triggered 14 times but produced only two correct answers. The main limitations are associated with the generated prefixes and the training data rather than the interpretation of the questions:
  - Some leadership facts in Milestone 1 contain inconsistent or noisy information. For example, Ghana's speaker is represented as *the speaker of parliament is …*
  - Names that appear only once in the training data are often represented as `<unk>`, preventing the model from generating the correct names.
  - Prefixes such as *the mayor of X is* are associated with hundreds of different names in the training data. Consequently, the model may favour a more frequent name rather than the correct one. For instance, *the governor-general of australia is* produces *sam matekane*, the prime minister of Lesotho. Although the answer belongs to a relevant category, it refers to the wrong entity.
- All three government-related rules are triggered appropriately but consistently produce incorrect answers due to the limitations discussed in Section 2.2.
- The `country_where` rule provides a reasonable interpretation of questions such as *Where is X?* However, all three responses identify the wrong field of the correct entity. For example, *the country of qingyuan is* produces *guangdong*, which is its province rather than its country. This occurs because the four-word context appears only once in the training data, while the shorter context, *of qingyuan is*, is more frequently associated with the province.
- The `generic_poss` rule incorrectly extracts the entity in certain questions. For example, given *What is Montenegro's form of government?*, the rule captures *what is montenegro* instead of simply *montenegro*. This results in the incorrect prefix *the government of what is montenegro is*.

*Rules that never fire and questions that do not match any rule.*

- The six conversational rules were never triggered because the gold set does not contain greetings or follow-up questions.
- The remaining four unused rules can be explained by overlapping question patterns. Certain question phrasings match another rule before reaching the intended one. For example, *What's the total area of X?* matches `generic_of` rather than `area_poss`, while *What country is X in?* matches `country_in` rather than `country_of`.
- Of the 15 questions that did not match any rule, nine were valid and answerable but used phrasings that were not considered during rule development. Examples include:
  - *In which country is X?*
  - *Which city in X has the most people?*
  - *In which province is X?*

  These questions begin with prepositions or noun phrases that the existing rules were not designed to recognize. The remaining six questions were off-topic and were correctly declined by the system.
- Overall, this highlights a limitation in our approach to rule development. Our rules were primarily designed by converting existing fact templates into question patterns, whereas the questions in the gold set reflect how users would naturally ask for information. The nine unanswered but valid questions demonstrate this gap and suggest that incorporating a wider variety of natural question phrasings could improve the system's coverage and overall performance.

### 2.4 Error analysis

All 112 wrong answers (FP) and false abstentions (FN) of gen3 at −2.00, sorted by `eval_qa.categorize`. The categories are checked in this order:
1. no rule matched;
2. ambiguous gold;
3. prefix never seen in `train.all.txt`;
4. the gold answer appears in one of the generator's candidates but was not the one extracted;
5. the answer is a value of the same field for another entity;
6. otherwise, a generic drift.

| Category | FP | FN | Total | Example (real output) |
| :- | -: | -: | -: | :- |
| No rule matched | 0 | 9 | 9 | *Which city in Cook Islands has the most people?* → fallback reply (gold *avarua*) |
| Rule matched, prefix never occurs in training | 21 | 44 | **65** | *On which continent is Lanzhou?* (held-out) → `the continent of lanzhou is` \| *a city in the united states .* → abstain |
| Prefix occurs, generator drifted to a generic continuation | 8 | 17 | 25 | *What is the population of Jamaica?* → `the population of jamaica is` \| *the jamaican dollar .* → abstain (gold 2824913 is `<unk>`) |
| Right kind of thing, wrong entity | 1 | 0 | 1 | *Who is the governor-general of Australia?* → *sam matekane* (gold *sam mostyn*) |
| Right answer in a continuation, lost by extraction / selection | 9 | 1 | 10 | *Which languages are official in Haiti?* → top beam *french .*; another beam had *french and haitian creole* |
| Gold answer ambiguous | 2 | 0 | 2 | *What's Vanuatu's largest city?* gold *capital*, an infobox artefact |
| total | 41 | 71 | 112 | |

**Reading it.**
- **58% of the errors are "prefix never seen".** 52 of those 65 are held-out entities, whose fact sentences are by construction not in training.
- The other 13 are training-split entities where the rule's prefix and the fact differ: the fact uses another name (*parliament* for Ghana), the entity was mis-captured (*what is montenegro*), or the field does not apply (*the state of canada is*). These cannot be fixed by search or thresholds.
- Every error in the categories below is about a training entity.
- **The other big group is drift (25).** The prefix was in training, but the 5-gram context after it was seen once and its weight bucket gives λ₅ ≈ 0.12, so a frequent continuation (*the jamaican dollar*, *asia*) outscores the one true one. Population answers drift most because 48% of them are `<unk>` and cannot be produced.
- **The "lost by extraction or selection" cases** are mostly long answers. The beam kept a short prefix of the answer or a related name; the full answer existed in a lower-ranked beam.
- **Category counts for the other generators** (`runs/eval2_report.txt`):
  - gen2: no rule 9, unseen 62, generic 34, wrong entity 3, extraction 17, ambiguous 2, below threshold 5;
  - gen1: generic drift 91 of 167 errors.
  - The samplers fail mostly by drifting, beam search mostly on prefixes it never saw.

## 3. What we would change, and what an n-gram model can and cannot do

**Milestone 1.**

- **Fact templates.** The chatbot's ability to answer questions correctly depends heavily on the quality of the fact sentences generated in Milestone 1. Every correct answer is a direct reproduction of a fact sentence from the training data. Therefore, greater attention should have been given to the process of converting infobox information into structured sentences.
  - Some fact sentences contain incorrect entities. For example, Ghana's speaker is represented as *the speaker of parliament is alban bagbin*, meaning that the expected prefix *the speaker of ghana is* does not appear in the training data.
  - Some extracted values contain irrelevant or improperly formatted infobox information. For instance, Vanuatu's largest city is recorded as *capital*, while South Africa's language information is represented as *12 languages, khoe languages …*
  - In some cases, entities are represented by alternative names rather than their corresponding page titles, such as *City of Ekurhuleni Metropolitan Municipality* instead of *ekurhuleni*.
  - To address these issues, we would validate each fact sentence against its corresponding page title, remove invalid values, and generate two or three alternative phrasings for each fact, such as *ottawa is the capital of canada*. This would expose the model to the same factual information across multiple contexts.

- **Rare words.** In Milestone 2, words that appear only once in the training data are replaced with `<unk>`. Since many population figures and leadership names occur only once, the model is unable to generate these answers. A fact-aware vocabulary that preserves every token appearing in a fact sentence would address this limitation with minimal additional cost.

- **The data split.** Splitting the dataset by page means that facts associated with held-out entities are entirely excluded from the training data. Although this is an appropriate method for evaluating generalisation, it also exposes a fundamental limitation of the n-gram model, as discussed below.

**Milestone 3.**

- **Missing question phrasings.** Several natural question structures, such as *In which country is X?* and *Which city in X has the most people?*, were not recognised by any of the existing rules. This occurred because the rules were developed around the structure of the fact templates rather than the way users naturally phrase questions. Defining a diverse set of natural question phrasings before developing the rules would have helped improve coverage.

- **Incorrect entity extraction.** The general-purpose rules occasionally extract entities incorrectly. For example, when processing *What is Montenegro's form of government?*, the `generic_poss` rule identifies *what is montenegro* as the entity instead of simply *montenegro*. Improving the specificity of these rules would reduce such errors.

- **Competing country templates.** Both country templates were evaluated, with the chatbot selecting the answer associated with the higher confidence score. However, the less reliable template, *X is a city in*, occasionally produces incorrect answers such as *india* with greater confidence. Removing this weaker template would help prevent these errors.

- **Field-specific type checks.** Answer validation should be tailored to the expected field. For example, country validation should accommodate multi-word country names such as *people 's republic of china*, while demonym validation could use a predefined list of capitalised terms. Implementing more specific validation criteria would allow the chatbot to abstain from answering in cases where it would otherwise produce a confident but incorrect response.

**What an n-gram model can and cannot do.**

- **Factual retrieval.** An n-gram model can successfully retrieve factual information when the generated prefix exactly matches a training fact sentence and all the necessary answer tokens are present in its vocabulary. Under these conditions, beam search can reproduce the original fact sentence. This is demonstrated by the precision of 0.93 achieved on training entities using the Milestone 3 confidence threshold of −1.42.

- **Limited generalisation.** Across the 56 held-out questions, the model failed to produce a single correct answer using any generator at the evaluated confidence thresholds. The only exception was one correct response obtained through unthresholded best-of-20 sampling. A 5-gram model does not possess semantic knowledge that would allow it to recognise, for example, that Shantou is a Chinese city. When given the prefix *the continent of shantou is*, the model relies on shorter contexts because the complete context is unavailable. Consequently, it may generate a frequent continuation from the training corpus, such as *a city in the united states*, rather than a factually correct answer.

- **Unreliable confidence scores.** The model's confidence scores reflect the likelihood of a word sequence rather than its factual accuracy. As a result, questions involving held-out entities can receive responses that are just as fluent as those involving known entities. This explains why adjusting the confidence threshold to accept more correct answers also increases the number of incorrect responses.

- **Loss of question context.** When a four-word history such as *capital of ireland is* does not appear in the training data, the interpolation process relies more heavily on shorter contexts, such as *of ireland is* and *ireland is*. These shorter contexts no longer contain the word identifying the requested field. Consequently, questions about Ireland's capital, population, demonym, and calling code can all produce the same irrelevant continuation, *also based in the city*. This demonstrates the model's inability to preserve the original intent of a question when the relevant context is missing.

Overall, an n-gram model functions primarily as a statistical lookup mechanism supported by smoothing techniques. Although it can effectively retrieve previously encountered facts, it lacks the semantic understanding and reasoning capabilities required to generalise beyond its training data. Its effectiveness as a question-answering system therefore depends heavily on the overlap between the generated question prefixes and the fact sentences present in the training corpus.
