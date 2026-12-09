# Answer to the methodological critique

Scope: BGE-large-en-v1.5 vs MedCPT on the frozen GreenPaper corpus (`scale50k_v6_out`,
76,878 chunks), four fusion configurations (A–D), k ∈ {3, 5, 10, 25, 50}, queries = the 500
MedQuAD questions held out of the corpus build (472 usable). Every number below is
recomputed from the frozen artifacts; nothing is quoted from an earlier run.

**Verdict in five lines.**

1. The query set measures *condition-entity retrieval*, not clinical question answering. Claims
   must be scoped accordingly; they do not transfer to MedQA/exam or ad-hoc literature queries.
2. The relevance labels (binary condition mention) structurally favour lexical matching. This
   inflates BM25 and caps precision-style metrics; it is the main reason BM25 leads every pooled comparison.
3. Cross-stratum behaviour is **not tested at all**: each query is scored only inside its own
   stratum, and the router is handed the stratum label. Worse, the cross-fitted router selects
   `cfgB` (MedCPT+BM25) for **all five domains in both folds**, so the validated D is *identical to B*.
   The domain-routing contribution does not survive validation.
4. After Holm correction over Experiment 1's 24 tests, only Clinical Guidelines survives
   (nDCG@3, and recall/MRR@3 marginally). "MedCPT is the better medical encoder" is not supported;
   the pooled nDCG@3 difference has p_holm = 0.60.
5. Fusion-vs-BM25 survives a query-clustered bootstrap for nDCG@3/@10 and recall@3, but not for
   MRR or recall@10. Equivalence claims for Pharmacology/Textbooks are unwarranted — those CIs are
   ±0.06–0.08 wide.

---

## 1. Are the queries suitable for the claim being made?

**What they are.** 472 of the 500 held-out MedQuAD questions for which a condition entity could be
resolved (28 dropped, see below). By question type, counted over the 874 query-domain pairs:
`info` 238, `treatment` 157, `symptom` 97, `inheritance` 89, `diagnosis` 84, `cause` 56,
`frequency` 48, `genetic` 46, `susceptibility` 26, `prognosis` 18, `stages` 11, `complications` 4.

**Why that is a narrow instrument.**

- *Consumer-health register.* These are short lay questions ("What are the symptoms of X?") from a
  patient-information source. They exercise vocabulary mismatch between lay phrasing and biomedical
  text, but not the failure modes of MedQA-style vignettes (long context, multi-fact reasoning,
  distractor conditions, negation) or of literature search (no entity anchor, many partially relevant
  documents). Conclusions here do not transfer to either.
- *Every query names a condition, and that name is also the gold criterion.* The condition string is
  simultaneously the strongest lexical cue in the query and the definition of relevance. This makes
  the task partly tautological for a term-matcher: BM25 matches the disease name in the chunk by
  construction. It is the single largest structural advantage in the setup and it explains most of
  the BM25 result (Section 2).
- *Template redundancy.* A large share of queries share a question frame that differs only in the
  disease name. Query-side variance is therefore low, encoder differences are averaged over near-duplicate
  frames, and the effective sample size for "does model X handle medical semantics better" is much
  smaller than 472.
- *The 28 dropped queries are not missing at random.* They are exactly the questions with no
  resolvable condition (qtype-only templates), so the evaluated set is biased toward
  condition-anchored questions and away from the most generic informational queries.
- *Chunks are ~256 tokens* (median 256, p90 341, max 408), i.e. single-passage granularity. No
  multi-paragraph synthesis, no tables, no figures — so nothing here speaks to long-document retrieval.

**Consequence for the paper.** Write "on consumer-health condition questions against a
passage-level biomedical corpus". Do not write "medical retrieval" or "clinical QA", and do not
extrapolate the ranking to MedQA-style benchmarks.

---

## 2. What do the relevance labels actually measure?

**Definition implemented.** A chunk is relevant iff its `title + text` contains one of the query's
condition aliases as a word-boundary substring match (`build_gold_patterns`, `norm`, padded text).
Binary. No graded levels. No requirement that the chunk *answers* the question — only that it names
the condition.

**What this produces** (874 pairs):

| statistic | value |
|---|---|
| n_relevant mean / median / min / max | 15.4 / 4 / 1 / 505 |
| share of pairs with exactly 1 relevant chunk | 22.4% |
| share with ≤ 2 / ≤ 3 / ≤ 5 / ≤ 10 relevant chunks | 39.7% / 49.8% / 62.2% / 74.3% |
| share of pairs already at recall@3 = 1.0 under BM25 | 40.7% |
| share already at recall@5 = 1.0 under BM25 | 50.9% |

Three consequences:

- **Label leakage toward the lexical baseline.** Any chunk that mentions the disease counts,
  including chunks that mention it incidentally (a comorbidity list, a differential-diagnosis
  paragraph about something else). BM25 is rewarded twice: by the entity string in the query and by
  the mention-only definition of relevance. Dense models must recover the entity *semantically* and
  are then judged on the same string. The ordering BM25 > every dense/fusion system should be read
  as a property of this label design, not as evidence that lexical retrieval is better for medicine.
- **Gold-set size variance is 1:505.** Metric means pool across pairs with wildly different |R|,
  and a single large-|R| query contributes up to 505 relevant chunks to the numerator while counting
  once in the denominator. Recall differences are dominated by a handful of big-gold queries.
- **Precision-side metrics are optimistic for everyone.** nDCG and MRR are computed against a binary
  "mentions the condition" judgement, so a system that puts a condition-mentioning but uninformative
  chunk at rank 1 scores the same as one that puts the answering passage there. This is why pooled
  nDCG is 0.895 while pooled recall@3 is 0.587: the ranker looks excellent and the recall does not
  follow.

**The direction of the bias.** It inflates all systems roughly together, but it inflates BM25
specifically and compresses the separation between the two dense encoders. The BGE-vs-MedCPT
contrast (Section 4) is therefore the result that is least damaged by the label design; the
"fusion beats BM25" claim is the most damaged.

**Minimum fix if the label critique must be answered empirically.** Sample 150 pairs (stratified,
50/50 from pairs where BM25 and MedCPT disagree at rank 1), grade 0 = does not mention, 1 = mentions
only, 2 = mentions and addresses the query's intent, with two annotators and Cohen's κ reported.
Then re-run the four configurations on the "grade ≥ 2" gold. A cheaper intermediate: restrict gold to
chunks whose `section`/question type matches the query's qtype, which removes incidental mentions
without human annotation.

---

## 3. Does within-stratum evaluation test cross-stratum routing? (No.)

**What the code does** (`run_fusion_configs_multik.py`, per stratum):

```python
chunk_idx = np.array([i for i, s in enumerate(strata) if s == stratum])
bge_top = base.top_k_rows(bge_q[q_idx] @ bge_mat[chunk_idx].T, DEPTH)
bm = SimpleBM25([texts[i] for i in chunk_idx])
```

Every query is scored only against chunks of its own stratum, and BM25 is **rebuilt per stratum**,
so its IDF statistics come from that stratum alone. The reported candidate pools are therefore
38,821 / 17,921 / 8,995 / 6,850 / 4,291 chunks instead of the real 76,878.

**Three things this cannot show.**

1. *Merged-pool behaviour.* IDF weights, competition for top-k slots, and HNSW recall all change
   when the five strata are pooled. A +0.05 nDCG inside a 4,291-chunk pool need not survive in a
   76,878-chunk pool, and the relative standing of BM25 (whose scores are pool-dependent) versus
   dense cosine (whose scores are not) is precisely what merging perturbs.
2. *Routing as a decision problem.* `cfgD` applies `ROUTE[stratum]` to a query whose stratum is
   already given by the evaluation harness. At test time the stratum is unknown; the system must
   either merge or classify the query first. The experiment solves the routing problem by
   assumption and then measures the retrieval outcome.
3. *The routing hypothesis itself.* The cross-fitted check (`routing_crossfit`, router trained on
   one fold, applied to the other) selected **`cfgB` for every domain in both folds**:

   | domain | fold 0 | fold 1 |
   |---|---|---|
   | PubMed | cfgB | cfgB |
   | Clinical Guidelines | cfgB | cfgB |
   | Medical Textbooks | cfgB | cfgB |
   | NIH Health Information | cfgB | cfgB |
   | PubMed Pharmacology | cfgB | cfgB |

   Its metrics are exactly cfgB's (nDCG@3 0.8765, nDCG@10 0.8832, recall@3 0.5682, recall@10 0.7755,
   MRR@3 0.9119, hit@3 0.9508). So the only routing rule that is validated out of fold is
   "always MedCPT+BM25", i.e. **D_crossfit ≡ B**.

   The in-sample routing table used by `cfgD` (BGE for PubMed/Textbooks/Pharmacology, MedCPT for
   Guidelines/NIH; 344 BGE-routed vs 530 MedCPT-routed pairs) is chosen from Experiment 1's
   per-domain winners. After correction (Section 4) those winners are mostly noise: PubMed's BGE
   advantage is +0.057 nDCG@3 (p_holm = 0.60) and Guidelines' MedCPT advantage is −0.079
   (the one real signal). Selecting per-domain winners from inconsistent, mostly non-significant
   differences is selection on noise, and the fold-CV result is the demonstration: when the choice is
   validated, it collapses to a single model.

**Required reporting change.** Present two rows, not one:
`D_lookup` (in-sample routing, nDCG@3 0.8503) and `D_crossfit` (= B, 0.8765). State plainly that
domain routing showed no validated benefit and that the honest reading of D is "B, with extra
machinery". Do not present D as evidence that routing helps; it is also worse than BM25 on every
metric at every k.

Also note the k-fragility of the D-vs-C contrast: at @3 it is not significant (cluster CI
[−0.0013, +0.0200], p ≈ 0.087), at @10 it is (CI [+0.0025, +0.0181], p = 0.008). Single-k claims
about D are not safe.

---

## 4. Multiplicity: what survives correction?

Experiment 1 = 5 strata + pooled, × 4 metrics = **24 paired bootstrap tests** (2000 replicates,
two-sided). Holm step-down, recomputed in `stats_checks.py`:

| region | metric | Δ (BGE−MedCPT) | p | p_Holm | survives |
|---|---|---|---|---|---|
| Clinical Guidelines | nDCG@3 | −0.0794 | <0.001 | <0.001 | **yes** |
| Clinical Guidelines | recall@3 | −0.0757 | 0.002 | 0.046 | **yes (marginal)** |
| Clinical Guidelines | MRR@3 | −0.0766 | 0.002 | 0.046 | **yes (marginal)** |
| Clinical Guidelines | hit@3 | −0.0872 | 0.004 | 0.084 | no |
| NIH Health Information | MRR@3 | −0.0466 | 0.014 | 0.280 | no |
| PubMed | MRR@3 | +0.0755 | 0.016 | 0.304 | no |
| ALL (pooled) | hit@3 | −0.0286 | 0.024 | 0.432 | no |
| NIH Health Information | nDCG@3 | −0.0371 | 0.030 | 0.510 | no |
| ALL (pooled) | MRR@3 | −0.0273 | 0.030 | 0.510 | no |
| ALL (pooled) | nDCG@3 | −0.0240 | 0.040 | 0.600 | no |
| PubMed | nDCG@3 | +0.0570 | 0.042 | 0.600 | no |
| all remaining 13 tests | — | — | ≥0.086 | 1.000 | no |

**What this means.** The defensible claim is exactly one stratum wide: *on Clinical Guidelines
passages, MedCPT ranks better than BGE (nDCG@3 −0.079, recall@3 −0.076, MRR@3 −0.077, all
multiplicity-corrected)*. Everything else — pooled, PubMed, NIH, Textbooks, Pharmacology — is
corrected away. In particular:

- "MedCPT is the better medical encoder" is **not** supported: pooled nDCG@3 has p_holm = 0.60, and
  the pooled direction is 0.024 nDCG, i.e. negligible.
- PubMed actually favours **BGE** nominally (+0.057 nDCG@3) and is the only region where the sign
  flips against the headline. That inconsistency is the reason per-domain routing cannot be trusted
  (Section 3).
- Report p-values at bootstrap resolution: with 2000 replicates the smallest attainable two-sided
  p is 0.0005, so print `p < 0.001`, never `p = 0.000`.

**Fusion comparisons.** The per-domain fusion table has 11 comparisons × 5 regions × metrics; if any
individual cell is quoted it needs the same treatment. The four pre-registered contrasts are handled
with the query-clustered bootstrap below; treat the rest of the per-domain fusion table as exploratory
and label it as such.

---

## 5. Recall@3 capping and metric aggregation

**The capping is real and it is large.** With 49.8% of pairs having ≤ 3 relevant chunks, recall@3 is
1.0 by construction for almost half the sample, and BM25 already saturates on 40.7% of pairs. The
metric is bounded above at 1.0 and mixes "found the only chunk" (a trivial task) with "found 3 of
300" (a hard one). Differences at @3 are compressed toward the ceiling, and the pooled mean is
weighted by |R| through the numerator.

**But the ordering is not a capping artifact.** Recomputing at larger k and under macro-averaging
gives the same ranking:

| system | nDCG@3 micro | nDCG@3 macro | nDCG@10 micro | nDCG@10 macro | recall@10 micro | recall@10 macro |
|---|---|---|---|---|---|---|
| BM25 | 0.8952 | 0.8769 | 0.9006 | 0.8833 | 0.7882 | 0.7592 |
| MedCPT+BM25 (B) | 0.8765 | 0.8717 | 0.8832 | 0.8814 | 0.7755 | 0.7569 |
| routed+BM25 (D) | 0.8503 | 0.8329 | 0.8558 | 0.8406 | 0.7497 | 0.7197 |
| BGE+MedCPT+BM25 (C) | 0.8409 | 0.8284 | 0.8454 | 0.8362 | 0.7457 | 0.7194 |
| BGE+BM25 (A) | 0.8293 | 0.8124 | 0.8253 | 0.8142 | 0.7207 | 0.6954 |
| MedCPT alone | 0.6946 | 0.6709 | 0.7019 | 0.6835 | 0.6364 | 0.6110 |
| BGE alone | 0.6706 | 0.6550 | 0.6650 | 0.6476 | 0.5865 | 0.5522 |

Macro = unweighted mean of the five strata (which removes the NIH dominance: NIH supplies 358 of 874
pairs, 41%, so the micro-average is largely a NIH average). Both aggregations give the same order, so
the *ordering* claim is robust; the *magnitude* claim should be made at @10 or @50, not @3.

**Recommended metric reporting.**

- Primary: nDCG@10 and recall@50 (BM25 recall@50 = 0.9363, B = 0.9359 — the systems converge at deep
  k, which is worth showing rather than hiding).
- Add a size-normalized recall: `recall@min(k,|R|)` (R-precision at k), which is not capped and does
  not let |R| drive the mean.
- Report both micro (over the 874 pairs) and macro (over the 5 strata).
- Keep nDCG, but state it is computed against binary mention labels (Section 2), so it measures
  ranking of condition-mentioning chunks, not answer quality.

---

## 6. "No difference" is not equivalence

Non-significance at n = 71 or n = 134 is an absence of evidence, and here the intervals are wide
enough to be uninformative:

| stratum | pairs | Δ nDCG@3 (BGE−MedCPT) | 95% CI |
|---|---|---|---|
| PubMed Pharmacology | 71 | −0.0114 | [−0.0794, +0.0584] |
| Medical Textbooks | 134 | −0.0088 | [−0.0699, +0.0567] |
| Clinical Guidelines | 172 | −0.0794 | [−0.1274, −0.0358] |

The Pharmacology interval is compatible with MedCPT being 8 points worse *or* 6 points better. That
is "not measurable at this n", not "equal". Textbooks is the same story. To claim equivalence you need
a pre-specified margin (e.g. ±0.02 nDCG) and a TOST procedure on the paired differences; otherwise
report the CI and the n, and say the comparison is underpowered. With 71 pairs and a within-pair SD
of roughly 0.25, the detectable effect at 80% power is about 0.08 nDCG — larger than any effect
observed anywhere in this study.

**The naive bootstrap was also too narrow for the fusion contrasts.** The 874 pairs come from 377
distinct queries (a query contributes 1–5 pairs, one per stratum where its condition appears), so the
pair is not the independent unit. Query-clustered bootstrap (2000 replicates, resampling `qi`):

| comparison | metric | naive Δ | cluster 95% CI | p_cluster | p_naive |
|---|---|---|---|---|---|
| B vs BM25 | nDCG@3 | −0.0187 | [−0.0353, −0.0018] | 0.034 | 0.022 |
| B vs BM25 | nDCG@10 | −0.0175 | [−0.0318, −0.0026] | 0.026 | 0.008 |
| B vs BM25 | MRR@3 | −0.0118 | [−0.0276, +0.0040] | 0.145 | 0.134 |
| B vs BM25 | MRR@10 | −0.0116 | [−0.0269, +0.0029] | 0.111 | 0.122 |
| B vs BM25 | recall@3 | −0.0188 | [−0.0349, −0.0023] | 0.026 | 0.018 |
| B vs BM25 | recall@10 | −0.0127 | [−0.0275, +0.0024] | 0.099 | 0.082 |
| B vs A | nDCG@3 | +0.0472 | [+0.0307, +0.0645] | <0.001 | — |
| B vs A | recall@10 | +0.0548 | [+0.0395, +0.0713] | <0.001 | — |
| C vs B | nDCG@3 | −0.0356 | [−0.0485, −0.0233] | <0.001 | <0.001 |
| C vs B | recall@10 | −0.0298 | [−0.0407, −0.0188] | <0.001 | <0.001 |
| D vs C | nDCG@3 | +0.0094 | [−0.0013, +0.0200] | 0.087 | 0.094 |
| D vs C | nDCG@10 | +0.0103 | [+0.0025, +0.0181] | 0.008 | 0.028 |
| D vs C | MRR@3 | +0.0063 | [−0.0053, +0.0173] | 0.269 | 0.268 |
| D vs C | recall@10 | +0.0040 | [−0.0059, +0.0133] | 0.434 | 0.452 |

So the corrected statement is: **BM25 beats B for nDCG@3/@10 and recall@3; the MRR and recall@10
differences are not established.** B vs A and C vs B are unaffected by clustering. D vs C is
significant only at @10 and is in any case a comparison between B and B (Section 3).

---

## 7. Implementation checks

Verified on the frozen snapshot (all re-checked this session):

| check | result |
|---|---|
| BGE query instruction prefix applied | yes, `encode_bge` prepends the retrieval instruction |
| MedCPT query encoding | Query-Encoder, CLS pooling, `max_length=512` |
| Index type / metric | both `IndexHNSWFlat`, `METRIC_INNER_PRODUCT` |
| Vector normalization | stored vectors unit norm (mean = min = max = 1.0); queries passed through `l2norm` before scoring, so cosine ≡ inner product |
| Exactness of scoring | `reconstruct_n` over the stored vectors, restricted to the stratum; HNSW only affects `search`, not reconstruction, so the fusion numbers are exact, not approximate-NN |
| **Index ↔ chunk alignment (BGE)** | 80/80 random chunks rank themselves at top-1 (similarity 1.0) |
| **Index ↔ chunk alignment (MedCPT)** | 80/80 random chunks rank themselves at top-1 (similarity 1.0) |
| Chunk truncation confound | none: chunk tokens mean 234, median 256, p90 341, max 408 — both encoders (512-token limit) see the whole chunk |
| RRF settings | k = 60, depth = 100 per retriever, depth ≥ max evaluated k (50) |
| BM25 | repo `SimpleBM25`, Okapi k1 = 1.5, b = 0.75, **rebuilt per stratum** over that stratum's texts (this is the pool-fairness caveat from Section 3) |
| Artifact freeze | chunks `ead9f111…` (76,878 lines), BGE `41618aa9…`, MedCPT `289f0433…`, holdout `b979a5d7…` — no index/chunk drift (the Kaggle kernel v2 build had a mismatch, which is why this local snapshot is used) |
| Metric implementation | recall, hit, MRR, nDCG at k ∈ {3,5,10,25,50}; nDCG gain binary, log2 discount, ideal DCG from |R| |
| Gold matching | alias word-boundary substring on normalized `title + text`, per stratum |

**Not verified / known gaps.** Single seed (42) throughout, no variance over index build or query
sampling; no human relevance judgements, so label noise is unquantified; HNSW search-time recall
untested (irrelevant here because scoring is exact, but it matters if anyone reruns with `search`);
no per-stratum ablation of the alias set (over-broad aliases inflate |R|, e.g. the 505-chunk pair);
no query-paraphrase robustness test; the "merged pool" and "unknown-stratum routing" experiments
that Section 3 says are missing have not been run.

---

## 8. What can be written, and what cannot

**Supported.**

- On Clinical Guidelines passages, MedCPT ranks condition-mentioning chunks better than BGE
  (nDCG@3 −0.079, recall@3 −0.076, MRR@3 −0.077; Holm-corrected). This is the paper's one solid
  encoder-level finding.
- On this query set and this label definition, BM25 outperforms every dense and fusion configuration
  on nDCG@3/@10 and recall@3, and BM25+MedCPT is the best fusion (all differences cluster-bootstrap
  significant except MRR and recall@10).
- Adding BGE to MedCPT+BM25 (C) *hurts* relative to B on every metric, significantly.
- All systems converge at deep k (recall@50: 0.936 BM25 vs 0.936 B), so the differences are
  head-of-ranking effects, not coverage effects.

**Not supported (and should be removed or rewritten).**

- "MedCPT is the better medical retrieval encoder" — pooled difference is p_holm = 0.60.
- "Domain routing improves retrieval" — cross-fit router selects one model everywhere; D ≡ B, and
  D is worse than BM25.
- Any stratum-level conclusion for Pharmacology or Textbooks, including "comparable" or "no
  difference" — those CIs span ±0.06–0.08.
- Any claim about merging the strata or about routing without a known stratum — untested.
- Any claim that these results transfer to MedQA/USMLE-style or ad-hoc literature retrieval.
- "Fusion beats BM25 on MRR / recall@10" — not significant under clustering.

**The three experiments that would close the remaining gaps** (in order of value per unit effort):
1. Pooled-pool evaluation over all 76,878 chunks, with and without routing — the experiment the
   current design silently substitutes.
2. Graded relevance on a 150-pair sample (mention vs answers), reporting κ, then rerun A–D.
3. Query-level clustering throughout, with macro-averaged metrics as the headline.

---

## Files

| file | content |
|---|---|
| `stats_checks.py` → `stats_checks.json` | Holm table for Experiment 1; query-clustered bootstrap for the four fusion contrasts |
| `self_retrieval_small.py` → `self_retrieval_check.json` | 80-chunk index↔chunk alignment check, both indexes (`bge_top1` 80/80, `medcpt_top1` 80/80) |
| `test_queries.md` | all 472 evaluated queries by qtype, plus the 28 skipped |
| `fusion_multik_summary.csv` | all systems × metrics × k, per stratum and pooled |
| `fusion_multik_per_query.csv` | 874 per-pair rows (input to every bootstrap above) |
| `bge_vs_medcpt_summary.csv` | Experiment 1 per-stratum table |
