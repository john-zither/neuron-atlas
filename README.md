# neuron-atlas

Do different parts of a language model handle different kinds of work?

For each test item, this project records which MLP neurons the model's
answer depends on. It then groups items by those neurons and checks the
groups by removing neurons and seeing what breaks.

Models: OLMo-2 1B (AI2) and Qwen2.5-1.5B (Alibaba), both base models, run
in fp16 on a 6 GB RTX 2060.

## Method

- **Neuron:** one channel of an MLP's hidden layer, the input to
  `down_proj`. OLMo has 16 x 8192 = 131k of them; Qwen has 28 x 8960 = 251k.
- **Attribution:** for each item, `sum over tokens of (a - mu) * d score / d a`.
  This is a first-order estimate of how much pinning the neuron to its
  mean activation `mu` would change the score. On sampled items, ablating
  the top-50 neurons by attribution costs 0.5–2.2 log-prob, against about
  0.0 for 50 random neurons. The ranking is right; the magnitudes are
  overestimated.
- **Ablation:** chosen neurons are pinned to their mean activation, and
  held-out items are re-scored.

## Results

### 1. Task battery: 7 different activities, 300 real items each (`atlas/battery.py`, `atlas/tasks.py`)

The tasks:

- code: HumanEval and MBPP
- poetry: next line of a poem
- arithmetic
- English and German Wikipedia text
- short factual answers: Natural Questions
- MMLU, scored on the answer text

Each item is scored zero-shot as the mean log-probability of its real
continuation.

**Do items group by task when clustered on neurons alone?** (k-means,
AMI with the task: 1 = perfect, 0 = unrelated)

| | OLMo-2 1B | Qwen2.5-1.5B |
|---|---|---|
| AMI with task | 0.49 | **0.76** |
| overlap of different tasks' top-1% sets | 61–85% | **5–38%** |
| overlap of two halves of the same task (ceiling) | 88–91% | 70–90% |

**Removing each task's *specific* 1% of neurons** (top by importance for
the task minus mean importance for the others). The table shows the mean
change in held-out log-prob; more negative means more damage. Random 1%
sets cost −0.01 to −0.19.

| task whose neurons are removed | OLMo: own task | OLMo: other tasks (mean) | Qwen: own task | Qwen: other tasks (mean) |
|---|---|---|---|---|
| code | **−3.18** | −0.60 | **−2.37** | −0.08 |
| arithmetic | **−3.88** | −0.50 | **−3.34** | −0.60 |
| German | **−3.09** | −0.79 | **−3.84** | −0.31 |
| facts | **−2.12** | −0.40 | **−2.53** | −0.14 |
| poetry | **−1.02** | −0.36 | **−3.26** | −1.93 |
| English | −0.38 | −0.44 | −0.55 | −0.21 |
| MMLU (as text) | −0.58 | −0.68 | −0.51 | −0.21 |

Removing the *most important* neurons for a task hurts every task: they
are a shared core. Removing the *most specific* ones hurts mainly that
task. Code, arithmetic, German and short factual answers have such sets
in both models. Qwen's are sharper: its code set costs code −2.4 and
everything else −0.1.

English prose and MMLU have no specific set. English is the model's
default activity, and MMLU answers are factual English.

Arithmetic and facts share neurons in OLMo, plausibly because both
produce short exact answers.

Full tables: `results/battery_*.md`.

### 2. MMLU (OLMo, 12.5k questions, `atlas/attribute.py` and onward)

Clusters follow *kinds of work*, partly across subject lines (8 clusters,
`results/mmlu_clusters_olmo2-1b_k8.md`):

- **calculation:** elementary/high-school maths, college physics, *and professional accounting*
- **formal/technical:** abstract algebra, ML, econometrics, formal logic
- **long reading passages:** law, history readings, long medical cases
- **the moral-scenarios template**
- **confident recall:** 76% accuracy
- **two social-science/humanities groups**

AMI with subject is 0.23 and with prompt length 0.25, so length is as
strong a factor as topic.

Pruning (keeping only one cluster's neurons) was weak:

- Below about 40% of neurons kept, every set collapses to chance.
- Cluster sets beat the global set by at most 2–4 points.
- That test was run on the earlier, flawed clusters (see pitfall 4 below).

## Pitfalls found on the way (each one changed a result)

1. **Answer letter.** Single-order MMLU attributions clustered perfectly by
   the letter the model picked. Fixed by averaging over 4 cyclic
   rotations of the options.
2. **Unsorted batches.** These padded everything to the longest prompt (a
   ~10x slowdown). Fixed by sorting by length.
3. **Signed ranking for pruning.** Ranking by signed mean attribution
   removes heavily used neurons that oppose the answer, and random sets
   then beat the chosen ones. Fixed by ranking by mean |attr|.
4. **A few high-energy neurons.** About 10 neurons carry roughly 40% of
   every item's attribution, whatever the task. Without per-neuron
   scaling they dominate clustering: battery AMI was 0.01, and the MMLU
   clusters looked like "confidence only". Fixed with log|attr| z-scored
   per neuron.
5. **Attention-sink neurons.** In Qwen2.5, single layer 1–2 neurons fire
   about 1000x harder on the first token. Pinning them to an all-token
   mean broke the model (−6.5 on every task from one neuron), so any set
   containing one looked like it hurt all tasks. Fixed by skipping the
   first token in means, attribution and ablation. One neuron (layer 1,
   #5601) is still critical alone; it is screened out of every set.

## Caveats

- **Contamination.** About 19% of the MMLU questions checked (infini-gram,
  OLMo's training data) appear verbatim in training. Only 5,167 of 14,042
  were checked before the API blocked this machine. Known-seen questions
  are excluded. Battery items (Wikipedia, HumanEval, Gutenberg poetry) are
  very likely in training data; that matters less here, since the
  question is which neurons do the work, not how well.
- **Analysis choices.** For battery clustering, four feature scalings were
  tried on the same data and the best was kept, so the AMI figures are
  slightly optimistic (the other variants scored 0.49).
- **Unit of analysis.** Neurons are not the cleanest unit: features are
  spread across neurons. Sparse autoencoders or transcoders would be the
  next step for a cleaner unit.
- **Missing items.** 40 of the longest MMLU prompts did not fit in GPU
  memory and are missing.

## Running

```
uv sync
python -m atlas.battery items                      # once
ATLAS_MODEL=olmo2-1b python -m atlas.tasks run     # means, scores, attribution
ATLAS_MODEL=olmo2-1b python -m atlas.tasks ablate
ATLAS_MODEL=olmo2-1b python -m atlas.tasks report  # -> runs/battery.md
```

Models are listed in `atlas/config.py`. The MMLU pipeline is
`attribute means|answers|run`, then `features`, then
`cluster scan|fit K`, then `prune pair 1 2 abs`.
