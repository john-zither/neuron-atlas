# neuron-atlas

Do different parts of a language model handle different kinds of work?

For each test item, this project records which MLP neurons the model's
answer depends on. It then groups items by those neurons and checks the
groups by removing neurons and seeing what breaks.

Models: four base models from four families, run in fp16 on a 6 GB RTX 2060:
OLMo-2 1B (AI2), SmolLM2-1.7B (Hugging Face), Qwen2.5-1.5B (Alibaba) and
Falcon3-1B (TII). The MMLU part uses OLMo only.

## Summary

- **Yes, for activities that are different enough.** In all four model
  families, removing a task's most specific 1% of MLP neurons costs that
  task 1.9–3.9 log-prob, and the other tasks 0.03–0.8. This holds for
  code, arithmetic and German in every model.
- **Models from different families agree on which items are alike,**
  even within one task and after removing what wording and length
  explain. The groupings reflect the items, not one model's quirks.
- **The German neurons cause German.** Shifting the German-specific 1% of
  neurons makes all four models continue English text in German (59–91%
  of outputs); a random 1% given the same push does not (0–1%).
- **School subjects do not get their own neurons.** MMLU questions cluster
  by *how* they are handled (calculation, long passages, confidence), but
  those clusters run on shared machinery.
- **A task's neurons alone do not make a useful small model.** Without
  retraining, a dense model 3–5x smaller beats the pruned task experts.
  With 40M tokens of distillation, a 0.62B code expert reaches 3–4% pass@1
  on HumanEval/MBPP against 13–17% for the dense SmolLM2-360M.

![Removing each task's specific neurons](results/fig_ablation.png)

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

| | OLMo-2 1B | SmolLM2-1.7B | Qwen2.5-1.5B | Falcon3-1B |
|---|---|---|---|---|
| AMI with task | 0.49 | 0.74 | 0.76 | **0.82** |
| overlap of different tasks' top-1% sets | 61–85% | 9–48% | 5–38% | **2–31%** |
| overlap of two halves of the same task (ceiling) | 88–91% | 73–91% | 70–90% | 69–91% |

This alone is weak evidence: a sentence embedding of the item text
recovers the tasks just as well (AMI 0.83), so items of different tasks
are easy to tell apart. The ablations below are the real test.

**Removing each task's *specific* 1% of neurons** (top by importance for
the task minus mean importance for the others). Mean change in held-out
log-prob, own task vs the other six (mean); more negative means more
damage. Random 1% sets cost −0.01 to −0.23.

| task whose neurons are removed | OLMo | SmolLM2 | Qwen | Falcon3 |
|---|---|---|---|---|
| code | **−3.18** vs −0.60 | **−3.65** vs −0.75 | **−2.37** vs −0.08 | **−1.88** vs −0.03 |
| arithmetic | **−3.88** vs −0.50 | **−3.40** vs −0.40 | **−3.34** vs −0.60 | **−2.72** vs −0.14 |
| German | **−3.09** vs −0.79 | **−3.38** vs −0.49 | **−3.84** vs −0.31 | **−2.85** vs −0.17 |
| facts | **−2.12** vs −0.40 | **−3.77** vs −0.43 | **−2.53** vs −0.14 | +0.27 vs −0.03 |
| poetry | **−1.02** vs −0.36 | **−2.16** vs −0.33 | **−3.26** vs −1.93 | **−1.17** vs −0.06 |
| English | −0.38 vs −0.44 | −1.18 vs −0.69 | −0.55 vs −0.21 | −0.28 vs −0.08 |

Removing the *most important* neurons for a task hurts every task: they
are a shared core. Removing the *most specific* ones hurts mainly that
task. Code, arithmetic and German have such sets in all four models;
short factual answers in three. Falcon3 is the exception there, and it is
also by far the worst at the facts task (mean log-prob −5.2, against
−2.8 to −3.0 for the others): no skill, no specific neurons for it.

English prose and MMLU have no clear specific set in any model. English
is the models' default activity, and MMLU answers are factual English.

OLMo is the outlier, with heavily shared top sets. Arithmetic and facts
share neurons in OLMo, plausibly because both produce short exact answers.

Two models (SmolLM2, Qwen) each have one neuron in layer 1 whose removal
alone breaks everything (attention-sink machinery); a screen finds these
and excludes them from every set (pitfall 5).

**Do different families group items the same way?** (`atlas/xmodel.py`,
`results/xmodel_battery.md`). For every pair of models: the correlation
of item-to-item similarity in neuron space (RSA, Spearman).

- All item pairs: 0.54–0.70. A shuffled baseline gives 0.00.
- Within a single task, after partialling out text-embedding similarity
  and length difference: code 0.51, facts 0.56, MMLU 0.54, English 0.40,
  German 0.35, poetry 0.35, arithmetic 0.22.
- Each model's similarity correlates only 0.04–0.27 with the text
  embedding's.

So four models from different teams and different training data agree on
which items are alike, even inside one task, far more than either
agrees with the wording. The neuron groupings say something about the
items, not one model's quirks.

![Cross-model agreement within tasks](results/fig_agreement.png)

Full tables: `results/battery_*.md`. (AMI figures differ by up to 0.04
between `battery_*.md` and `xmodel_battery.md`: separate k-means runs.)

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

**But the MMLU clusters do not have their own neurons.** The battery's
test, run on all 8 clusters (`prune remove`, 150 held-out questions each):
remove a cluster's most specific 1% of neurons and score every cluster.
The measure is the change in log-prob of the full model's own answer.

| removed | own cluster | other clusters (mean) |
|---|---|---|
| each cluster's specific 1% (range over the 8) | −0.10 to −0.49 | −0.15 to −0.42 |
| globally most important 1% | | −0.39 |
| random 1% (3 sets) | | −0.01 to −0.03 |

Every set hurts in the same pattern: most on the clusters the model is
most confident on, which have the most to lose. The "specific" sets act
like the shared core. Only one cluster's set hurts its own cluster more
than the rest (−0.49 vs −0.24), and that cluster is hit about as hard by
every other set. Contrast the battery, where code's set costs code −2.4
and everything else −0.1.

Keep-only pruning on clusters 4 (calculation) and 7 (long passages), at
40, 60 and 80% kept, gives the same answer. The cluster sets share
89–97% of their neurons and never beat the global set (agreement with the
full model: 40–50% at 40% kept, 65–78% at 60%, 91–96% at 80%; random
sets of the same size: 21–48%).

So MMLU clusters reflect *how* a question is handled (confidence,
calculation, passage length) on shared machinery. Separable neuron sets
appear only between activities as different as code, arithmetic and
German.

### 3. Can a task's neurons alone make a useful small expert? (`tasks keeponly`, `tasks baseline`)

Keep only a task's most important MLP neurons, mean-ablate the rest, no
retraining. Held-out next-token accuracy on that task, SmolLM2-1.7B,
against the dense SmolLM2-360M and -135M (same tokenizer, so directly
comparable). Only the MLP is pruned, so even 10% kept is still ~0.6B
parameters.

| task | 1.7B full | 60% kept (~1.2B) | 40% (~1.0B) | 20% (~0.74B) | 10% (~0.62B) | dense 360M | dense 135M |
|---|---|---|---|---|---|---|---|
| code | 76% | 66% | 49% | 25% | 9% | **72%** | 67% |
| arithmetic | 70% | 70% | **67%** | 52% | 38% | 53% | 36% |
| German | 55% | 42% | 31% | 12% | 4% | **48%** | 40% |
| English | 53% | 39% | 29% | 10% | 3% | **49%** | 45% |
| facts | 45% | 28% | 16% | 10% | 5% | **37%** | 27% |

A dense model 3–5x smaller beats every pruned expert, except arithmetic,
where the 40% expert wins at almost 3x the size. Task-chosen sets beat
the globally important set by only a few points (Falcon3, the most
specialised model: 3–11 points for code, arithmetic and German at 20–40%
kept). This matches the pruning literature: at this scale, without
recovery training (distillation, typically billions of tokens), pruned
models lose to dense ones of equal size. Chaining such experts into an
ensemble would not pay off untrained.

![Pruned experts vs dense small models](results/fig_experts.png)

### 4. Does retraining rescue the pruned expert? (`atlas/distill.py`)

The literature says pruning works when followed by recovery training.
So the 10% code expert from section 3 (0.62B) was distilled from the
full SmolLM2-1.7B on 40M tokens of GitHub Python (codeparrot; files
sharing a rare 8-word sequence with any test problem removed). The dense
SmolLM2-360M and a same-size student built from the *globally* important
neurons got the same teacher, tokens and recipe. Only MLP weights and
norms were trained (6 GB GPU).

Measured on problems never trained on: pass@1 (greedy, run against the
problems' unit tests) on HumanEval (164) and MBPP (500), and
next-token loss on held-out GitHub files.

| model | params | HumanEval | MBPP | held-out loss |
|---|---|---|---|---|
| teacher, SmolLM2-1.7B | 1.71B | 23.2% | 29.0% | 1.25 |
| dense SmolLM2-360M | 0.36B | 13.4% | 17.0% | 1.44 |
| dense 360M, distilled | 0.36B | 11.6% | 16.6% | 1.37 |
| code-neuron expert, distilled | 0.62B | 3.0% | 3.8% | 1.75 |
| global-neuron student, distilled | 0.62B | 3.7% | 0.6% | 1.74 |
| either student before training | 0.62B | 0% | 0% | 8.3–9.0 |

Distillation takes the expert from broken to writing plausible code
(code next-token accuracy 9% to 64%), but it stays far behind the dense
360M, which is 40% smaller. After training, the code-chosen and
globally-chosen students end at the same loss (1.75 vs 1.74): which
neurons were kept stops mattering once the rest of the MLP is retrained.
The 360M barely moves; 40M tokens is a rounding error next to its
pretraining (4T tokens).

So at this scale and budget, a task expert carved out of a bigger model
does not beat a small model trained from scratch. Published successes
(Sheared-LLaMA, Minitron) use billions of tokens and prune attention
heads and layers too, not only MLP neurons.

Two evaluation pitfalls on the way: MBPP prompts need the docstring
indented like the solution (with a fixed 4 spaces, half the reference
solutions failed their own tests); and prompts must not end in a bare
newline. Every training file ends with a newline and then an
end-of-file token, so the distilled student read a trailing newline as
end of file and emitted nothing (0/664 until fixed; the prompt is
stripped, as in bigcode-evaluation-harness, for every model).

### 5. Do the German neurons *cause* German? Steering (`atlas/steer.py`)

Ablation shows a set is needed for a task. Steering tests the other
direction: while a model continues an English Wikipedia passage, shift
only the German-specific 1% of neurons by `alpha` times their average
German-minus-English activation (alpha = 1 is exactly the average gap).
Prompts are held-out items, never used to choose the neurons. German is
detected by langdetect, a separate statistical detector.

The control shifts a random 1% of neurons, either by their own
German-minus-English gap (a much smaller push) or rescaled to the same
total push as the German set.

![Steering toward German](results/fig_steer.png)

| model | German output at alpha 1, German set | same push, random set | distinct word pairs (unsteered → steered) |
|---|---|---|---|
| OLMo-2 1B | 59% | 1% | 0.87 → 0.67 |
| SmolLM2-1.7B | 90% | 0% | 0.91 → 0.74 |
| Qwen2.5-1.5B | 91% | 0% | 0.86 → 0.86 |
| Falcon3-1B | 84% | 0% | 0.87 → 0.74 |

In all four families, shifting 1% of the MLP neurons switches the
output language, and a random set given the same push does not. The
quality varies. Qwen writes fluent German that stays on topic:

> …disagree about what the principle of dictates when one is faced with
> war and **Selbstschutz. In der Regel wird davon ausgegangen, dass das
> Prinzip aufgrund seiner kulturellen Bedeutung für das Leben in einer
> friedlichen Gesellschaft…**

SmolLM2 and Falcon3 write German-like text with invented words; OLMo,
the model with the least separated neuron sets, is weakest. Stronger
pushes (alpha 2–4) make every model loop. A judge model from another
family scores steered German lower than natural German (log-prob per
character −0.82 to −1.11, against −0.46 to −0.59 for the models' own
German continuing a German prompt; part of the gap is the switch of
language mid-passage), so this is German, but not good German.

Two directions did not work as tests:

- **German to English** works with the German set at alpha 1 (91–99%),
  but in Qwen and Falcon3 a random set with the same push does it too:
  disrupting German lets the default language, English, take over.
- **English to code** fails everywhere (0–5% of lines parse as Python).
  Models given the code neurons' push write blank lines, not code. The
  code set is needed *to process* code (section 1), but pushing it does
  not make a model start writing code mid-sentence.

Full tables: `results/steer.md`; numbers and examples:
`results/steer_summary.json`.


None of the headline findings are new on their own; the combination
(per-item attribution, then clustering, then removal tests, across four
families on one consumer GPU) is the contribution here.

- **Task- and domain-specific neurons.** Language-specific neurons in
  multilingual LLMs (Tang et al. 2024, *Language-Specific Neurons*);
  skill neurons in prompt-tuned models (Wang et al. 2022); knowledge
  neurons for facts (Dai et al. 2022). The German results here match the
  language-neuron work, which also showed that activating language
  neurons changes the output language; section 5 reproduces that with
  a different neuron selection and a same-norm random control.
- **Steering.** Activation addition (Turner et al. 2023) and
  representation engineering (Zou et al. 2023) steer with
  difference-of-means directions over the whole residual stream; here
  the direction is restricted to 1% of MLP neurons.
- **Modularity in dense models.** MoEfication (Zhang et al. 2022) splits
  dense FFNs into experts by co-activation; Deja Vu (Liu et al. 2023)
  shows input-dependent sparsity that grows with model size. Both found
  this easiest in ReLU models; these models use SwiGLU, whose neurons are
  rarely fully off.
- **Attribution and ablation.** Attribution patching (Nanda 2023; Syed et
  al. 2023) is the gradient-times-activation estimate used here; mean
  ablation follows the causal-scrubbing and circuit literature. Features
  are spread across neurons (superposition, Elhage et al. 2022), so sparse
  autoencoders or transcoders would give a cleaner unit.
- **Cross-model similarity.** RSA (Kriegeskorte et al. 2008) and CKA
  (Kornblith et al. 2019); the Platonic Representation Hypothesis (Huh et
  al. 2024) argues representations converge across models. The
  cross-family agreement here is a small, neuron-level instance.
- **Pruning.** SparseGPT (Frantar & Alistarh 2023) and Wanda (Sun et al.
  2023) prune large models with little loss and no retraining; small
  models degrade much faster. LLM-Pruner (Ma et al. 2023), Sheared-LLaMA
  (Xia et al. 2023) and Minitron (Muralidharan et al. 2024) show that
  structured pruning works when followed by recovery training or
  distillation, which matches section 3.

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
- **Surface features.** Tasks differ in wording, so task-level clustering
  is easy (a text embedding does it too). The ablation and the controlled
  within-task agreement are the evidence; only length and a MiniLM
  embedding were controlled for.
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
`cluster scan|fit K`, then `prune pair 1 2 abs` and `prune remove`.
Cross-model battery comparison: `python -m atlas.xmodel`.
Figures from the files in `results/` (no GPU): `python -m atlas.figures`.
Distillation: `python -m atlas.distill data|teacher|train NAME|eval NAME`
(see the module docstring). Steering: `ATLAS_MODEL=<m> python -m atlas.steer run`
per model, then `steer judge`, `steer report`, `steer summary`.
Task experts: `ATLAS_MODEL=smollm2-1.7b python -m atlas.tasks keeponly`,
and `tasks baseline` for the dense comparison models.

Hardware: everything ran on one 6 GB RTX 2060 in fp16. A full battery
pass (means, attribution, ablation) takes a few hours per model.

## Credits

Built by John Theurer together with Claude (Anthropic) in Claude Code:
the experiments were designed and steered in conversation, and Claude
wrote most of the code and made the commits, which carry a
`Co-Authored-By: Claude` line. MIT licensed (`LICENSE`).
