# Task battery: qwen2.5-1.5b

2100 items, 250880 MLP neurons

## How well the model does each task (all items)

| task | mean target log-prob | target tokens right |
|---|---|---|
| code | -0.94 | 78% |
| poetry | -4.10 | 26% |
| arithmetic | -0.49 | 93% |
| english | -2.19 | 52% |
| german | -2.22 | 54% |
| facts | -2.80 | 45% |
| mmlu | -2.97 | 40% |

## Overlap of each task's top 1% neurons (2508), share of neurons in common

Diagonal: two random halves of the same task's build items (noise ceiling).

| | code | poetry | arithmetic | english | german | facts | mmlu |
|---|---|---|---|---|---|---|---|
| code | 0.80 | 0.14 | 0.09 | 0.16 | 0.09 | 0.13 | 0.15 |
| poetry | 0.14 | 0.77 | 0.07 | 0.26 | 0.15 | 0.15 | 0.16 |
| arithmetic | 0.09 | 0.07 | 0.90 | 0.11 | 0.05 | 0.12 | 0.11 |
| english | 0.16 | 0.26 | 0.11 | 0.70 | 0.21 | 0.28 | 0.21 |
| german | 0.09 | 0.15 | 0.05 | 0.21 | 0.84 | 0.14 | 0.09 |
| facts | 0.13 | 0.15 | 0.12 | 0.28 | 0.14 | 0.77 | 0.37 |
| mmlu | 0.15 | 0.16 | 0.11 | 0.21 | 0.09 | 0.37 | 0.85 |

## Unsupervised clusters (k=7) vs task

AMI with task: **0.76** (1 = clusters are exactly the tasks, 0 = unrelated)

| cluster | code | poetry | arithmetic | english | german | facts | mmlu |
|---|---|---|---|---|---|---|---|
| 0 | 5 | 29 | 5 | 33 | 3 | 256 | 234 |
| 1 | 0 | 9 | 1 | 260 | 4 | 43 | 65 |
| 2 | 0 | 0 | 0 | 5 | 293 | 1 | 0 |
| 3 | 0 | 0 | 185 | 0 | 0 | 0 | 1 |
| 4 | 0 | 262 | 0 | 2 | 0 | 0 | 0 |
| 5 | 0 | 0 | 109 | 0 | 0 | 0 | 0 |
| 6 | 295 | 0 | 0 | 0 | 0 | 0 | 0 |

## Critical neurons (removal alone breaks the model; excluded from all ablation sets)

layer 1 #5601

## Ablate each task's specific 0.25% of neurons: change in held-out log-prob

Rows: the task whose neurons were removed. Columns: the task scored. Mean change per item (more negative = more damage); random sets of the same size in the last row.

| removed \ scored | code | poetry | arithmetic | english | german | facts | mmlu | own vs others |
|---|---|---|---|---|---|---|---|---|
| code | -1.19 | -0.03 | +0.03 | -0.04 | -0.03 | -0.03 | -0.01 | -1.19 vs -0.02 |
| poetry | -0.33 | -2.80 | -0.06 | -3.46 | -2.02 | -2.82 | -1.91 | -2.80 vs -1.77 |
| arithmetic | -2.10 | -1.10 | -2.90 | -1.76 | -0.88 | -1.76 | -2.46 | -2.90 vs -1.68 |
| english | -0.02 | -0.15 | +0.02 | -0.30 | -0.11 | -0.12 | -0.34 | -0.30 vs -0.12 |
| german | -0.02 | -0.09 | -0.01 | -0.08 | -2.23 | -0.09 | -0.06 | -2.23 vs -0.06 |
| facts | -0.01 | -0.02 | -0.07 | -0.04 | -0.07 | -1.13 | +0.10 | -1.13 vs -0.02 |
| mmlu | -0.00 | -0.10 | +0.00 | -0.05 | -0.01 | -0.60 | -0.32 | -0.32 vs -0.13 |
| random | -0.01 | +0.00 | -0.01 | -0.01 | -0.01 | -0.04 | -0.00 | |

## Ablate each task's important 0.25% of neurons: change in held-out log-prob

Rows: the task whose neurons were removed. Columns: the task scored. Mean change per item (more negative = more damage); random sets of the same size in the last row.

| removed \ scored | code | poetry | arithmetic | english | german | facts | mmlu | own vs others |
|---|---|---|---|---|---|---|---|---|
| code | -7.64 | -3.50 | -2.52 | -5.34 | -5.39 | -5.28 | -5.49 | -7.64 vs -4.59 |
| poetry | -6.04 | -3.63 | -1.89 | -5.08 | -4.46 | -4.56 | -5.24 | -3.63 vs -4.54 |
| arithmetic | -2.32 | -1.31 | -2.76 | -2.18 | -2.04 | -2.92 | -3.08 | -2.76 vs -2.31 |
| english | -1.58 | -1.54 | -0.74 | -2.18 | -2.17 | -2.12 | -2.95 | -2.18 vs -1.85 |
| german | -8.39 | -5.59 | -6.30 | -7.77 | -8.20 | -7.57 | -7.51 | -8.20 vs -7.19 |
| facts | -5.93 | -3.13 | -2.03 | -5.01 | -4.38 | -4.72 | -5.13 | -4.72 vs -4.27 |
| mmlu | -7.73 | -5.10 | -5.65 | -7.02 | -7.72 | -7.05 | -6.86 | -6.86 vs -6.71 |
| random | -0.01 | +0.00 | -0.01 | -0.01 | -0.01 | -0.04 | -0.00 | |

## Ablate each task's specific 1.00% of neurons: change in held-out log-prob

Rows: the task whose neurons were removed. Columns: the task scored. Mean change per item (more negative = more damage); random sets of the same size in the last row.

| removed \ scored | code | poetry | arithmetic | english | german | facts | mmlu | own vs others |
|---|---|---|---|---|---|---|---|---|
| code | -2.37 | -0.22 | +0.04 | -0.07 | -0.07 | -0.09 | -0.04 | -2.37 vs -0.08 |
| poetry | -0.38 | -3.26 | -0.03 | -3.77 | -2.21 | -3.06 | -2.16 | -3.26 vs -1.93 |
| arithmetic | -0.53 | -0.33 | -3.34 | -0.62 | -0.49 | -0.87 | -0.76 | -3.34 vs -0.60 |
| english | -0.04 | -0.26 | +0.03 | -0.55 | -0.21 | -0.36 | -0.44 | -0.55 vs -0.21 |
| german | -0.06 | -0.43 | +0.01 | -0.50 | -3.84 | -0.65 | -0.22 | -3.84 vs -0.31 |
| facts | -0.02 | -0.09 | -0.05 | -0.15 | -0.38 | -2.53 | -0.16 | -2.53 vs -0.14 |
| mmlu | -0.03 | -0.20 | +0.01 | -0.12 | -0.05 | -0.85 | -0.51 | -0.51 vs -0.21 |
| random | -0.01 | -0.04 | -0.02 | -0.04 | -0.05 | -0.09 | -0.02 | |

## Ablate each task's important 1.00% of neurons: change in held-out log-prob

Rows: the task whose neurons were removed. Columns: the task scored. Mean change per item (more negative = more damage); random sets of the same size in the last row.

| removed \ scored | code | poetry | arithmetic | english | german | facts | mmlu | own vs others |
|---|---|---|---|---|---|---|---|---|
| code | -5.38 | -2.28 | -2.13 | -2.96 | -2.86 | -4.21 | -3.75 | -5.38 vs -3.03 |
| poetry | -1.87 | -2.58 | -0.76 | -2.47 | -2.56 | -2.44 | -3.01 | -2.58 vs -2.19 |
| arithmetic | -2.09 | -1.04 | -2.76 | -1.77 | -1.98 | -2.21 | -2.38 | -2.76 vs -1.91 |
| english | -3.01 | -2.08 | -1.49 | -2.85 | -2.82 | -3.41 | -4.06 | -2.85 vs -2.81 |
| german | -6.43 | -3.68 | -1.85 | -5.39 | -6.39 | -5.40 | -5.74 | -6.39 vs -4.75 |
| facts | -4.05 | -2.83 | -1.87 | -3.61 | -3.49 | -5.87 | -4.54 | -5.87 vs -3.40 |
| mmlu | -1.93 | -1.77 | -0.92 | -2.28 | -2.23 | -3.97 | -3.55 | -3.55 vs -2.18 |
| random | -0.01 | -0.04 | -0.02 | -0.04 | -0.05 | -0.09 | -0.02 | |

## Where each task's specific top 1% neurons sit (share per layer, 28 layers)

- code: 0.03 0.04 0.03 0.04 0.04 0.03 0.03 0.03 0.03 0.03 0.04 0.03 0.02 0.02 0.02 0.02 0.03 0.03 0.03 0.04 0.05 0.06 0.05 0.03 0.03 0.03 0.04 0.11
- poetry: 0.02 0.03 0.04 0.07 0.06 0.05 0.05 0.03 0.02 0.02 0.02 0.03 0.02 0.01 0.01 0.01 0.02 0.04 0.04 0.03 0.02 0.03 0.03 0.03 0.03 0.05 0.07 0.11
- arithmetic: 0.04 0.05 0.04 0.03 0.04 0.02 0.04 0.04 0.04 0.03 0.05 0.04 0.04 0.02 0.03 0.03 0.03 0.03 0.04 0.04 0.04 0.04 0.05 0.04 0.03 0.03 0.02 0.04
- english: 0.01 0.01 0.02 0.02 0.02 0.04 0.04 0.04 0.04 0.04 0.04 0.04 0.03 0.01 0.02 0.03 0.02 0.02 0.02 0.04 0.02 0.03 0.04 0.04 0.03 0.03 0.05 0.20
- german: 0.03 0.03 0.04 0.04 0.02 0.02 0.02 0.01 0.01 0.00 0.01 0.01 0.00 0.00 0.00 0.00 0.00 0.01 0.01 0.03 0.02 0.04 0.05 0.05 0.05 0.12 0.20 0.19
- facts: 0.02 0.04 0.03 0.03 0.03 0.04 0.03 0.03 0.03 0.04 0.04 0.04 0.03 0.03 0.04 0.03 0.05 0.04 0.03 0.04 0.03 0.04 0.06 0.06 0.03 0.02 0.01 0.03
- mmlu: 0.08 0.07 0.07 0.04 0.05 0.04 0.05 0.06 0.07 0.06 0.06 0.05 0.06 0.04 0.04 0.02 0.03 0.03 0.01 0.01 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.03
