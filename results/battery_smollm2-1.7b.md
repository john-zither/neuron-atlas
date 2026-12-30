# Task battery: smollm2-1.7b

2100 items, 196608 MLP neurons

## How well the model does each task (all items)

| task | mean target log-prob | target tokens right |
|---|---|---|
| code | -0.92 | 78% |
| poetry | -3.28 | 38% |
| arithmetic | -1.09 | 71% |
| english | -2.05 | 54% |
| german | -2.07 | 56% |
| facts | -2.89 | 45% |
| mmlu | -2.88 | 43% |

## Overlap of each task's top 1% neurons (1966), share of neurons in common

Diagonal: two random halves of the same task's build items (noise ceiling).

| | code | poetry | arithmetic | english | german | facts | mmlu |
|---|---|---|---|---|---|---|---|
| code | 0.84 | 0.22 | 0.15 | 0.26 | 0.18 | 0.23 | 0.26 |
| poetry | 0.22 | 0.79 | 0.12 | 0.37 | 0.26 | 0.29 | 0.31 |
| arithmetic | 0.15 | 0.12 | 0.91 | 0.17 | 0.09 | 0.19 | 0.17 |
| english | 0.26 | 0.37 | 0.17 | 0.73 | 0.28 | 0.37 | 0.39 |
| german | 0.18 | 0.26 | 0.09 | 0.28 | 0.85 | 0.21 | 0.21 |
| facts | 0.23 | 0.29 | 0.19 | 0.37 | 0.21 | 0.79 | 0.48 |
| mmlu | 0.26 | 0.31 | 0.17 | 0.39 | 0.21 | 0.48 | 0.78 |

## Unsupervised clusters (k=7) vs task

AMI with task: **0.74** (1 = clusters are exactly the tasks, 0 = unrelated)

| cluster | code | poetry | arithmetic | english | german | facts | mmlu |
|---|---|---|---|---|---|---|---|
| 0 | 0 | 26 | 0 | 268 | 6 | 25 | 70 |
| 1 | 0 | 235 | 0 | 1 | 0 | 0 | 0 |
| 2 | 0 | 1 | 0 | 3 | 293 | 0 | 0 |
| 3 | 1 | 0 | 293 | 0 | 0 | 0 | 6 |
| 4 | 0 | 0 | 0 | 5 | 0 | 80 | 83 |
| 5 | 0 | 38 | 0 | 23 | 1 | 195 | 135 |
| 6 | 299 | 0 | 7 | 0 | 0 | 0 | 6 |

## Critical neurons (removal alone breaks the model; excluded from all ablation sets)

layer 1 #4987

## Ablate each task's specific 0.25% of neurons: change in held-out log-prob

Rows: the task whose neurons were removed. Columns: the task scored. Mean change per item (more negative = more damage); random sets of the same size in the last row.

| removed \ scored | code | poetry | arithmetic | english | german | facts | mmlu | own vs others |
|---|---|---|---|---|---|---|---|---|
| code | -1.29 | -0.18 | -0.06 | -0.11 | -0.10 | -0.17 | -0.09 | -1.29 vs -0.12 |
| poetry | -0.05 | -1.27 | -0.02 | -0.20 | -0.15 | -0.10 | -0.13 | -1.27 vs -0.11 |
| arithmetic | -0.16 | -0.09 | -2.12 | -0.10 | -0.05 | -0.21 | -0.21 | -2.12 vs -0.14 |
| english | -0.13 | -0.60 | +0.08 | -0.79 | -0.39 | -0.91 | -0.85 | -0.79 vs -0.47 |
| german | -0.06 | -0.40 | -0.09 | -0.19 | -1.78 | -0.40 | -0.18 | -1.78 vs -0.22 |
| facts | -0.09 | -0.26 | -0.06 | -0.21 | -0.13 | -1.93 | -0.13 | -1.93 vs -0.15 |
| mmlu | -0.09 | -0.45 | -0.04 | -0.35 | -0.24 | -1.36 | -0.81 | -0.81 vs -0.42 |
| random | -0.01 | -0.01 | +0.00 | -0.01 | -0.01 | -0.01 | +0.00 | |

## Ablate each task's important 0.25% of neurons: change in held-out log-prob

Rows: the task whose neurons were removed. Columns: the task scored. Mean change per item (more negative = more damage); random sets of the same size in the last row.

| removed \ scored | code | poetry | arithmetic | english | german | facts | mmlu | own vs others |
|---|---|---|---|---|---|---|---|---|
| code | -1.74 | -1.11 | -2.11 | -0.86 | -0.77 | -1.68 | -0.98 | -1.74 vs -1.25 |
| poetry | -0.49 | -2.05 | -0.55 | -0.98 | -1.03 | -1.72 | -1.06 | -2.05 vs -0.97 |
| arithmetic | -0.33 | -0.31 | -2.96 | -0.25 | -0.31 | -0.61 | -0.57 | -2.96 vs -0.40 |
| english | -0.45 | -1.77 | -3.54 | -1.42 | -1.34 | -2.57 | -1.46 | -1.42 vs -1.85 |
| german | -0.48 | -1.66 | -1.83 | -1.05 | -2.40 | -2.19 | -1.37 | -2.40 vs -1.43 |
| facts | -0.39 | -1.40 | -0.81 | -1.09 | -1.08 | -4.20 | -1.70 | -4.20 vs -1.08 |
| mmlu | -0.40 | -1.63 | -0.50 | -0.98 | -1.01 | -3.55 | -1.85 | -1.85 vs -1.35 |
| random | -0.01 | -0.01 | +0.00 | -0.01 | -0.01 | -0.01 | +0.00 | |

## Ablate each task's specific 1.00% of neurons: change in held-out log-prob

Rows: the task whose neurons were removed. Columns: the task scored. Mean change per item (more negative = more damage); random sets of the same size in the last row.

| removed \ scored | code | poetry | arithmetic | english | german | facts | mmlu | own vs others |
|---|---|---|---|---|---|---|---|---|
| code | -3.65 | -0.67 | -1.37 | -0.36 | -0.31 | -0.96 | -0.82 | -3.65 vs -0.75 |
| poetry | -0.20 | -2.16 | -0.01 | -0.51 | -0.35 | -0.42 | -0.46 | -2.16 vs -0.33 |
| arithmetic | -0.59 | -0.27 | -3.40 | -0.23 | -0.16 | -0.80 | -0.33 | -3.40 vs -0.40 |
| english | -0.18 | -0.97 | +0.06 | -1.18 | -0.62 | -1.31 | -1.13 | -1.18 vs -0.69 |
| german | -0.18 | -0.88 | -0.19 | -0.44 | -3.38 | -0.86 | -0.42 | -3.38 vs -0.49 |
| facts | -0.13 | -0.76 | -0.19 | -0.45 | -0.33 | -3.77 | -0.72 | -3.77 vs -0.43 |
| mmlu | -0.20 | -0.90 | -0.02 | -0.61 | -0.44 | -2.42 | -1.95 | -1.95 vs -0.76 |
| random | -0.02 | -0.06 | -0.17 | -0.04 | -0.05 | -0.10 | -0.04 | |

## Ablate each task's important 1.00% of neurons: change in held-out log-prob

Rows: the task whose neurons were removed. Columns: the task scored. Mean change per item (more negative = more damage); random sets of the same size in the last row.

| removed \ scored | code | poetry | arithmetic | english | german | facts | mmlu | own vs others |
|---|---|---|---|---|---|---|---|---|
| code | -4.83 | -2.16 | -1.41 | -1.42 | -1.56 | -3.34 | -1.67 | -4.83 vs -1.93 |
| poetry | -1.35 | -4.27 | -3.01 | -3.15 | -2.85 | -4.49 | -3.13 | -4.27 vs -3.00 |
| arithmetic | -0.86 | -0.91 | -3.91 | -0.77 | -0.79 | -1.85 | -0.80 | -3.91 vs -1.00 |
| english | -2.05 | -3.55 | -5.01 | -3.60 | -3.41 | -6.02 | -3.54 | -3.60 vs -3.93 |
| german | -0.84 | -2.35 | -2.64 | -1.59 | -4.65 | -2.83 | -1.91 | -4.65 vs -2.03 |
| facts | -1.54 | -3.90 | -4.22 | -3.26 | -2.93 | -5.80 | -4.49 | -5.80 vs -3.39 |
| mmlu | -1.38 | -4.14 | -3.50 | -3.44 | -2.43 | -5.59 | -5.73 | -5.73 vs -3.42 |
| random | -0.02 | -0.06 | -0.17 | -0.04 | -0.05 | -0.10 | -0.04 | |

## Where each task's specific top 1% neurons sit (share per layer, 24 layers)

- code: 0.03 0.02 0.02 0.02 0.02 0.02 0.02 0.02 0.03 0.03 0.03 0.03 0.04 0.04 0.05 0.06 0.07 0.06 0.07 0.05 0.03 0.03 0.05 0.17
- poetry: 0.04 0.04 0.06 0.05 0.04 0.03 0.02 0.01 0.02 0.02 0.02 0.02 0.02 0.02 0.03 0.04 0.04 0.05 0.05 0.06 0.06 0.06 0.06 0.14
- arithmetic: 0.04 0.03 0.03 0.02 0.02 0.03 0.03 0.03 0.05 0.05 0.06 0.04 0.04 0.07 0.07 0.07 0.07 0.06 0.04 0.03 0.02 0.02 0.03 0.04
- english: 0.02 0.01 0.01 0.01 0.01 0.00 0.01 0.01 0.02 0.02 0.03 0.03 0.02 0.02 0.02 0.03 0.03 0.06 0.08 0.10 0.07 0.03 0.07 0.28
- german: 0.03 0.02 0.02 0.03 0.02 0.01 0.01 0.01 0.02 0.01 0.01 0.01 0.00 0.01 0.01 0.02 0.04 0.05 0.06 0.07 0.11 0.10 0.14 0.20
- facts: 0.07 0.06 0.05 0.04 0.03 0.02 0.05 0.05 0.04 0.05 0.04 0.04 0.03 0.03 0.03 0.03 0.04 0.05 0.05 0.06 0.03 0.02 0.03 0.06
- mmlu: 0.06 0.04 0.04 0.04 0.03 0.03 0.05 0.04 0.05 0.04 0.04 0.05 0.06 0.05 0.06 0.04 0.03 0.02 0.02 0.02 0.01 0.01 0.02 0.15
