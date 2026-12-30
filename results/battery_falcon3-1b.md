# Task battery: falcon3-1b

2100 items, 147456 MLP neurons

## How well the model does each task (all items)

| task | mean target log-prob | target tokens right |
|---|---|---|
| code | -0.96 | 76% |
| poetry | -4.40 | 25% |
| arithmetic | -1.17 | 66% |
| english | -2.45 | 48% |
| german | -2.62 | 49% |
| facts | -5.16 | 31% |
| mmlu | -3.57 | 36% |

## Overlap of each task's top 1% neurons (1474), share of neurons in common

Diagonal: two random halves of the same task's build items (noise ceiling).

| | code | poetry | arithmetic | english | german | facts | mmlu |
|---|---|---|---|---|---|---|---|
| code | 0.84 | 0.09 | 0.05 | 0.10 | 0.08 | 0.10 | 0.11 |
| poetry | 0.09 | 0.76 | 0.03 | 0.26 | 0.19 | 0.16 | 0.18 |
| arithmetic | 0.05 | 0.03 | 0.91 | 0.04 | 0.02 | 0.05 | 0.05 |
| english | 0.10 | 0.26 | 0.04 | 0.69 | 0.24 | 0.24 | 0.22 |
| german | 0.08 | 0.19 | 0.02 | 0.24 | 0.85 | 0.14 | 0.12 |
| facts | 0.10 | 0.16 | 0.05 | 0.24 | 0.14 | 0.80 | 0.31 |
| mmlu | 0.11 | 0.18 | 0.05 | 0.22 | 0.12 | 0.31 | 0.81 |

## Unsupervised clusters (k=7) vs task

AMI with task: **0.82** (1 = clusters are exactly the tasks, 0 = unrelated)

| cluster | code | poetry | arithmetic | english | german | facts | mmlu |
|---|---|---|---|---|---|---|---|
| 0 | 0 | 8 | 0 | 263 | 2 | 3 | 28 |
| 1 | 0 | 0 | 0 | 2 | 0 | 45 | 107 |
| 2 | 0 | 0 | 295 | 1 | 0 | 0 | 0 |
| 3 | 0 | 288 | 0 | 0 | 0 | 0 | 0 |
| 4 | 0 | 0 | 0 | 4 | 298 | 1 | 0 |
| 5 | 299 | 0 | 3 | 0 | 0 | 0 | 2 |
| 6 | 1 | 4 | 2 | 30 | 0 | 251 | 163 |

## Critical neurons (removal alone breaks the model; excluded from all ablation sets)

none

## Ablate each task's specific 0.25% of neurons: change in held-out log-prob

Rows: the task whose neurons were removed. Columns: the task scored. Mean change per item (more negative = more damage); random sets of the same size in the last row.

| removed \ scored | code | poetry | arithmetic | english | german | facts | mmlu | own vs others |
|---|---|---|---|---|---|---|---|---|
| code | -0.76 | +0.00 | -0.02 | -0.01 | -0.01 | +0.02 | +0.07 | -0.76 vs +0.01 |
| poetry | -0.01 | -0.79 | -0.00 | -0.02 | -0.02 | -0.06 | +0.00 | -0.79 vs -0.02 |
| arithmetic | -0.01 | -0.00 | -1.08 | -0.01 | -0.02 | +0.01 | -0.05 | -1.08 vs -0.01 |
| english | -0.01 | -0.04 | +0.02 | -0.08 | -0.05 | -0.08 | -0.07 | -0.08 vs -0.04 |
| german | -0.02 | -0.09 | +0.01 | -0.07 | -1.48 | -0.17 | -0.10 | -1.48 vs -0.07 |
| facts | -0.01 | -0.00 | -0.01 | -0.01 | -0.02 | +1.07 | +0.22 | +1.07 vs +0.03 |
| mmlu | +0.00 | -0.01 | -0.04 | +0.00 | -0.01 | +0.40 | -0.10 | -0.10 vs +0.06 |
| random | -0.00 | -0.01 | -0.02 | -0.00 | -0.01 | +0.04 | +0.00 | |

## Ablate each task's important 0.25% of neurons: change in held-out log-prob

Rows: the task whose neurons were removed. Columns: the task scored. Mean change per item (more negative = more damage); random sets of the same size in the last row.

| removed \ scored | code | poetry | arithmetic | english | german | facts | mmlu | own vs others |
|---|---|---|---|---|---|---|---|---|
| code | -0.78 | -0.02 | -0.05 | -0.05 | -0.22 | -0.01 | +0.00 | -0.78 vs -0.06 |
| poetry | -0.02 | -0.83 | +0.05 | -0.09 | -0.40 | -0.11 | -0.06 | -0.83 vs -0.10 |
| arithmetic | -0.01 | -0.02 | -1.03 | -0.02 | -0.09 | -0.05 | -0.10 | -1.03 vs -0.05 |
| english | -0.11 | -0.20 | -0.05 | -0.14 | -0.47 | -0.33 | -0.07 | -0.14 vs -0.20 |
| german | -0.03 | -0.13 | -0.01 | -0.11 | -1.50 | -0.22 | -0.11 | -1.50 vs -0.10 |
| facts | -0.04 | -0.04 | -0.07 | -0.07 | -0.39 | +1.04 | +0.23 | +1.04 vs -0.06 |
| mmlu | -0.02 | -0.07 | -0.08 | -0.03 | -0.36 | +0.56 | -0.13 | -0.13 vs -0.00 |
| random | -0.00 | -0.01 | -0.02 | -0.00 | -0.01 | +0.04 | +0.00 | |

## Ablate each task's specific 1.00% of neurons: change in held-out log-prob

Rows: the task whose neurons were removed. Columns: the task scored. Mean change per item (more negative = more damage); random sets of the same size in the last row.

| removed \ scored | code | poetry | arithmetic | english | german | facts | mmlu | own vs others |
|---|---|---|---|---|---|---|---|---|
| code | -1.88 | -0.02 | -0.11 | -0.05 | -0.06 | -0.01 | +0.08 | -1.88 vs -0.03 |
| poetry | -0.01 | -1.17 | +0.02 | -0.08 | -0.10 | -0.01 | -0.17 | -1.17 vs -0.06 |
| arithmetic | -0.14 | -0.03 | -2.72 | -0.09 | -0.10 | -0.33 | -0.16 | -2.72 vs -0.14 |
| english | -0.02 | -0.11 | +0.03 | -0.28 | -0.09 | -0.16 | -0.16 | -0.28 vs -0.08 |
| german | -0.06 | -0.26 | +0.01 | -0.17 | -2.85 | -0.39 | -0.17 | -2.85 vs -0.17 |
| facts | -0.02 | -0.05 | -0.06 | -0.06 | -0.08 | +0.27 | +0.12 | +0.27 vs -0.03 |
| mmlu | -0.04 | -0.09 | -0.06 | -0.00 | -0.02 | +0.31 | -0.23 | -0.23 vs +0.02 |
| random | -0.00 | -0.01 | -0.02 | -0.01 | -0.02 | +0.00 | -0.04 | |

## Ablate each task's important 1.00% of neurons: change in held-out log-prob

Rows: the task whose neurons were removed. Columns: the task scored. Mean change per item (more negative = more damage); random sets of the same size in the last row.

| removed \ scored | code | poetry | arithmetic | english | german | facts | mmlu | own vs others |
|---|---|---|---|---|---|---|---|---|
| code | -2.04 | -0.33 | -0.22 | -0.15 | -0.50 | +0.05 | +0.02 | -2.04 vs -0.19 |
| poetry | -0.16 | -1.57 | -0.00 | -0.27 | -0.90 | +0.16 | -0.20 | -1.57 vs -0.23 |
| arithmetic | -0.19 | -0.08 | -3.28 | -0.15 | -0.34 | -0.29 | -0.27 | -3.28 vs -0.22 |
| english | -0.25 | -0.48 | -0.14 | -0.50 | -1.21 | -0.89 | -0.16 | -0.50 vs -0.52 |
| german | -0.22 | -0.43 | -0.06 | -0.34 | -3.21 | -0.67 | -0.20 | -3.21 vs -0.32 |
| facts | -0.16 | -0.24 | -0.48 | -0.23 | -0.69 | -0.78 | -0.15 | -0.78 vs -0.32 |
| mmlu | -0.15 | -0.48 | -0.35 | -0.14 | -0.57 | -0.35 | -0.42 | -0.42 vs -0.34 |
| random | -0.00 | -0.01 | -0.02 | -0.01 | -0.02 | +0.00 | -0.04 | |

## Where each task's specific top 1% neurons sit (share per layer, 18 layers)

- code: 0.04 0.03 0.01 0.03 0.04 0.04 0.04 0.04 0.03 0.03 0.03 0.04 0.07 0.09 0.10 0.12 0.08 0.12
- poetry: 0.04 0.03 0.05 0.05 0.04 0.04 0.04 0.03 0.03 0.02 0.02 0.02 0.03 0.03 0.09 0.10 0.16 0.19
- arithmetic: 0.07 0.10 0.07 0.04 0.04 0.04 0.05 0.05 0.05 0.04 0.04 0.06 0.05 0.08 0.07 0.05 0.05 0.06
- english: 0.02 0.01 0.02 0.03 0.03 0.04 0.03 0.02 0.03 0.04 0.04 0.02 0.04 0.07 0.10 0.10 0.12 0.26
- german: 0.07 0.03 0.03 0.03 0.04 0.03 0.02 0.01 0.01 0.01 0.01 0.02 0.03 0.05 0.07 0.12 0.20 0.22
- facts: 0.03 0.04 0.04 0.05 0.05 0.06 0.04 0.05 0.07 0.05 0.05 0.07 0.07 0.08 0.08 0.06 0.05 0.06
- mmlu: 0.06 0.13 0.11 0.12 0.07 0.07 0.07 0.06 0.05 0.04 0.04 0.03 0.03 0.02 0.02 0.02 0.02 0.03
