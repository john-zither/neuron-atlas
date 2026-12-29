# Task battery: olmo2-1b

2100 items, 131072 MLP neurons

## How well the model does each task (all items)

| task | mean target log-prob | target tokens right |
|---|---|---|
| code | -1.52 | 67% |
| poetry | -3.82 | 31% |
| arithmetic | -2.62 | 51% |
| english | -2.28 | 51% |
| german | -2.66 | 48% |
| facts | -2.95 | 45% |
| mmlu | -3.07 | 40% |

## Overlap of each task's top 1% neurons (1310), share of neurons in common

Diagonal: two random halves of the same task's build items (noise ceiling).

| | code | poetry | arithmetic | english | german | facts | mmlu |
|---|---|---|---|---|---|---|---|
| code | 0.88 | 0.74 | 0.61 | 0.75 | 0.76 | 0.73 | 0.72 |
| poetry | 0.74 | 0.89 | 0.65 | 0.82 | 0.79 | 0.79 | 0.78 |
| arithmetic | 0.61 | 0.65 | 0.91 | 0.68 | 0.63 | 0.67 | 0.67 |
| english | 0.75 | 0.82 | 0.68 | 0.89 | 0.83 | 0.85 | 0.83 |
| german | 0.76 | 0.79 | 0.63 | 0.83 | 0.91 | 0.82 | 0.75 |
| facts | 0.73 | 0.79 | 0.67 | 0.85 | 0.82 | 0.88 | 0.82 |
| mmlu | 0.72 | 0.78 | 0.67 | 0.83 | 0.75 | 0.82 | 0.88 |

## Unsupervised clusters (k=7) vs task

AMI with task: **0.49** (1 = clusters are exactly the tasks, 0 = unrelated)

| cluster | code | poetry | arithmetic | english | german | facts | mmlu |
|---|---|---|---|---|---|---|---|
| 0 | 2 | 27 | 0 | 23 | 0 | 92 | 106 |
| 1 | 218 | 93 | 1 | 257 | 298 | 25 | 90 |
| 2 | 0 | 4 | 0 | 20 | 1 | 24 | 57 |
| 3 | 0 | 149 | 0 | 0 | 0 | 0 | 0 |
| 4 | 0 | 0 | 298 | 0 | 0 | 0 | 0 |
| 5 | 64 | 0 | 0 | 0 | 0 | 1 | 5 |
| 6 | 16 | 27 | 1 | 0 | 1 | 158 | 42 |

## Critical neurons (removal alone breaks the model; excluded from all ablation sets)

none

## Ablate each task's specific 0.25% of neurons: change in held-out log-prob

Rows: the task whose neurons were removed. Columns: the task scored. Mean change per item (more negative = more damage); random sets of the same size in the last row.

| removed \ scored | code | poetry | arithmetic | english | german | facts | mmlu | own vs others |
|---|---|---|---|---|---|---|---|---|
| code | -1.69 | -0.15 | -0.50 | -0.20 | -0.38 | -0.56 | -0.21 | -1.69 vs -0.33 |
| poetry | -0.11 | -0.78 | -0.59 | -0.18 | -0.40 | -0.38 | -0.16 | -0.78 vs -0.30 |
| arithmetic | -0.27 | -0.21 | -2.59 | -0.12 | -0.36 | -0.51 | -0.21 | -2.59 vs -0.28 |
| english | -0.24 | -0.35 | -0.49 | -0.21 | -0.37 | -0.37 | -0.22 | -0.21 vs -0.34 |
| german | -0.21 | -0.57 | -0.56 | -0.31 | -1.88 | -1.01 | -0.36 | -1.88 vs -0.50 |
| facts | -0.19 | -0.31 | -0.48 | -0.14 | -0.43 | -1.03 | -0.36 | -1.03 vs -0.32 |
| mmlu | -0.16 | -0.35 | -0.59 | -0.16 | -0.35 | -1.40 | -0.53 | -0.53 vs -0.50 |
| random | -0.04 | -0.04 | +0.04 | -0.03 | -0.04 | -0.04 | -0.11 | |

## Ablate each task's important 0.25% of neurons: change in held-out log-prob

Rows: the task whose neurons were removed. Columns: the task scored. Mean change per item (more negative = more damage); random sets of the same size in the last row.

| removed \ scored | code | poetry | arithmetic | english | german | facts | mmlu | own vs others |
|---|---|---|---|---|---|---|---|---|
| code | -1.02 | -0.31 | -1.31 | -0.32 | -1.10 | -0.82 | -0.20 | -1.02 vs -0.68 |
| poetry | -0.26 | -0.82 | -0.83 | -0.32 | -1.08 | -0.89 | -0.36 | -0.82 vs -0.62 |
| arithmetic | -0.36 | -0.39 | -2.87 | -0.28 | -0.98 | -0.79 | -0.31 | -2.87 vs -0.52 |
| english | -0.34 | -0.44 | -0.77 | -0.29 | -1.05 | -0.84 | -0.35 | -0.29 vs -0.63 |
| german | -0.29 | -0.52 | -1.47 | -0.38 | -1.38 | -1.18 | -0.39 | -1.38 vs -0.71 |
| facts | -0.36 | -0.45 | -1.54 | -0.30 | -1.06 | -1.24 | -0.37 | -1.24 vs -0.68 |
| mmlu | -0.34 | -0.48 | -1.06 | -0.31 | -1.12 | -1.24 | -0.49 | -0.49 vs -0.76 |
| random | -0.04 | -0.04 | +0.04 | -0.03 | -0.04 | -0.04 | -0.11 | |

## Ablate each task's specific 1.00% of neurons: change in held-out log-prob

Rows: the task whose neurons were removed. Columns: the task scored. Mean change per item (more negative = more damage); random sets of the same size in the last row.

| removed \ scored | code | poetry | arithmetic | english | german | facts | mmlu | own vs others |
|---|---|---|---|---|---|---|---|---|
| code | -3.18 | -0.51 | -1.00 | -0.30 | -0.67 | -0.90 | -0.20 | -3.18 vs -0.60 |
| poetry | -0.14 | -1.02 | -0.52 | -0.21 | -0.55 | -0.51 | -0.22 | -1.02 vs -0.36 |
| arithmetic | -0.56 | -0.29 | -3.88 | -0.25 | -0.64 | -1.02 | -0.25 | -3.88 vs -0.50 |
| english | -0.31 | -0.43 | -0.62 | -0.38 | -0.47 | -0.47 | -0.34 | -0.38 vs -0.44 |
| german | -0.31 | -0.89 | -0.61 | -0.59 | -3.09 | -1.72 | -0.64 | -3.09 vs -0.79 |
| facts | -0.24 | -0.36 | -0.64 | -0.19 | -0.63 | -2.12 | -0.33 | -2.12 vs -0.40 |
| mmlu | -0.25 | -0.40 | -0.70 | -0.19 | -0.51 | -2.02 | -0.58 | -0.58 vs -0.68 |
| random | -0.10 | -0.12 | -0.19 | -0.09 | -0.12 | -0.17 | -0.11 | |

## Ablate each task's important 1.00% of neurons: change in held-out log-prob

Rows: the task whose neurons were removed. Columns: the task scored. Mean change per item (more negative = more damage); random sets of the same size in the last row.

| removed \ scored | code | poetry | arithmetic | english | german | facts | mmlu | own vs others |
|---|---|---|---|---|---|---|---|---|
| code | -2.24 | -0.81 | -2.36 | -0.59 | -2.02 | -1.69 | -0.49 | -2.24 vs -1.33 |
| poetry | -0.84 | -1.11 | -1.50 | -0.53 | -1.85 | -1.41 | -0.44 | -1.11 vs -1.09 |
| arithmetic | -0.93 | -0.83 | -3.54 | -0.54 | -1.57 | -1.56 | -0.41 | -3.54 vs -0.97 |
| english | -0.89 | -0.93 | -2.09 | -0.63 | -2.00 | -1.64 | -0.57 | -0.63 vs -1.35 |
| german | -0.78 | -0.80 | -1.65 | -0.62 | -2.39 | -1.80 | -0.55 | -2.39 vs -1.03 |
| facts | -0.90 | -0.96 | -1.56 | -0.59 | -1.85 | -2.08 | -0.55 | -2.08 vs -1.07 |
| mmlu | -0.96 | -1.15 | -1.98 | -0.67 | -1.92 | -1.98 | -0.67 | -0.67 vs -1.44 |
| random | -0.10 | -0.12 | -0.19 | -0.09 | -0.12 | -0.17 | -0.11 | |

## Where each task's specific top 1% neurons sit (share per layer, 16 layers)

- code: 0.02 0.01 0.03 0.01 0.03 0.04 0.03 0.02 0.02 0.04 0.05 0.08 0.11 0.07 0.11 0.33
- poetry: 0.05 0.04 0.16 0.02 0.03 0.04 0.08 0.05 0.02 0.02 0.04 0.08 0.06 0.13 0.06 0.11
- arithmetic: 0.07 0.15 0.06 0.01 0.03 0.03 0.03 0.04 0.06 0.14 0.10 0.11 0.05 0.04 0.04 0.03
- english: 0.01 0.04 0.03 0.03 0.05 0.09 0.09 0.11 0.06 0.04 0.08 0.03 0.05 0.05 0.04 0.21
- german: 0.01 0.00 0.02 0.01 0.01 0.02 0.02 0.01 0.01 0.01 0.03 0.07 0.13 0.12 0.19 0.36
- facts: 0.08 0.07 0.07 0.14 0.08 0.07 0.06 0.05 0.05 0.04 0.04 0.04 0.08 0.02 0.08 0.02
- mmlu: 0.06 0.07 0.08 0.13 0.11 0.09 0.11 0.11 0.07 0.04 0.04 0.02 0.01 0.01 0.01 0.04
