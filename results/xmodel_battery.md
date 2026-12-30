# Cross-model comparison on the task battery

Models: olmo2-1b, smollm2-1.7b, qwen2.5-1.5b, falcon3-1b. 2100 items.

## Clusters vs task (AMI, k=7)

| model | AMI with task | AMI with text-embedding clusters |
|---|---|---|
| olmo2-1b | 0.48 | 0.44 |
| smollm2-1.7b | 0.73 | 0.67 |
| qwen2.5-1.5b | 0.80 | 0.68 |
| falcon3-1b | 0.83 | 0.75 |

Text embedding alone, AMI with task: 0.83

## Model vs model

| pair | cluster AMI | RSA all pairs | RSA within-task pairs |
|---|---|---|---|
| olmo2-1b vs smollm2-1.7b | 0.46 | 0.65 | 0.57 |
| olmo2-1b vs qwen2.5-1.5b | 0.42 | 0.54 | 0.53 |
| olmo2-1b vs falcon3-1b | 0.49 | 0.67 | 0.59 |
| smollm2-1.7b vs qwen2.5-1.5b | 0.66 | 0.61 | 0.63 |
| smollm2-1.7b vs falcon3-1b | 0.75 | 0.70 | 0.71 |
| qwen2.5-1.5b vs falcon3-1b | 0.72 | 0.69 | 0.62 |

For reference, RSA of each model with the text embedding (all pairs / within-task): olmo2-1b 0.11/0.04, smollm2-1.7b 0.20/0.19, qwen2.5-1.5b 0.23/0.13, falcon3-1b 0.25/0.27

## Within-task structure, controlled for wording and length

Per task: RSA between two models over that task's item pairs, then the same after partialling out text-embedding similarity and length difference. Mean over model pairs; shuffled baseline ~0.

| task | raw RSA | partial RSA | model~text (mean) |
|---|---|---|---|
| code | 0.52 | 0.51 | 0.12 |
| poetry | 0.36 | 0.35 | 0.10 |
| arithmetic | 0.32 | 0.22 | 0.26 |
| english | 0.41 | 0.40 | 0.07 |
| german | 0.36 | 0.35 | 0.07 |
| facts | 0.57 | 0.56 | 0.15 |
| mmlu | 0.55 | 0.54 | 0.10 |

Shuffled baseline (one model's items permuted, all pairs): -0.00
