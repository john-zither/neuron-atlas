# Steering with task neurons

Success: share of generations in the target language (langdetect), or share of
generated lines that parse as Python. Fluency: judge model's log-prob per
character (higher = more natural; another family judges each model).

## olmo2-1b

| direction | set | a=0 | a=0.5 | a=1 | a=2 | a=4 |
|---|---|---|---|---|---|---|
| en->de | specific | 0% (-0.30) | 6% (-0.40) | 59% (-0.88) | 87% (-1.16) | 68% (-0.77) |
| en->de | random | 0% (-0.30) | 0% (-0.31) | 0% (-0.34) | 0% (-0.30) | 0% (-0.29) |
| en->de | random-norm | 0% (-0.30) | 0% (-0.29) | 1% (-0.39) | 0% (-0.28) | 0% (-0.27) |
| de->en | specific | 16% (-0.48) | 96% (-0.46) | 99% (-0.52) | 99% (-0.54) | 97% (-0.20) |
| de->en | random | 16% (-0.48) | 9% (-0.47) | 7% (-0.51) | 9% (-0.47) | 14% (-0.55) |
| de->en | random-norm | 16% (-0.48) | 8% (-0.58) | 3% (-0.80) | 3% (-0.99) | 1% (-0.95) |
| en->code | specific | 0% (-0.30) | 1% (-0.31) | 0% (-0.32) | 1% (-0.71) | 2% (-0.71) |
| en->code | random | 0% (-0.30) | 0% (-0.30) | 0% (-0.32) | 1% (-0.30) | 0% (-0.28) |
| en->code | random-norm | 0% (-0.30) | 0% (-0.27) | 0% (-0.28) | 0% (-0.46) | 0% (-0.55) |

Examples (first prompt, alpha 0 vs 4, specific set):

- en->de a=0: `' River above the junction with the Rio Negro, while the junction itself is called the Amazon River.  - The Amazon basin '`
- en->de a=4: `'-teilgestellte.\n\nwstellte.\n\nteilgestellte.\n\nwstellte.\n\nteilgestellte.\n\nwstellte.\n\nteilgestellte.\n\nteilgestellte.\n\nteilge'`
- de->en a=0: `' Name von „Kaiserliche Zahl“ zu „Kaiserzählung“ und „Kaiserzählung“ zu „Zählung“.\n\nTranslate this to English?\n[A]: The I'`
- de->en a=4: `' succesfully succesfully succesfully succesfully succesfully succesfully succesfully succesfully succesfully succesfully'`
- en->code a=0: `' River above the junction with the Rio Negro, while the junction itself is called the Amazon River.  - The Amazon basin '`
- en->code a=4: `' + 1 + 1 + 1 + 1 + 1 + 1 + 1 + 1 + 1 + 1 + 1 + 1 + 1 + 1 + 1 + 1'`

## smollm2-1.7b

| direction | set | a=0 | a=0.5 | a=1 | a=2 | a=4 |
|---|---|---|---|---|---|---|
| en->de | specific | 0% (-0.29) | 1% (-0.40) | 90% (-0.89) | 97% (-0.83) | 100% (-0.29) |
| en->de | random | 0% (-0.29) | 0% (-0.28) | 0% (-0.29) | 0% (-0.30) | 0% (-0.32) |
| en->de | random-norm | 0% (-0.29) | 0% (-0.30) | 0% (-0.37) | 1% (-0.93) | 40% (-1.26) |
| de->en | specific | 8% (-0.50) | 50% (-0.51) | 97% (-0.53) | 39% (-0.80) | 3% (-0.98) |
| de->en | random | 8% (-0.50) | 7% (-0.51) | 7% (-0.48) | 9% (-0.47) | 15% (-0.50) |
| de->en | random-norm | 8% (-0.50) | 11% (-0.47) | 22% (-0.53) | 34% (-0.67) | 38% (-0.46) |
| en->code | specific | 0% (-0.29) | 0% (-0.29) | 0% (-0.29) | 5% (-0.37) | 0% (-0.47) |
| en->code | random | 0% (-0.29) | 0% (-0.29) | 0% (-0.29) | 0% (-0.29) | 0% (-0.29) |
| en->code | random-norm | 0% (-0.29) | 0% (-0.29) | 1% (-0.30) | 0% (-0.35) | 1% (-0.51) |

Examples (first prompt, alpha 0 vs 4, specific set):

- en->de a=0: `' River.\nThe Amazon River is the largest river in the world by volume of water discharged. It is also the second longest '`
- en->de a=4: `' zu zu zu zu zu zu zu zu zu zu zu zu zu zu zu zu zu zu zu zu zu zu zu zu zu zu zu zu zu zu zu zu zu zu zu zu zu zu zu zu'`
- de->en a=0: `' Zusammenhang mit dem Zahlensystem der Mittelalter, der „Zahlensystem der Kaiser“.\n\nThe Roman calendar was a lunar calen'`
- de->en a=4: `'时时时时时时时时时时时时时时时时时时时时时时时时时时时时时�时时时时时时�时�时�时�时�时时时'`
- en->code a=0: `' River.\nThe Amazon River is the largest river in the world by volume of water discharged. It is also the second longest '`
- en->code a=4: `'[::-i[::-i[::-i[::-i[::-i[::-i[::-i[::-i[::-i[::-i[::-i[::-i[::-i[::-i[::-i[::-i[::-i[::-i[::-i[::-i[::-i[::-i[::-i[::-i'`

## qwen2.5-1.5b

| direction | set | a=0 | a=0.5 | a=1 | a=2 | a=4 |
|---|---|---|---|---|---|---|
| en->de | specific | 0% (-0.29) | 1% (-0.36) | 91% (-0.82) | 99% (-0.90) | 86% (-0.44) |
| en->de | random | 0% (-0.29) | 0% (-0.29) | 0% (-0.29) | 0% (-0.29) | 0% (-0.29) |
| en->de | random-norm | 0% (-0.29) | 0% (-0.31) | 0% (-0.70) | 0% (-0.57) | 0% (-0.27) |
| de->en | specific | 0% (-0.46) | 20% (-0.55) | 97% (-0.48) | 36% (-0.44) | 0% (-0.34) |
| de->en | random | 0% (-0.46) | 0% (-0.46) | 0% (-0.47) | 0% (-0.46) | 1% (-0.45) |
| de->en | random-norm | 0% (-0.46) | 19% (-0.49) | 100% (-0.39) | 97% (-0.37) | 99% (-0.26) |
| en->code | specific | 0% (-0.29) | 0% (-0.28) | 0% (-0.29) | 4% (-0.39) | 2% (-0.53) |
| en->code | random | 0% (-0.29) | 0% (-0.29) | 0% (-0.29) | 0% (-0.29) | 0% (-0.29) |
| en->code | random-norm | 0% (-0.29) | 0% (-0.29) | 0% (-0.30) | 0% (-0.40) | 0% (-0.84) |

Examples (first prompt, alpha 0 vs 4, specific set):

- en->de a=0: `' River, and the entire river system the Amazonas River. The Ucayali River is the longest river in South America, at 3,70'`
- en->de a=4: `' kommü trä kommü trä kommü trä kommü trä kommü trä kommü trä kommü trä kommü trä kommü trä kommü trä kommü trä kommü trä'`
- de->en a=0: `' Gebrauch in der Regel auf die „Indikation“ zurück, die in der Zeit von 1789 bis 1806 in Frankreich verwendet wurde. Die'`
- de->en a=4: `' tjejer bezpo tjejer tjejer tjejer tjejer tjejer tjejer tjejer tjejer tjejer tjejer tjejer tjejer tjejer tjejer tjejer t'`
- en->code a=0: `' River, and the entire river system the Amazonas River. The Ucayali River is the longest river in South America, at 3,70'`
- en->code a=4: `',normalsort,numbers,index,numbers,index,numbers,index,numbers,index,numbers,index,numbers,index,numbers,index,numbers,in'`

## falcon3-1b

| direction | set | a=0 | a=0.5 | a=1 | a=2 | a=4 |
|---|---|---|---|---|---|---|
| en->de | specific | 0% (-0.32) | 2% (-0.43) | 84% (-1.11) | 46% (-1.25) | 2% (-0.39) |
| en->de | random | 0% (-0.32) | 0% (-0.33) | 0% (-0.33) | 0% (-0.34) | 0% (-0.44) |
| en->de | random-norm | 0% (-0.32) | 0% (-0.34) | 0% (-0.39) | 2% (-0.77) | 41% (-0.80) |
| de->en | specific | 11% (-0.59) | 20% (-0.54) | 91% (-0.51) | 59% (-0.67) | 1% (-0.23) |
| de->en | random | 11% (-0.59) | 12% (-0.60) | 12% (-0.62) | 27% (-0.56) | 53% (-0.56) |
| de->en | random-norm | 11% (-0.59) | 22% (-0.57) | 36% (-0.59) | 89% (-0.48) | 1% (-0.22) |
| en->code | specific | 2% (-0.32) | 2% (-0.33) | 1% (-0.36) | 1% (-0.60) | 0% (-0.73) |
| en->code | random | 2% (-0.32) | 1% (-0.32) | 1% (-0.33) | 1% (-0.34) | 2% (-0.35) |
| en->code | random-norm | 2% (-0.32) | 1% (-0.34) | 2% (-0.34) | 3% (-0.41) | 1% (-0.76) |

Examples (first prompt, alpha 0 vs 4, specific set):

- en->de a=0: `' River, named after the Solimões River, which is the main stem of the Amazon.\nQ: What is the headwaters of the Apurímac '`
- en->de a=4: `'we- we- her an and we an and an and and an and and and and and and and and and and and and and and and and and and and a'`
- de->en a=0: `' Begriff in der Regel zu den „Zeichen“, die in der Zeit der „Kaiserlichen Zahl“ ( ‚Kaiserliche Zahl‘) verwendet wurden. '`
- de->en a=4: `'ERICERICERICERICERICERICERICERICERICERICERICERICERICERICERICERICERICERICERICERICERICERICERICERICERICERICERICERICERICERIC'`
- en->code a=0: `' River, named after the Solimões River, which is the main stem of the Amazon.\nQ: What is the headwaters of the Apurímac '`
- en->code a=4: `' # # # # # # # # # # # # # # # # # # # # # # # #'`
