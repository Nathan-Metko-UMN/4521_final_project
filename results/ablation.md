# Which generator effects matter?

Written by `tools/ablation.py`; do not edit by hand.

Updated 2026-12-14 07:05. Finished 10 of 10 runs. All runs finished.

Each row leaves out one effect, makes a new training set, and retrains both models from zero.
Numbers are average precision (0 to 1, higher is better) on the development footage only.
A negative change means the models got worse without the effect, so the effect helps.

| Run | Effect | TAber, model 1 | TAber, model 2 | mixed_seen, model 1 | mixed_seen, model 2 | Average | Change |
|---|---|---|---|---|---|---|---|
| version 3 | every effect on | 0.700 | 0.534 | 0.788 | 0.665 | **0.672** | reference |
| repeat_1 | every effect on | 0.673 | 0.586 | 0.760 | 0.628 | **0.662** | reference |
| repeat_2 | every effect on | 0.634 | 0.521 | 0.760 | 0.645 | **0.640** | reference |
| without light | dark scenes, coloured arena light, varied LED hue | 0.403 | 0.254 | 0.518 | 0.364 | **0.385** | -0.273 |
| without pairs | two plates side by side, as on one robot | 0.634 | 0.500 | 0.748 | 0.588 | **0.617** | -0.041 |
| without legible | no plates too small to read | 0.637 | 0.539 | 0.761 | 0.621 | **0.640** | -0.018 |
| without lookalikes | unlabelled text, light clusters, rows of bars | 0.704 | 0.509 | 0.759 | 0.623 | **0.649** | -0.009 |
| without size | mostly small plates instead of an even spread | 0.677 | 0.569 | 0.785 | 0.653 | **0.671** | +0.013 |
| without body | dark robot-like panels behind plates | 0.717 | 0.542 | 0.775 | 0.654 | **0.672** | +0.014 |
| without distractors | unlabelled laser dots, single light bars, strips, lamps | 0.719 | 0.555 | 0.796 | 0.650 | **0.680** | +0.022 |
| without blur | motion blur and stronger defocus | 0.674 | 0.568 | 0.809 | 0.687 | **0.684** | +0.027 |

## How to read it

- Reference: the mean of the finished runs with every effect on, 0.658.
- Chance: those 3 runs differ by up to 0.032 although only the random seeds changed. Treat any change smaller than that as no measurable effect.
- Each effect is left out once, so even larger changes are evidence, not proof.
- Effects can cover for each other, so the changes do not add up to the total gain.
