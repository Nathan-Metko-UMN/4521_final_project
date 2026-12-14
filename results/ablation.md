# Which generator effects matter?

Written by `tools/ablation.py`; do not edit by hand.

Updated 2026-12-13 20:39. Finished 0 of 10 runs. Not running.

Each row leaves out one effect, makes a new training set, and retrains both models from zero.
Numbers are average precision (0 to 1, higher is better) on the development footage only.
A negative change means the models got worse without the effect, so the effect helps.

| Run | Effect | TAber, model 1 | TAber, model 2 | mixed_seen, model 1 | mixed_seen, model 2 | Average | Change |
|---|---|---|---|---|---|---|---|
| version 3 | every effect on | 0.700 | 0.534 | 0.788 | 0.665 | **0.672** | reference |
| repeat_1 | every effect on |  |  |  |  |  | waiting |
| repeat_2 | every effect on |  |  |  |  |  | waiting |
| without light | dark scenes, coloured arena light, varied LED hue |  |  |  |  |  | waiting |
| without distractors | unlabelled laser dots, single light bars, strips, lamps |  |  |  |  |  | waiting |
| without body | dark robot-like panels behind plates |  |  |  |  |  | waiting |
| without blur | motion blur and stronger defocus |  |  |  |  |  | waiting |
| without size | mostly small plates instead of an even spread |  |  |  |  |  | waiting |
| without pairs | two plates side by side, as on one robot |  |  |  |  |  | waiting |
| without legible | no plates too small to read |  |  |  |  |  | waiting |
| without lookalikes | unlabelled text, light clusters, rows of bars |  |  |  |  |  | waiting |

## How to read it

- Reference: the mean of the finished runs with every effect on, 0.672.
- Chance: not known until a repeat run finishes.
- Each effect is left out once, so even larger changes are evidence, not proof.
- Effects can cover for each other, so the changes do not add up to the total gain.
