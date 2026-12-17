# Experiments: making synthetic training work on real footage

Start here to see what was done, in what order, and where everything is.
All training uses synthetic images only. Real frames are used only for scoring.

## Where things are

| What | Where |
|---|---|
| Image generator, all effects explained at the top | `image_generation.py` |
| Light bar glow and exposure | `tools/add_glow.py` |
| Try a model on your own images, videos or webcam | `detect.py`, or drop files on `detect.bat` |
| Watch our models and the open-source detectors side by side on one video or webcam | `python -I compare.py clip.mp4`, or drop a video on `compare.bat` (a look, not a score: videos have no labels). Every model is given the same reduced picture, 416 px on its longer side by default, so a larger input size is not an advantage (`--native` turns that off). The default tiles include the lab's three models where `lab/` exists (`lab_v10bias`, `lab_ft`, `lab_student`). `python -I compare.py build` makes TensorRT engines once (`runs/engines/`, code in `tools/trt_engine.py`) |
| See how each model finds a plate, step by step, on one picture | `python tools/show_heatmap.py` (Model 1, large figure with titles), `python tools/show_encoder.py` (the encoder), `python tools/poster_steps.py` (both models, drawn at poster size into `Report_Poster/figures/steps_model1.png` and `steps_model2.png`; an illustration on a synthetic picture, not a score) |
| Poster charts (losses, synthetic vs real, confusion matrices, every data version, fine-tuning) | `python tools/poster_figures.py <chart>`; the list of charts and what each is drawn from is at the top of the tool |
| Draw synthetic pictures with their labels on them (poster) | `python tools/poster_labelled.py` writes `Report_Poster/figures/labelled_grid.png`; the rule that picks the pictures is at the top of the tool |
| Training script | `tools/train_trial.py` |
| Scoring on real footage, with the test rules at the top | `tools/eval_real.py` |
| Colour, yaw and gap comparison | `tools/compare_yaw_color.py` |
| One-bar boxes and the score | `tools/count_one_bar.py` |
| Leave-one-out runs | `tools/ablation.py` |
| **Leave-one-out results** (finished) | `results/ablation.md` |
| Picture page of the data and results | open `figures/results/index.html`; rebuild with `python tools/results_page/build.py` |
| Detections on random real frames, original above new (do not publish) | `runs/v3/real_before_after_model1.jpg`, `..._model2.jpg` |
| Every real-footage scoring run, in time order | `real_eval_log.csv` |
| Trained models, logs, detailed scores (not in git: back up) | `runs/<run name>/` |
| Synthetic images (not in git, can be regenerated) | `data/synth*`, `data/ablation/` |
| Real footage (not in git, do not publish) | `data/real/robot_cameras/<group>/` |

## Generator versions

| Version | Training images | Models in | What changed |
|---|---|---|---|
| 1, original | `data/synth/train` | `runs/regular` | random exposure and bloom only |
| 2 | `data/synth2/train` | `runs/v2_all` | + light, distractors, body, blur, size, pairs |
| 3, scored on the blind footage | `data/synth3/train` | `runs/v3` | + legible, lookalikes |
| 4, **current** | `data/synth4/train` | `runs/v4` | size and legible replaced by taper; nothing else |
| 5, rejected | `data/synth5/train` | `runs/v5` | - body; + mount, dark, overexposed, cover, worn |
| 6, rejected | `data/synth6/train` | `runs/v6` | version 5 with whole robots instead of single plates and pairs, + balls, 50% low exposure, 20% unlit |

Each has 20,000 images. Both models train for 10 epochs, and the epoch with the lowest
loss on synthetic validation images is kept.

Why version 3 exists: version 2 found many more plates but raised more false alarms.
On the development footage, 88% of model 1's were under 12 px wide, mostly pairs of small
lights or bright text. Version 2 had also labelled plates down to 3 px wide, where nothing is
readable.

Why version 4 is being tried: the size chart showed a spike at 9 px. Version 3 moved every
plate that came out smaller to exactly 9 px instead of drawing a new size, so about 1 in 6
training plates is 8.5 to 9.5 px wide. On the development footage, 82% of model 1's and 74%
of model 2's false alarms are under 13 px wide. Rule set before scoring: version 4 replaces
version 3 only if its average AP on the development footage beats the mean of the runs with
every version 3 effect on by more than those runs differ among themselves.

Result: 0.746 against a needed 0.677 (two runs, mean 0.667, 0.010 apart), so **version 4
replaces version 3**. False alarms fell (model 1: 455 to 339, model 2: 696 to 537). The cost is
the smallest plates: of 195 under 12 px wide, model 1 finds 82 instead of 124, model 2 60
instead of 105. Version 4 has no blind score: that footage was already used for version 3.

**Correction, after the last repeat run.** The third run with every version 3 effect scored
0.640, so runs that differ only in random seeds are up to 0.032 apart, not 0.010. Each decision
checked against that:

| Decision | Difference | Still holds? |
|---|---|---|
| Version 4 replaces 3 | 0.746 against a mean of 0.658, so 0.088 | yes, the limit is now 0.690 |
| Version 5 rejected | 0.086 lower than version 4 | yes |
| Version 6 rejected | 0.018 lower than version 4 | by the rule yes, but **this is within chance: which one is better is not known** |

Versions 4, 5 and 6 were each trained once. The chance range was measured on version 3 only.

Why version 5 is being tried, and where each change comes from:

| Change | Reason | Source |
|---|---|---|
| no body | flat panels only appeared behind plates; leaving them out changed nothing (+0.005) | leave-one-out run |
| mount | plates face 15 degrees up, no roll, 4 plates 90 degrees apart; any yaw to 75 degrees, also when only one bar is visible | 2026 robot manual S149 (same in 2027) |
| dark | robot cameras run at low exposure | Nathan |
| overexposed | real red bars are often white in the middle (55% of them, 5% in training), and model 1 then calls 26% of the plates blue or grey | **development footage** |
| cover | a mouse cursor on the plate cut model 1's finds from 83% to 34% | live test, then development footage |
| worn | stickers get scratched and dirty | Nathan |

The amounts (70% low exposure, 80% of the rest overexposed, 10% covered, 60% worn) are round
guesses, not matched to any footage. They were changed once after Nathan looked at sample
images and before anything was trained: bright bars now need a high exposure, and less is covered.
Rule set before scoring: version 5 replaces version 4 only if its average AP on
the development footage beats 0.746 by more than 0.010. Reported next to it, not part of the
rule: how often red plates get the right colour, and finds by yaw on new synthetic images,
including those with one visible bar. The development footage includes a plate carried by hand, which version 5
shows less often than version 4 does.

Result: 0.660 against 0.746, so **version 4 stays**. What changed, version 4 to version 5:

| | Model 1 | Model 2 |
|---|---|---|
| Red plates given the right colour, development footage | 79% to **90%** | 93% to **98%** |
| Synthetic plates at 65 to 75 degrees (one bar) found | 28% to **92%** | 30% to **90%** |
| False alarms, development footage | 339 to 612 | 537 to 797 |
| Unlit plates found, of 325 | 207 to 157 | 140 to 100 |
| Plates 12 to 30 px wide found, of 942 | 701 to 642 | 682 to 631 |

The yaw images are drawn like version 5's training images, so that row favours version 5.
60 random false alarms of model 1 per version, sorted by eye without knowing the version:
yellow balls (projectiles) on the floor 1 to 11; the gap between two plates of one robot 13 and
12; possibly a real plate with one visible bar, which the footage does not label, 3 to 6. One
person's sorting of a small sample, so rough. Several changes were made at once, so this does
not show which one caused what.

Why version 6 is being tried, and where each change comes from:

| Change | Reason | Source |
|---|---|---|
| robot: always the four plates of one robot, unlabelled past 80 degrees | boxes appear across the gap between neighbouring plates | Nathan's live test; about 1 in 6 false alarms on development footage |
| balls, unlabelled | pairs of projectiles were taken for small plates | development footage |
| 20% unlit robots, lit well enough to see | unlit finds fell from 64% to 48% (model 1) | development footage |
| 50% low exposure instead of 70% | version 5 got worse in brighter frames | development footage |

The distance of the plates from the robot's centre (19 to 32 cm) is an estimate; angles, roll and
height differences follow the manual (S149 to S153). Rule set before scoring, as for version 5:
version 6 replaces version 4 only if its average AP on the development footage beats 0.746 by
more than 0.010. Reported next to it: red plates' colour, finds by yaw, and boxes across gaps.
This is the fourth version judged on the same development footage, so its score there is
increasingly optimistic. Only new Northstar footage can confirm it.

Result: 0.728 against 0.746, so **version 4 stays**. Version 6 is better on mixed_seen with
both models and worse on TAber with both models.

| | Version 4: model 1, model 2 | Version 5 | Version 6 |
|---|---|---|---|
| Red plates given the right colour | 79%, 93% | 90%, 98% | **93%, 99%** |
| Synthetic plates at 65 to 75 degrees (one bar) found | 28%, 30% | 92%, 90% | 80%, 80% |
| Boxes across the gap between two plates | 50, 62 | 77, 121 | 42, 89 |
| Unlit plates found, of 325 | 207, 140 | 157, 100 | 202, 154 |
| Plates 12 to 30 px wide found, of 942 | 701, 682 | 642, 631 | 684, 715 |
| False alarms | 339, 537 | 612, 797 | 354, 839 |
| of which boxes around a single bar | 1, 4 | 14, 67 | 89, 212 |

Everything but the yaw row is on the development footage. Checked after scoring, so not part
of the rule (`tools/count_one_bar.py`): many version 6 false alarms are boxes around a single
bar. In 60 random ones, roughly 35 looked like real plates seen from the side, which the
footage mostly leaves unlabelled (one person's quick look). Without any of them version 6
would score 0.742, still not above version 4, so missing labels do not explain the result.
Model 2 also overfits: its validation loss was lowest at epoch 5 of 0 to 9 (that epoch is used).

## Real footage

Only plate types 1, 3 and our sentry icon are tested. Other plates are ignored: missing one
is not a miss, and detecting one is not a false alarm.

| Split | Groups | Tested plates | Used for |
|---|---|---|---|
| `dev` | TAber, 3 recordings | 227 | choosing between versions |
| `dev_mixed` | `mixed_seen` | 1,909 | choosing between versions |
| `heldout` | GKD, 2 groups | 231 | final score; **not clean**, seen before the effects were designed |
| `blind` | `mixed_new`, 3 QDU recordings | 6,523 | final score; scored once, now used up |

- `mixed_*` and QDU come from [rmcv/armor](https://huggingface.co/datasets/rmcv/armor),
  downloaded after version 2 was frozen. Sequences sharing frames with footage seen before
  went to `mixed_seen`.
- Before the blind scoring, only small plate crops of the blind groups were viewed, to
  check the labels and the sentry icon.
- GKD and TAber have an older, upside-down sentry icon, so sentry is ignored there.
- Each QDU recording is one session, and its labels were made by a model, not by hand.
- The source of the mixed images is unknown. Use them for testing only.

## Results

**Leave-one-out runs, version 3** (`results/ablation.md`, chance range 0.032): without arena
light the average falls by 0.273, by far the largest effect. Without pairs it falls by 0.041,
just outside chance. The other six effects show no measurable change on their own. Blur and
distractors scored slightly higher when left out (+0.027 and +0.022), also within chance.

Average precision (AP): 0 to 1, higher is better, needs no confidence cutoff.

**Development footage, used to choose the version**

| Version | TAber, model 1 | TAber, model 2 | mixed_seen, model 1 | mixed_seen, model 2 | Average |
|---|---|---|---|---|---|
| 1 | 0.397 | 0.248 | 0.562 | 0.358 | 0.391 |
| 2 | 0.623 | 0.507 | 0.721 | 0.540 | 0.598 |
| 3 | 0.700 | 0.534 | 0.788 | 0.665 | 0.672 |
| 4 | 0.764 | 0.674 | 0.815 | 0.730 | **0.746** |
| 5 | 0.659 | 0.555 | 0.767 | 0.660 | 0.660 |
| 6 | 0.735 | 0.591 | 0.841 | 0.747 | 0.728 |

**Final footage, version 1 against version 3, scored after the choice**

| Footage | Model 1 | Model 2 |
|---|---|---|
| `mixed_new` (blind, the headline result) | 0.682 → **0.849** | 0.505 → **0.730** |
| `qdu_damo` (blind) | 0.999 → 0.993 | 0.979 → 0.984 |
| `qdu_gimbal_0507` (blind) | 0.990 → 0.999 | 0.576 → 0.982 |
| `qdu_gimbal_0509` (blind) | 0.972 → 0.997 | 0.604 → 0.871 |
| GKD (held out, not clean) | 0.238 → **0.682** | 0.139 → **0.509** |

Known weak spots of version 3: unlit plates (model 1 finds 47% in the blind footage,
model 2 42%), and red plates in `qdu_gimbal_0507`, where model 1 gets the colour right only
49% of the time.

## Comparison with YOLO26 (2026-12-14)

Question: are the bad detections caused by our images or by our models? YOLO26-pose was
trained on our synthetic images for the same 10 epochs at 416 px, and scored with the same
code on the same development footage. Script: `tools/yolo_compare.py`.

YOLO is a yardstick, not part of the project's models: the pretrained weights have seen real
photos (COCO). One run starts from random weights, like ours.

| Trained on | Model | Parameters | Synthetic val | dev | dev_mixed | Real average |
|---|---|---|---|---|---|---|
| version 4 | our model 1 | 1.9 M | 0.978 | 0.764 | 0.815 | 0.790 |
| version 4 | our model 2 | 2.4 M | 0.965 | 0.674 | 0.730 | 0.702 |
| version 4 | YOLO26n, from scratch | 2.7 M | 0.936 | 0.668 | 0.714 | 0.691 |
| version 4 | YOLO26n, pretrained | 2.7 M | 0.974 | 0.756 | 0.811 | 0.784 |
| version 4 | YOLO26s, pretrained | 10.6 M | 0.989 | 0.871 | 0.899 | **0.885** |
| version 6 | our model 1 | 1.9 M | 0.954 | 0.735 | 0.841 | 0.788 |
| version 6 | our model 2 | 2.4 M | 0.908 | 0.591 | 0.747 | 0.669 |
| version 6 | YOLO26n, pretrained | 2.7 M | 0.939 | 0.805 | 0.858 | 0.832 |

Synthetic val is each version's own validation set, so compare it only within a version.

What it shows:

- Every model loses 0.08 to 0.32 between synthetic and real footage. The gap is real.
- The version 4 images are not the main limit yet: YOLO26s learned far more from the same ones.
- YOLO26s is both larger and pretrained. These runs do not say how much each contributes.
  At the small size, pretraining was worth 0.093.
- At equal size and without pretraining, model 1 beats YOLO26n and model 2 is level with it.
- YOLO26n did better with version 6 images than with version 4 (+0.048). Our models did not
  (model 1 level, model 2 worse). So version 6 may suit a stronger model. This was seen after
  version 6 was rejected by its rule, and it does not change that decision.

Limits: every run was made once. The chance range of 0.032 was measured on the average of our
own two models, so it is only a rough guide here. YOLO also has its own loss, optimiser, and
colour and scale augmentation, so the model is not the only difference.

## Model 1 Large (2026-12-14)

Question: is model 1 held back by its size? `src/model/model1_large.py` has 9.4 M parameters
instead of 1.9 M: one more level (13 x 13, 512 channels), a residual block at three levels, and
a matching step back up. Labels, loss, decoding, seed, epochs and training settings are those of
model 1. It is trained from scratch on the version 4 images and, separately, on version 6.

Rule, written before it was trained or scored: model 1 scores 0.790 with version 4 images (average
of dev and dev_mixed). Three runs of model 1 that differed only in seed were up to 0.047 apart
(version 3: 0.744, 0.717, 0.697). So:

- Model 1 Large replaces model 1 only if it scores **above 0.837**.
- If both image versions pass, the higher one is used, unless they are within 0.047 of each other.
  Then version 4 is used, because version 6 was rejected.
- Development footage only. Each is trained once.

Result: **not accepted**, neither run passes 0.837.

| Images | Model | Synthetic val | dev | dev_mixed | Real average |
|---|---|---|---|---|---|
| version 4 | model 1 (current) | 0.978 | 0.764 | 0.815 | 0.790 |
| version 4 | Model 1 Large | 0.983 | 0.728 | 0.824 | 0.776 |
| version 6 | model 1 | 0.954 | 0.735 | 0.841 | 0.788 |
| version 6 | Model 1 Large | 0.963 | 0.794 | 0.861 | **0.827** |

With version 4 images the larger network changes nothing beyond chance. With version 6 it has the
best score of any of our models so far, but 0.037 above model 1 is still within chance (0.047).
It is the second network, after pretrained YOLO26n, that does about 0.05 better with version 6
images than with version 4. Repeat runs with other seeds would be needed to settle it.

## Model 1 Aug: random colour and scale changes (2026-12-14)

Question: does this part of YOLO's training explain its better score? `src/model/model1_aug.py` is
model 1 with the same starting weights, loss and settings, but every training image gets a new
random hue, saturation, brightness, zoom and shift each time it is used. The ranges are YOLO26's
defaults, not chosen by us. Two rules of our own: no labelled plate is shrunk below 9 px, and no
plate is cut so that its middle is outside while part of it still shows without a label.

Rule, written before it was trained or scored, the same as for Model 1 Large: it replaces model 1
only **above 0.837** (model 1 has 0.790, plus the 0.047 that runs differ by chance). If both image
versions pass, the higher is used, or version 4 if they are within 0.047. Development footage only,
each trained once. With Model 1 Large this makes four tries against the same limit, which raises
the odds that one passes by luck.

Result: **accepted with version 6 images** (0.873). With version 4 images it does not pass.

| Images | Model | Synthetic val | dev | dev_mixed | Real average |
|---|---|---|---|---|---|
| version 4 | model 1 (current) | 0.978 | 0.764 | 0.815 | 0.790 |
| version 4 | Model 1 Aug | 0.972 | 0.777 | 0.832 | 0.804 |
| version 6 | model 1 | 0.954 | 0.735 | 0.841 | 0.788 |
| version 6 | Model 1 Large | 0.963 | 0.794 | 0.861 | 0.827 |
| version 6 | **Model 1 Aug** | 0.945 | 0.867 | 0.878 | **0.873** |
| version 4 | YOLO26s, pretrained | 0.989 | 0.871 | 0.899 | 0.885 |

Synthetic validation got slightly worse while real footage got better: the synthetic score does not
tell which model is best on real footage.

Check, written before it ran: the same training once more with seed 1 (`runs/v6_seed1`). The
result counts as confirmed if that run is also above 0.837. Only then does `detect.py` change.

**Confirmed:** seed 1 scored 0.859 (dev 0.850, dev_mixed 0.868), so the two runs average 0.866.
`detect.py` now uses Model 1 Aug from `runs/v6` (the first run) by default. Every number here is from
development footage that guided many choices. Northstar frames remain the only clean test.

## Version 7: very dark images and tilt (2026-12-14)

Model 1 Aug still misses many plates that are tilted, and the version 6 images have almost no
plates where the sticker is barely visible. Two changes, same network:

- **4,000 very dark images** (`--features v6 faint`) on top of the 20,000 version 6 images: the
  sticker is almost black and the light bars have no glow.
- **Random tilt** while training: half of the images are turned by up to 30 degrees, the other
  half stays level.

Training now stops by itself: when the score on the synthetic validation images has not improved
for 6 epochs, it stops and keeps the best epoch (at most 40). Real footage is never used for this,
otherwise it would no longer be a fair test.

**Rule, written before training.** Two runs (seeds 0 and 1). The average of both replaces the
current model only if all three hold (`tools/check_weak_spots.py`):

| | Current model (two runs) | Needed |
|---|---|---|
| Real footage, average AP | 0.920 | at least 0.900 (not clearly worse; two runs differ by about 0.02) |
| Real plates tilted more than 20 degrees, found | 64.8% | at least 70% |
| Very dark synthetic images, AP | 0.922 | higher than 0.922 |

**Result: accepted.** `detect.py` now uses `runs/v7` by default.

| Two runs, average | Current model (version 6) | Version 7 | Needed |
|---|---|---|---|
| Real footage, average AP | 0.920 | **0.942** (0.937, 0.946) | at least 0.900 |
| Real plates tilted more than 20 degrees, found | 64.8% | **85.0%** | at least 70% |
| Very dark synthetic images, AP | 0.922 | **0.974** | higher than 0.922 |

Also: plates found 85% to 91%, false alarms on real footage about the same (106 to 104), red plates
called blue 25 to 10. Neither run stopped early: both kept improving until epoch 40.

Not known: which of the three changes (very dark images, tilt, 40 instead of 10 epochs) did it.
`v6_long` (version 6 images, 40 epochs) answers part of that.

**`v6_long` result** (version 6 images, no tilt, no very dark images, 40 epochs, two runs on MSI;
no rule, it only explains version 7):

| Two runs, average | Version 6 (10 epochs) | v6_long (40 epochs) | Version 7 |
|---|---|---|---|
| Real footage, average AP | 0.920 | **0.941** (0.938, 0.944) | 0.942 |
| Real plates tilted more than 20 degrees, found | 64.8% | 73.3% | 85.0% |
| Real plates tilted more than 35 degrees, found | 34% | 44% | 71% |
| Very dark synthetic images, AP | 0.922 | 0.928 | 0.974 |
| False alarms on real footage | 106 | 118 (102, 133) | 104 |
| Icon painted over, still found | 25% | 35% (38%, 31%) | 37% |
| False alarms on 2,000 plate-free synthetic images | | 67 (64, 69) | 70 (65, 74) |

So almost all of the gain in the real score came from training 4 times longer. The tilt and the
very dark images are what made tilted plates and very dark images better. Training longer does
not fix the icon problem; it made it a bit worse.

A weak spot found afterwards (`tools/check_false_alarms.py`): with the icon painted over, version 7
still finds 37% of the plates (version 6: 25%), mostly calling them sentry. On real footage a third
of its false alarms are plates nobody labelled, the rest mostly reflections on the floor, rows of
lamps and the gap between two plates.

## Version 7, trained further (2026-12-14, on MSI)

Both version 7 models were still improving at epoch 40, when the learning rate had fallen to 0.
Each is trained 20 more epochs on the same images, starting from its saved weights, at three highest
learning rates: 0.0001, 0.0003 and 0.001 (version 7 used 0.001). The rate rises over the first epoch
and falls to 0 again. Early stop as before. `msi/continue.sbatch`.

**Rule, written before training.** The learning rate is chosen by the lowest synthetic validation
loss, averaged over both models (version 7 ended at 1.295 and 1.294 on the same images). Real
footage is scored only for that rate. It replaces version 7 only if the real average AP of the two
is at least 0.952 (0.942 + 0.01).

**Result: not accepted.** Version 7 stays the default.

Best synthetic validation loss (lower is better):

| Learning rate | Run 1 | Run 2 (seed 1) | Average |
|---|---|---|---|
| 0.0001 | 1.271 | 1.252 | 1.262 |
| **0.0003 (chosen)** | 1.245 | 1.225 | **1.235** |
| 0.001 | 1.259 | 1.223 | 1.241 |
| (version 7 at epoch 40) | 1.295 | 1.294 | 1.295 |

All six were still improving slightly at the last epoch. Only 0.0003 was scored on real footage:

| Two runs, average | Version 7 | Version 7 + 20 epochs at 0.0003 | Needed |
|---|---|---|---|
| Real footage, average AP | 0.942 | **0.941** (0.935, 0.944) | at least 0.952 |
| Real plates found | 90.9% | 90.7% | |
| False alarms on real footage | 104 | 97 (94, 100) | |
| Real plates tilted more than 20 degrees, found | 85.0% | 85.4% | |
| Very dark synthetic images, AP | 0.974 | 0.974 | |
| Icon painted over, still found | 37% | 39% | |
| False alarms on 2,000 plate-free synthetic images | 70 | 65 | |

The synthetic loss went down by another 0.06, but the real score did not move. More training on
the same images now only makes the model better at the synthetic images, not at real footage. The
next gains have to come from the images themselves (version 8, then version 9).

## Model 1 Large and Model 2 with random changes (2026-12-14, on MSI)

Only Model 1 was ever trained with the random colour, zoom and tilt changes, and that was the
largest single gain found (see Model 1 Aug above). Model 1 Large and Model 2 were dropped before
that, trained without them. Now both are trained exactly like version 7: the same images (synth6 +
synth7_dark), the same changes, tilt 30, 40 epochs, early stop after 6, two runs each (seeds 0 and
1). The networks themselves are not changed. `msi/networks.sbatch`, runs `v7_large[_seed1]` and
`v7_model2[_seed1]`.

**Rule, written before training.** Compared with version 7 of Model 1 Aug (two runs: real average
AP 0.942); two runs differ by about 0.01:

- A network **replaces Model 1 Aug** only if the real average AP of its two runs is at least 0.952.
- Model 2 needs half the computation of Model 1 Aug (5.3 against 10.9 GFLOPs). If it gets at
  least 0.932 (not clearly worse), it is written down as the **faster choice** for the robot, but
  the default stays Model 1 Aug.
- Scored with `tools/check_weak_spots.py` and `tools/check_false_alarms.py`, as version 7.

**Result: neither passes.** Model 1 Aug stays the default, and Model 2 is not written down as the
faster choice. All four ran the full 40 epochs, still improving slightly at the end.

| Two runs, average | Model 1 Aug | Model 1 Large + changes | Model 2 + changes |
|---|---|---|---|
| Real footage, average AP | 0.942 | **0.943** (0.937, 0.949) | **0.915** (0.909, 0.920) |
| Needed | | 0.952 to replace | 0.932 as faster choice |
| Real plates found | 90.9% | 92.3% | 90.0% |
| False alarms on real footage | 104 | 100 | 166 |
| Red plates called blue (of 620) | 10 | 30 | 7 |
| Real plates tilted more than 20 degrees, found | 85.0% | 91.3% | 83.0% |
| Real plates tilted more than 35 degrees, found | 71% | 82% | 67% |
| Very dark synthetic images, AP | 0.974 | 0.980 | 0.962 |
| Icon painted over, still found | 37% | 49% | 54% |
| False alarms on 2,000 plate-free synthetic images | 70 | 59 | 102 |
| Computation per image | 10.9 GFLOPs | 20.0 GFLOPs | 5.3 GFLOPs |

Before, without the changes, Model 2 had 0.705 and Model 1 Large 0.865 (version 6 images). The
random changes help every network a lot, and once all three have them they end up close together.
Model 1 Large has the same real score as Model 1 Aug for twice the computation. It finds more
tilted plates, but calls more red plates blue and leans on the icon even less. Model 2 finds about
as many plates, but has 60% more false alarms. It sees the image on a 4 times coarser grid, so it
relies more on the light bars alone.

## Version 8: plates without our icons, lamps, plate-free images (2026-12-14)

Same network and training as version 7. The images change:

- **Icons**: 15% of the robots (14 px or larger) carry plates with no icon or another number or
  letter, without a label. Two light bars alone must no longer be enough.
- **Lamp rows** on 30% of images: even, uneven or shrinking with distance, at any angle. No label.
- **No motion blur at low exposure** (a short exposure has no time for it).
- **Nearly black images**: 2,000 where only the lights show.
- **2,000 images without any plate**, picked from 20,000 because they fooled version 7.

Total 26,000 training images (version 7: 24,000). Floor reflections were left out on purpose: the
real arena has no shiny floor.

**Rule, written before training.** Two runs. Version 8 replaces version 7 only if all three hold:

| Two runs, average | Version 7 | Needed |
|---|---|---|
| Real footage, average AP | 0.942 | at least 0.922 (not clearly worse) |
| Real false alarms (confidence 0.5) | 104 | at most 90 |
| Plates still found with the icon painted over | 36.6% | at most 18% (half) |

The icon test paints plates over itself; it does not use the generator's option.

**Result: accepted.** `detect.py` now uses `runs/v8` by default. Both runs trained 40 epochs.

| Two runs, average | Version 7 | Version 8 | Needed |
|---|---|---|---|
| Real footage, average AP | 0.942 | **0.939** (0.938, 0.939) | at least 0.922 |
| Real false alarms (confidence 0.5) | 104 | **52** (53, 50) | at most 90 |
| Plates still found with the icon painted over | 36.6% | **0.4%** | at most 18% |

Also measured, no rule:

| Two runs, average | Version 7 | Version 8 |
|---|---|---|
| Real plates found | 90.9% | 89.5% |
| Real plates tilted more than 20 degrees, found | 85.0% | 84.0% |
| Red plates called blue (of 620) | 10 | 20 |
| Very dark synthetic images, AP | 0.974 | 0.956 |
| Very dark synthetic images, found | 96% | 92% |
| False alarms on 2,000 plate-free synthetic images | 70 | 24 |

Half the false alarms, and two lights without our icon are no longer taken for a plate. The price:
in very dark images, where the icon can hardly be seen, a few more plates are missed. Of the 53
false alarms of the first run, about 20 are real plates nobody labelled and about 13 are floor
reflections (`tools/false_alarms.py v8`, sorted by eye).

## Every real image (2026-12-14)

Version 7 and version 8 (two runs each) are scored on all the real footage we have, with
`tools/score_all.py` -> `results/all_real.md`. The choice between them is still made only by the
version 8 rule above, on development footage; these numbers do not change it. Heldout and blind
footage were not used for any choice since blind was scored once early on, so they are the fair
numbers for the report.

New footage: **HBUT** (`data/real/robot_cameras/hbut`), 3,207 competition images from the Roboflow
dataset `hbutrobomaster/robomaster_armor` (CC BY 4.0). 4,390 plates are a 1 or 3 and are tested; the
2s and 4s are ignored. Its classes are only numbers; which is which was read off sample crops
(`hbut/SOURCE.txt`). It has boxes, not light-bar corners, and the boxes are taller than the light
bars. So for HBUT only, each predicted plate is turned into a whole-plate box first: the light-bar
box made 2.1 times as tall, the ratio of plate to light bar in the official CAD (125.2 to 59.7 mm).
Checked with version 7 before any scoring: then 73% of the overlapping pairs reach IoU 0.5 (26%
without it). Their boxes are about 1.6 times the light-bar height, shorter than the whole plate,
but the ratio was not fitted to them. HBUT scores are therefore a bit low for every model alike.

**Result** (average of two runs; per run in `results/all_real.md`):

| Footage | Images | Plates | v7 AP | v8 AP | v7 found | v8 found | v7 false alarms | v8 false alarms |
|---|---|---|---|---|---|---|---|---|
| dev (choices) | 106 | 141 | 0.929 | 0.918 | 90.1% | 83.0% | 16 | 11 |
| dev_mixed (choices) | 1,242 | 1,425 | 0.955 | 0.960 | 90.9% | 90.1% | 89 | 41 |
| heldout | 75 | 94 | 0.869 | 0.878 | 79.3% | 76.1% | 9 | 6 |
| **blind** | 1,907 | 3,196 | **0.988** | **0.988** | 96.7% | 95.4% | 72 | 49 |
| **HBUT** (new) | 1,455 | 3,755 | **0.398** | **0.416** | 38.1% | 34.6% | 364 | 266 |

On blind, the cleanest footage, both versions reach 0.988 and version 8 has a third fewer false
alarms. The blind QDU labels were made by a model, which may make them easier than hand labels.

HBUT is far lower. Looked at afterwards, for version 8's first run (`tools/hbut_issues.py v8` ->
`figures/examples/hbut_issues_v8.jpg`), not used for any choice:

| HBUT plate width at our 416 px input (their box) | Share of plates | Found |
|---|---|---|
| under 12 px | 9% | 1% |
| 12 to 20 px | 46% | 20% |
| 20 to 30 px | 41% | 57% |
| 30 to 50 px | 4% | 74% |

- **Small, washed-out plates seen from above.** Most images look down on the robots from high up,
  with pale colours and compression, and many plates face sideways. Our images are taken from robot
  height. Even plates 20 to 30 px wide are found only 57% of the time.
- **Box labels.** 380 plates are found but overlap their box by less than IoU 0.5, mostly tilted
  plates, whose upright box differs from their flat one. Each counts as a miss and a false alarm.
- **Unlabelled plates.** Only 21 of version 8's boxes are away from any labelled plate, and most of
  those are clearly plates that were not labelled.

Decision (Nathan, after looking at the sheet): HBUT is old footage, with robots that carry two
plates side by side, so it does not count toward the headline numbers. It stays in
`results/all_real.md` as a side note. Blind and heldout are the clean numbers.

(An earlier version of this note said 47% of the plates are under 12 px. That was a mistake in the
check: the widths were scaled down twice.)

## Test videos from other teams (2026-12-14)

From the GitHub repos on the team's CV resources page, in `data/real/external_videos/` (git-ignored,
test only, no labels). `tools/video_check.py` makes a sheet of 16 frames per video with version 8's
boxes (`figures/examples/videos/`); what each video shows was decided by looking.

| Video | Length | Shows | Use |
|---|---|---|---|
| `tongji/demo.avi` (Tongji, sp_vision_25) | 23 s | Robot camera at a competition: a lit sentry plate held by hand, a 3, 4s | Has our plates |
| `shenzhen/装甲板.mp4` (Shenzhen RobotPilots) | 70 s | Dark room: a blue 3, a hero's large 1, a 4 | Has our plates |
| `shenzhen/近距离上下陀螺.avi`, `远处旋转平移.avi` | 14 s, 13 s | Engineer (2) only, very dark | False alarms only |
| `shanghaitech/test.avi` (ShanghaiTech) | 19 s | Infantry 4 only | False alarms only |
| `actor_thinker/*.mp4` (3 videos) | | Their own boxes burned in, a screen recording, a phone filming a broadcast | Not usable |

Seen on the sheets: version 8 finds the sentry, 3 and 1 in the first two. But on the dark engineer
videos it calls the 2 plates "3" or "sentry" in more than half the frames, and the ShanghaiTech 4 a
"3" in about a third: when the number cannot be read in the dark, it still picks one of ours.

Videos with version 8's boxes drawn on, for the two with our plates (`detections/`, git-ignored):
`tongji_demo_detected.mp4` (boxes in 544 of 687 frames) and `shenzhen_plates_detected.mp4` (1,567 of
1,684). Made with `python detect.py <video> --no-show`, after copying `装甲板.mp4` to the plain name
`shenzhen_plates.mp4`, because OpenCV cannot open Chinese file names on Windows.

## Fine-tuning on real footage (2026-12-14)

**Question.** How much does a little real footage add to the synthetic model? This is a side
test. The project's result stays "synthetic only"; `detect.py` keeps using version 8.

**Plan, written before training.**

- **Real training images:** development footage only (`tools/finetune_real.py make`, in
  `data/real/finetune/`, git-ignored), only images where every plate is a sentry, 1 or 3 with a known
  colour (the loss cannot skip ignored plates).
  - Whole recordings are split:
    - train: taber_outside1, taber_inside1, mixed_seen seq0002, **1,084 images**
    - val, which only chooses the epoch: taber_inside2, mixed_seen seq0006 + seq0037, **178 images**
  - mixed_seen holds frames copied from GKD and mixed_new: 85 development images that look like any
    test image (thumbnail correlation 0.8 or more) are left out.
- **Three models, two runs each:**

  | Run | Starts from | Trained on | Settings |
  |---|---|---|---|
  | `v8` | random | synthetic version 8 | as before, not retrained |
  | `ft_v8`, `ft_v8_seed1` | `v8`, `v8_seed1` | real train set | lr 0.0003, up to 30 epochs, stop after 8 without a better val loss |
  | `real_only`, `real_only_seed1` | random | real train set | lr 0.001, up to 80 epochs, stop after 15 |

  All use Model 1 Aug's random colour/zoom/tilt changes (tilt 30), as version 8 did. `real_only` is
  the control: without it, a gain could not be credited to the synthetic start.
- **Test footage, never trained on:**
  - QDU, three recordings by another team: **the cleanest test**
  - mixed_new: same collection as mixed_seen
  - GKD: training holds other frames of the same recordings, so it flatters the real-trained models
- **Metrics:** as everywhere, only images where every labelled plate is ours: AP, found, and false
  alarms at confidence 0.5 (`tools/finetune_real.py score`, writes `results/finetune_real.md`).
- **No changes after seeing the test scores:** settings, split and footage are fixed above. These
  runs do not count toward the main result.

**What happened while training.**
- `ft_v8` stopped at epoch 15 and kept epoch 7. `ft_v8_seed1` ran all 30 epochs.
- The first `real_only` run froze after about 45 minutes: Windows ran out of committed memory. It
  started 12 new loading processes every epoch, about 1.9 GB each, and other programs held about
  66 GB.
- It was deleted and both control runs were restarted with `--workers 4` (new option in
  `train_trial.py`: 4 loading processes kept for the whole run). The data, model and settings did
  not change. Epochs took 6 s instead of 35 s.
- Both control runs used all 80 epochs and were still improving a little at the end.

**Result** (`results/finetune_real.md`, two-run averages):

| Footage | | Synthetic only (`v8`) | Synthetic, then real (`ft_v8`) | Real only |
|---|---|---|---|---|
| QDU, cleanest (867 images, 1,784 plates) | AP | 1.000 | 1.000 | 0.999 |
| | found | 99.9% | 99.9% | 98.7% |
| | false alarms | 11 | **4** | 26 (7, 44) |
| mixed_new (1,040 images, 1,412 plates) | AP | 0.967 | **0.988** | 0.957 |
| | found | 89.8% | **96.5%** | 88.8% |
| | false alarms | 38 | 38 | 48 |
| GKD, flatters real-trained (75 images, 94 plates) | AP | 0.878 | **0.955** | 0.932 |
| | found | 76.1% | **93.7%** | 86.2% |
| | false alarms | 6 | 7 | 4 |

The two runs of each model agree closely, except the real-only false alarms on QDU (7 and 44).

**What it shows.**
1. **Synthetic first, then real, is best everywhere.**
   - On mixed_new it finds 6.7 points more plates than synthetic only, with no more false alarms.
   - On QDU, where every model finds nearly every plate, it has the fewest false alarms.
2. **Synthetic only matches 1,084 real images.**
   - Without any real image, `v8` is as good as or better than the same network trained on the real
     images alone, on footage the real images did not come from: QDU and mixed_new.
   - Only on GKD, whose recordings the real images share, is real-only ahead.
   - Caveat: the real-only runs were still improving at 80 epochs.
3. **QDU is too easy to separate the models on AP.** v8 already gets an AP of 1.000 there, so only
   false alarms can show a difference. The AP gain rests on mixed_new, which comes from the same
   collection as the training images, though from other sequences, with images that look like test
   frames removed.

## What version 8 misses on development footage (2026-12-15, to plan version 9)

`tools/missed_plates.py`: every plate v8 (first run) gives 0.5 or less, on development footage only
(1,566 plates). The sheets are `figures/examples/missed_v8_*.jpg` (real frames, never commit). Each
plate also shows what the fine-tuned model does with it. That model trained on most of these images,
so only the 178 validation images are a fair comparison. There, v8 missed 9 plates and the
fine-tuned model found 6 of them: too few to learn from. The misses themselves are the useful part.

**159 missed (10.2%).** Share of plates missed:

| | | Missed |
|---|---|---|
| Width | under 12 px | 42% |
| | 12–20 px | 20% |
| | 20 px and wider | 3–7% |
| Tilt in the picture | more than 35 degrees | 32% |
| | less than 35 degrees | 6–10% |
| Light bars | dim or off (brightest part under 100 of 255) | 22% |
| | brighter | 8–11% |
| Colour | unlit plates | 19% (41 of 218) |
| | red | 9% |
| | blue | 8% |

**v8 is unsure, not blind.** For 138 of the 159 it puts a box in the right place with the right
number, just below 0.5 (57 between 0.3 and 0.5). Only 21 get no box at all.

Seen on the sheets:
1. **Small, far plates** (8–15 px), mostly in dark rooms with bright lights nearby. Half of all
   misses. At 416 px input, partly a resolution limit.
2. **One unlit robot seen from the front**, about 25 near-identical frames of one recording. It has
   its own red tail light just below the plate and a light strip above it.
3. **Plates seen at a steep angle from above**: robots photographed from a raised camera or turning
   on a slope, the plate leaning 30–65 degrees in the picture. Our renders only look down by at most
   15 degrees.
4. A few in very bright scenes with white floors, and some plates partly behind objects.

**For version 9.** Points 2 and 3 are what whole dummy robots give naturally: the robot's own lights
next to its plates, unlit robots, and robot bodies that can be seen from above and lean as a whole.
Point 1 is not a generator problem. This uses development footage only, which our rules allow.

## Version 9: referee-system lights on the robots (plan approved 2026-12-15)

**Goal set by the user (2026-12-15):** a synthetic-only model as good as the best open-source
RoboMaster detectors, or at least as good as our fine-tuned model (v8 + real footage). It is
compared with them in the section "Open-source RoboMaster detectors compared". The rule below
still decides version 9 on development footage only.

We decided not to render whole robots: there are too many robot shapes. Instead, version 9 adds the
lights that every robot is required to carry, placed where the rules and other teams put them. All
of it is drawn **without a label**, so the model learns that a light next to a plate is not a plate.

**What the rules say**: 2027 University Series Robot Specification Manual V1.0.0 (20261028),
§3.5 and §3.8. It is on the BBS rules hub, https://bbs.robomaster.com/wiki/20204847/1969149, not on
robomaster.com. The FI02 and LI01 module guides were also used.
- **Light Indicator Module (LI01)**: one each on the heavy, infantry and sentry robots.
  - It is unchanged: a horizontal bar, 285 × 50 × 85 mm, with a long front light strip and a short
    top light at each end. It shows the team colour, HP, buffs and offline state (yellow).
  - **The only hard rule is S116**: the line between the left and right auxiliary lights must be
    parallel to the ground (the bar is level). Being fully visible from 45 degrees up and down from
    at least one side is a recommendation only.
  - It may be mounted "on a suitable position on the robot". In 2027 there is no rule that it sits
    on the armor frame, no minimum height and **no "highest point" rule for the sentry**. Older
    manuals had those: 2023 S89–S91, 2025 S128–S129.
- **RFID Interaction Module (FI02)**: one each on the heavy, infantry and sentry robots.
  - It is a 122 × 106 × 18 mm box screwed to the chassis "at an appropriate distance from the
    ground" (it reads cards within 100 mm). It has an LED strip along each of its four edges:
    steady or flashing red/blue when working, white after a card, yellow on a warning.
  - **S146**: it must stay inside the rectangle formed by the armor modules.
  - I first thought it was out of sight. The user pointed out that it often sits under an armor
    plate and looks like a horizontal light.
  - A contact sheet of the area below 144 plates on development footage (taber + mixed_seen; real
    frames, kept in the scratchpad, not committed) confirms it. Under many front plates there is a
    short horizontal strip in the team colour, centred under the plate, about half to three
    quarters of the plate's width, close to the floor. It often lights a large patch of floor below
    the robot.
  - A light bar above the robot is also often visible: team colour, white or orange.
- **Speed Monitor Module**: a small box at the gun's muzzle with LED strips.
- The armor modules become dot-matrix screens in 2027. Our footage is older, so this is ignored.

**Changes** (each one is its own `--features` name, so it can be switched off):
1. `lightbar`: render DJI's **official CAD of the LI01** in Blender (`tools/render_lights.py`).
   The STEP files come from the robomaster.com product pages for LI01 and FI02 and are converted
   with `tools/step_to_stl.py`.
   - It is rendered at every 10 degrees of turn and the same camera tilts as the plate renders.
   - The plain render and the light mask are separate, so the generator adds the light colour and
     the same glow and blur as the plate bars. `place_robot` draws it in 3D with the robot's plates:
   - on 75% of robots, always level, in one of these places:
     - above one random plate, 0–10 cm over its top edge (55%)
     - on top of the robot, centred, 15–45 cm above the plates (30%)
     - at mid-height on the robot's side (15%)
   - the same choices for every type, including sentry, since 2027 has no sentry rule
   - colour: team colour 85%, yellow 10%, off 5%; off on unlit robots, sometimes yellow
2. `rfid`: DJI's official CAD of the FI02 (four edge light strips), under the chassis, centred below one
   plate, 2–6 cm above the floor and 0–10 cm inward of the plate, so it is seen nearly edge-on as a
   short horizontal strip. It is on 60% of robots, in the team colour (yellow 5%), and off on unlit
   robots. Under 70% of them there is a soft patch of the same colour on the floor below (drawn in
   2D). The ranges are wider than what the sheet shows.
3. `muzzle`: the speed monitor, a small box with light panels (no CAD found), at gun height on
   25% of robots. It is weak evidence, so
   keep it rare.
4. `loose`: 10% of plates drawn on their own again, upright like before version 6 (the
   `mount` placement), never lying down or held.
5. `steep`: new plate renders with the camera looking down 35 and 45 degrees (`data/plates/renders_steep`;
   25 degrees already existed). Together with 25, they make about 15% of robots (shares 0.06 each),
   for the plates seen from above.
6. `unlit30`: unlit robots from 20% to 30%.

`--features v9` is version 8's set (`v6 shutter lamps icons`) plus these six.

**Rule, written before training.** Two runs (seeds 0 and 1), averaged, scored the same way as
version 8 (`tools/eval_real.py score`: development footage, dev and dev_mixed, OURS counting,
confidence 0.5). Version 9 replaces version 8 only if all three hold:

| Two runs, average | Version 8 | Needed |
|---|---|---|
| Real footage, average AP | 0.939 | at least 0.93 |
| Real plates found | 89.5% | more than 89.5% |
| Real false alarms (confidence 0.5) | 52 | at most 52 |

The final model is frozen on 2026-12-16 whatever happens.

**Result (2026-12-15): rejected; version 8 stays.** Data: synth9 (20,000 / 1,000, seeds 51 / 50),
synth9_dark and synth9_black (2,000 / 200 each, seeds 53 / 52 and 55 / 54), synth8_empty reused.
Two runs, trained locally (about 143 minutes each, all 40 epochs). The first attempt was killed at
epoch 6 when the session that started it closed (logs `runs/logs/train_v9*_killed.log`); both
runs were restarted from scratch with the same settings. Mean of the two runs, dev + dev_mixed,
OURS, confidence 0.5:

| Measure | Version 8 | Version 9 | Needed | |
|---|---|---|---|---|
| Average AP | 0.939 | 0.957 | at least 0.93 | passes |
| Real plates found | 89.5% | 92.4% | more than 89.5% | passes |
| Real false alarms | 51.5 | 72 | at most 52 | **fails** |

Version 9 is better on AP and finds more plates, but raises about 40% more false alarms, so by
the rule it does not replace version 8. It was not scored on the test footage.

Larger input for version 9, as decided in "Larger input at test time": at 640 it has AP 0.954,
finds 96.3% of plates, with 118 false alarms. More false alarms than at 416, so it fails that
rule too.


| Commit | What |
|---|---|
| `5dab48b` | Version 2 generator frozen, before any model trained on it was scored |
| `e5a7f2c` | rmcv/armor added; blind groups set aside |
| `0225d20` | Version 3 generator and the rule for choosing a version, before it was scored |
| `42ee09d` | Version 3 chosen on development footage |
| `71099aa` | Final scoring on blind and held-out footage |
| after that | Leave-one-out runs, development footage only |
| `6ecaebb` | Version 4 generator and its rule, before it was scored |
| `85853d2` | Version 4 chosen on development footage |
| `1cd7405` | Version 5 generator and its rule, before it was scored |
| 2026-12-14 | Version 5 scored on development footage and rejected |
| `2cf4c36` | Version 6 generator and its rule, before it was scored |
| 2026-12-14 | Version 6 scored on development footage and rejected |

The first baseline scorings, earlier that day, came before `real_eval_log.csv` existed and
are not in it.

## Open-source RoboMaster detectors compared (2026-12-15)

**Question.** How do the best open-source armor detectors from Chinese university teams do on our real
test frames, scored exactly like our models? This is a side comparison. It changes nothing in the
generator or the rules.

**Models tested.** All weights were downloaded into `data/external_models/<repo>/` (git-ignored). None
of the repos' code was run: their pre- and post-processing was read as text and rewritten in
`tools/sota_compare.py`. Only their ONNX / OpenVINO IR files were loaded, with OpenVINO 2026.5 on the CPU.

| Name in tables | Repo, commit | Weight file | What it is |
|---|---|---|---|
| SZU 0526, SZU 0708 | Alliance-Algorithm/rmcs_auto_aim_v2 `4f43409` | `models/shenzhen-0526.onnx`, `shenzhen-0708.onnx` | Shenzhen University RobotPilots RM2024 model (yolov5 with 4 corners, 640 input): corners + colour (blue/red/dark/purple) + number (sentry, 1-5, outpost, base x2) |
| Tongji yolov5 | TongjiSuperPower/sp_vision_25 `bd9f5e7` (769 stars) | `assets/yolov5.xml` | Tongji's default detector. Same format as SZU, and its detections almost match SZU 0708: most likely the same weights in FP16 |
| Tongji yolo11 | same | `assets/yolo11.xml` | yolo11-pose, 640 input, 38 classes (colour x number x size) + 4 corners |
| Tongji yolov8 | same | `assets/yolov8.xml` + `assets/tiny_resnet.onnx` | yolov8-pose, 416 input, blue/red only; number from a small classifier on a crop. Tongji's readme credits its networks to SZU RobotPilots and USTB Reborn (gaoxinstudent/RM-Armor-Detect, yolov8-pose) |
| rm_auto_aim | chenjunnn/rm_auto_aim `f244d0e` | `armor_detector/model/mlp.onnx` | The classical baseline most teams start from: light-bar threshold + geometry, number by a small MLP. Default parameters (threshold 160) |
| armor-ulm 640, 416 | zz17360039377-sys/armor-ulm (commit in `armor-ulm/COMMIT`, 6 stars, published 2026-11-09) | `weights/armor-ulm-640.onnx`, `armor-ulm-416.onnx` | BIT 追梦 (Beijing Institute of Technology), added 2026-12-15 at Nathan's request: YOLO26 with YOLO-ULM (CVPR 2026) blocks; box + 7 vehicle classes + red/blue/gray + 4 corners. Its readme says part of its data was labelled with SZU RobotPilots' weights. Decoded as its docs/output-decode.md says: centred gray letterbox, per-class NMS 0.5, then drop a box mostly inside a better one |
| SZU 2026 v8n, v5n | SZURPVision/26_NNDeployment_Lib_and_Detection_Models `ccb5dfe` (2026-08-31, MIT) | `所有模型/onnx/Infantry-v8n-fp16-20260726-D1.8w-B16.onnx`; `所有模型/openvino/Infantry-v5n-fp16-20250725/Infantry-v5n-Release-20260725.xml` | Shenzhen RobotPilots' 2026 release, successors of SZU 0526. v8n (trained 2026-07-26, about 18k images by its name): yolov8-pose, 640x480 input (made for 1440x1080 cameras), channels-first 21 x 6300 = colour (blue/red/white/purple) + 9 numbers + 4 corners, score = best number score. v5n (2025-07-25): same 25200 x 22 rows as SZU 0526. Its detections are close to SZU 0526 but not the same. Both: centred letterbox, grey 124, RGB /255; purple dropped, NMS 0.2 on the corners' box, plates with a corner outside the image dropped; own threshold 0.5 (`detect.json`) |
| AT_NN coord / c2psa, 768x576 and 640 | PraySky1337/AT_NN_Detector `d7ceb26` (2026-06-12, AGPL) | `common/praysky_coord_noe2e_0331_{576x768,640x640}.onnx`, `praysky_c2psa_e2e_0228_{576x768,640x640}.onnx` | Actor&Thinker (Hebei University of Science and Technology), YOLO26n-pose, about 23,000 images; its credits thank NWPU WMJ and UPC RPS for datasets. Trained 2026-02-28 (c2psa) and 2026-03-31 (coord). NMS / TopK is inside the model: 30 rows of box, score, class (size x number, 12 classes), colour (blue/red/gray/purple), 4 corners. Centred letterbox, grey 114, RGB /255. The repo's own NPU deployment runs coord at 768x576; `preview.py` runs all four at threshold 0.25. All four were run (they are cheap) |
| ShanghaiTech SKD250526 | Astra-Whale/SHtech_auto_aim branch public-release-2026 `e0914de` (2026-09-07) | `asset/models/SKD250526.onnx` | ShanghaiTech's main AX650 model, 2025-05-26 by its name. Plain resize (no letterbox) to 640x512, RGB /255. 6720 x 21 rows: corners as grid offsets (decoded as their AXCL backend: raw x 2 x stride + cell corner), score, 8 numbers, red/blue (no unlit class), 2 sizes. Top 128, then a box is dropped if it overlaps a kept one at all. Own threshold 0.1. The repo has no label table; numbers read as 0 outpost, 1-5, 6 base, 7 sentry from its tracker code (see `tools/sota_compare.py`) |
| TUP opt-1208, opt-0527 | WUST-RM/awakening `7a0c4ba` (2026-07-21) | `model/opt-1208-001.onnx`, `model/opt-0527-001.onnx` | Both are TUP (Shenyang Aerospace University) YOLOX models that awakening ships. opt-0527-001 is byte-identical to TUP-InfantryVision-2022's file (May 2022); opt-1208-001 is TUP's 2023-season model (first in TUP-Vision-2023-Based on 2022-12-27). Decoded as awakening's `armor_infer.cpp` (Mode TUP): 416 centred letterbox, grey 114, BGR 0-255; 3549 x 21 = corner grid offsets, score, colour (blue/red/purple/none), 8 numbers; top 128, NMS 0.35 with corner averaging. awakening's own threshold 0.2. Its extra MLP number check and brightness colour check are not reproduced |

Not tested: SJTU CVRM2021 (ONNX, 2021). SMBU PolarBear's `armor_detector_openvino` only holds Git LFS
pointers. USTB's `best.pt` is a pickled PyTorch file from an unknown source and was not loaded. awakening's
`0526.onnx`, `0708.onnx` and praysky files are byte-identical (same git blob) to rmcs' SZU 0526 / 0708
and AT_NN's files, so they were not re-run; its radar models (Horizon BPU) and rune models were skipped.
SHtech's `SZU0526_fp32input_512x640_nopre_fixoutput.onnx` is a re-export of SZU 0526 and was skipped.

**What they were trained on.** No repo says. All were trained on real footage from their teams. The
datasets are not public, so it is **unknown whether they include our test frames.** TAber, GKD and
mixed_armor are public collections that RoboMaster teams pass around, so overlap is possible, and a
high score on dev, dev_mixed, gkd or mixed_new may partly be training data. QDU (2026) is newer than
the 2021-2025 weights, so for those it is the cleanest test here too. It may not be for the 2026 weights:
SZU 2026 v8n (July 2026), AT_NN (February-March 2026) and armor-ulm (November 2026) could postdate it.
Two more ties to these models:
- QDU labels were made by a model (unnamed), and mixed_armor corners were checked against "4 independent
  models" (unnamed). They may be among these detectors, which would flatter them.
- The labels mark light-bar ends, the same convention these models use.

**How they were run.** Each repo's own preprocessing: aspect-preserving resize, image pasted at the
top-left of a black square, RGB, /255. Each repo's own decoding: sigmoid objectness (yolov5) or best
class score (yolo11/yolov8), NMS at IoU 0.3. (These are the SZU 2024-25, Tongji and rm_auto_aim steps;
the later models' own steps are in the table above.) Detections were kept down to score 0.02, as for our models,
and mapped back to original pixels. Scoring was done with `E.match_frame` / `E.summarise` on the "OURS"
images in original pixels. Box IoU does not change under the letterbox scale and shift. **Check:** v8 run
this way gives exactly the numbers in `results/finetune_real.md` (qdu 1.000 / 99.9% / 10, mixed_new
0.967 / 90.0% / 36, gkd 0.881 / 78.7% / 7). Classes were mapped as follows:
- colour: blue → blue, red → red, dark → unlit
- number: sentry → sentry, 1 → 1, 3 → 3, everything else → a type that never matches

A box on one of our plates counts as found whatever its class.

**Results** (full tables in `results/sota_compare.md`; AP / found / false alarms at confidence 0.5;
ours = mean of two seeds):

| Model | dev | dev_mixed | heldout (gkd) | blind: qdu | blind: mixed_new | ms/frame |
|---|---|---|---|---|---|---|
| ours v8 | 0.918 / 83.0% / 11 | 0.959 / 90.1% / 40.5 | 0.878 / 76.1% / 5.5 | 1.000 / 99.9% / 11 | 0.967 / 89.8% / 38 | 5.7 GPU |
| ours ft_v8 | 0.973 / 95.7% / 9.5* | 0.997 / 97.8% / 26* | 0.955 / 93.6% / 7 | 1.000 / 100.0% / 4 | 0.987 / 96.5% / 37.5 | 5.7 GPU |
| ours real_only | 0.968 / 89.7% / 9.5* | 0.990 / 97.1% / 33.5* | 0.932 / 86.2% / 3.5 | 0.999 / 98.7% / 25.5 | 0.956 / 88.8% / 47.5 | 6.0 GPU |
| SZU 0526 | 0.956 / 94.3% / 11 | 0.983 / 98.7% / 139 | 0.974 / 96.8% / 8 | 1.000 / 99.7% / 4 | 0.982 / 99.1% / 126 | 46 CPU |
| SZU 0708 (= Tongji yolov5) | 0.915 / 83.0% / 12 | 0.975 / 94.5% / 91 | 0.942 / 88.3% / 6 | 0.999 / 99.6% / 16 | 0.980 / 96.1% / 65 | 23 CPU |
| Tongji yolo11 | 0.950 / 83.7% / 9 | 0.977 / 92.6% / 47 | 0.938 / 89.4% / 9 | 0.987 / 98.9% / 23 | 0.974 / 92.2% / 94 | 15 CPU |
| Tongji yolov8 | 0.871 / 85.8% / 10 | 0.852 / 81.3% / 81 | 0.962 / 97.9% / 10 | 0.997 / 99.3% / 9 | 0.855 / 82.6% / 82 | 13 CPU |
| rm_auto_aim | 0.199 / 19.9% / 0 | 0.277 / 27.8% / 3 | 0.096 / 9.6% / 0 | 0.947 / 94.7% / 0 | 0.433 / 43.3% / 5 | 3.7 CPU |
| armor-ulm 640 | 0.857 / 73.0% / 6 | 0.916 / 85.6% / 43 | 0.918 / 84.0% / 7 | 1.000 / 100.0% / 28 | 0.938 / 93.1% / 110 | 55 CPU |
| armor-ulm 416 | 0.900 / 80.1% / 11 | 0.915 / 84.5% / 62 | 0.925 / 86.2% / 8 | 0.999 / 99.4% / 11 | 0.940 / 92.6% / 131 | 30 CPU |
| SZU 2026 v8n | 0.953 / 95.7% / 21 | 0.972 / 95.8% / 90 | 0.978 / 98.9% / 12 | 1.000 / 100.0% / 7 | 0.969 / 97.6% / 154 | 38 CPU |
| SZU 2026 v5n | 0.954 / 91.5% / 9 | 0.981 / 97.9% / 70 | 0.974 / 98.9% / 11 | 1.000 / 99.6% / 1 | 0.979 / 98.0% / 110 | 32 CPU |
| AT_NN coord 768x576 | 0.955 / 91.5% / 9 | 0.958 / 94.2% / 52 | 0.962 / 100.0% / 12 | 1.000 / 100.0% / 0 | 0.949 / 94.5% / 77 | 42 CPU |
| AT_NN coord 640 | 0.957 / 92.2% / 7 | 0.964 / 94.6% / 47 | 0.968 / 98.9% / 9 | 1.000 / 100.0% / 0 | 0.957 / 94.3% / 74 | 39 CPU |
| AT_NN c2psa 768x576 | 0.964 / 89.4% / 8 | 0.965 / 91.0% / 57 | 0.963 / 95.7% / 13 | 1.000 / 99.8% / 4 | 0.957 / 93.3% / 82 | 38 CPU |
| AT_NN c2psa 640 | 0.958 / 90.8% / 14 | 0.966 / 91.3% / 56 | 0.964 / 97.9% / 10 | 1.000 / 99.3% / 3 | 0.960 / 92.1% / 71 | 35 CPU |
| SHtech SKD250526 | 0.847 / 80.1% / 8 | 0.764 / 67.4% / 15 | 0.919 / 84.0% / 3 | 0.988 / 90.1% / 0 | 0.828 / 74.6% / 25 | 33 CPU |
| TUP opt-1208 | 0.880 / 87.9% / 24 | 0.879 / 84.7% / 128 | 0.941 / 94.7% / 14 | 0.994 / 98.4% / 5 | 0.976 / 96.5% / 81 | 8.7 CPU |
| TUP opt-0527 (2022) | 0.914 / 92.2% / 21 | 0.882 / 83.6% / 128 | 0.949 / 95.7% / 12 | 0.994 / 99.2% / 16 | 0.980 / 96.7% / 102 | 8.4 CPU |

\* trained on these recordings (fine-tune split), not a test number.

**What it shows.**
- The best open-source network, SZU 0526, finds more plates than our synthetic v8 everywhere:
  - mixed_new: 99.1% against 89.8%
  - gkd: 96.8% against 76.1%
  - dev: 94.3% against 83.0%

  It also has 2 to 3 times the false alarms on the mixed footage (126 against 38 on mixed_new). By AP
  it is ahead of v8 on dev, dev_mixed, gkd and mixed_new, and the same on QDU (both 1.000).
- Our synthetic-only v8 is level with the 2024-25 networks on QDU, and close to SZU 0708, Tongji yolov5
  and yolo11 on mixed_new (AP 0.967 against 0.974-0.980). Its 416 input runs 3-8 times faster than
  their CPU timings, but GPU and CPU are not a fair speed comparison.
- ft_v8 (synthetic + a little real footage) matches or beats every external model on QDU and
  mixed_new by AP, with far fewer false alarms than SZU 0526. It trails SZU 0526 on gkd (0.955 against
  0.974).
- Colour and number are nearly always right for every network once a plate is found (95-100%). The
  exceptions are Tongji yolov8's crop classifier (79-93% on numbers), the TUP models (58-93% on
  numbers, 83-100% on colour) and SKD250526 (91-99% on numbers).
- armor-ulm, the newest model here (November 2026), scores below SZU 0526 everywhere and below our v8
  on dev, dev_mixed and mixed_new by AP. It is above v8 on gkd (0.918-0.925 against 0.878). Its 640
  and 416 weights do about the same. With SZU 2026 and AT_NN it is one of the few external networks that
  also mark gray (unlit) plates.
  Its training data is unknown and newer than QDU may be, so QDU is not certainly unseen for it.
- The 2026 networks (added later the same day):
  - SZU 2026 v8n finds the most plates on dev (95.7%, same as ft_v8) and has the best gkd AP (0.978).
    But it raises the most false alarms on mixed_new of any model (154). SZU 2026 v5n is close to
    SZU 0526 everywhere, with fewer false alarms (110 against 126 on mixed_new; 1 against 4 on QDU).
    Neither beats SZU 0526 clearly.
  - The four AT_NN models find every QDU plate with 0-4 false alarms (the cleanest QDU result here),
    and 96-100% on gkd. On mixed_new they are slightly below v8 by AP (0.949-0.960 against 0.967)
    while finding more plates (92-95% against 90%). Input size and variant barely matter.
  - ShanghaiTech SKD250526 is the weakest network: it finds 67-84% outside QDU, though with few false
    alarms. It has no unlit class.
  - The TUP YOLOX models from 2022 still reach AP 0.976-0.980 on mixed_new, above our v8. mixed_armor
    was gathered from 2021-2025 footage, so TUP may well have trained on some of it. They usually call
    our sentry plates another number, so their number accuracy is only 58% on QDU. At awakening's
    threshold 0.2 they raise 160-290 false alarms on the mixed footage.
  - None of the new models beats ft_v8 on QDU or mixed_new by AP. On gkd, SZU 2026 v8n/v5n and
    SZU 0526 are ahead of it (0.974-0.978 against 0.955).
- The classical rm_auto_aim almost never raises a false alarm but finds few plates with default
  settings: 94.7% on QDU, 10-44% elsewhere. A fixed brightness threshold of 160 does not suit most of
  this footage, and it cannot see unlit plates.
- At each repo's own working threshold (0.7 or 0.8), found drops (by 1 point on QDU, up to 20 on dev)
  and false alarms roughly halve. Tongji yolo11 at 0.8 finds only 70% on QDU, because its scores run lower.
  The later repos run lower thresholds (SZU 2026 0.5, AT_NN 0.25, TUP via awakening 0.2, SKD 0.1): there
  found rises a few points and false alarms grow, to 1.5-2 times for AT_NN and TUP.

**Caveats.**
- Unknown training data: a high external score on public footage may be memory, not skill.
- Almost every false alarm of every model is far from any labelled plate. On mixed_new about half of
  the external false alarms are boxes that 2 or more other external models also mark (SZU 0708 and
  Tongji yolov5 count twice there), so some may be plates the labels missed. No frames were looked at
  to check.
- Their timings are OpenVINO on the CPU (their usual target is an Intel NUC); ours are PyTorch on the
  RTX 4060 Ti while another training job used it.
- QDU labels came from an unnamed model, so QDU may favour whichever detector made them.

## Larger input at test time (plan written 2026-12-15, before scoring)

**Why.** Half of what v8 misses on development footage is plates under 12 px wide (section "What
version 8 misses"). The strongest open-source model (SZU) reads frames at 640 px; ours at 416. Our
models are fully convolutional, so the same weights can read a larger frame without retraining.
Plates then look bigger to the model than in training, which may also cost something.

**How.** `tools/eval_real.py score --size <s>` letterboxes the frames to s instead of 416. Sizes
tried: 512, 640. Model: v8 (seeds 0 and 1). Development footage only (dev + dev_mixed, OURS,
confidence 0.5), scored the same way as everything else.

**Rule, written before the scores.** A larger size replaces 416 only if, averaged over the two runs,
its average AP is at most 0.01 below 416's, it finds more real plates, and it has no more false
alarms. If both pass, the one finding more plates wins. The chosen size is then used for every
model (v8, v9, fine-tuned) on the test footage, with 416 also reported. Speed at each size is noted.

**Result (2026-12-15).** v8, mean of the two runs, dev + dev_mixed, OURS, confidence 0.5 (416 gives
exactly the earlier numbers, so `--size` changes nothing at the default):

| Size | Average AP | Real plates found | False alarms |
|---|---|---|---|
| 416 | 0.939 | 89.5% | 51.5 |
| 512 | 0.942 | 92.8% | 71 |
| 640 | 0.941 | 95.2% | 83.5 |

**Decision: stay at 416.** Both larger sizes find many more plates (640 finds about as many as the
best open-source model on dev, 94.3%), but each brings more false alarms, which the rule does not
allow. The average AP barely moves: the larger frame trades false alarms for found plates rather
than being better overall. The same rule will be applied once more to version 9 at 640, since
version 9 is meant to cut false alarms; that is decided here, before version 9 is scored.

## Unlabelled plates in the development footage (plan written 2026-12-15, before re-scoring)

**Why.** `tools/false_alarms.py` draws the false alarms version 9 has and version 8 does not
(77 after leaving out floor reflections). Looking at them, the user saw that most are **real armor
plates the labels leave out**, mostly a robot's second plate seen almost edge-on. In 74 of those 77
frames version 9 found the labelled plate as well. So part of version 9's "extra false alarms" is
version 9 finding plates. This was noticed **after** version 9 was scored and rejected, so
everything below is a change made after seeing a result, and is reported as one.

**What changes.** Only the development footage (dev, dev_mixed). The test footage and the label
files are not touched. A separate list, `data/real/robot_cameras/unlabelled_plates.json`, holds
real plates the labels leave out. With `tools/eval_real.py score --unlabelled`, a box on one of
them (IoU at least 0.2, as for ignored plates) counts neither as found nor as a false alarm. The
frames stay in the OURS count, and "plates found" does not change, because these plates are not
added as plates to find. Results are kept under `dev+unl` and `dev_mixed+unl`; the old numbers stay.

**How the list is made** (`tools/unlabelled_plates.py`):
1. Candidates: every false alarm above 0.5 of all four runs (v8, v8_seed1, v9, v9_seed1) on the
   development OURS frames, merged when two overlap (IoU over 0.3) in the same frame.
2. They are shuffled and drawn with only a number (`figures/unlabelled/cand_<n>.jpg`, real frames,
   never committed), so whoever judges them cannot tell which model found which.
3. Claude marks each one `plate` (clearly an armor plate: two light bars with a panel between, or
   an unlit plate, any colour or number, including other robots' types) or `no`. **Unsure counts
   as no.** The marks go in `data/real/robot_cameras/unlabelled_verdicts.txt`; the review sheets
   (`figures/unlabelled/review_<n>.jpg`) show them so the user can overturn any.
4. Score v8, v8_seed1, v9 and v9_seed1 again with `--unlabelled`.

**Rule, written before re-scoring.** The same three measures as version 9's rule, with version 8's
numbers recomputed under the new list (mean of two runs, dev + dev_mixed, OURS, confidence 0.5).
Version 9 replaces version 8 only if its average AP is at least version 8's minus 0.01, it finds
more plates than version 8, and it has no more false alarms than version 8 (rounded up).

**The list (2026-12-15).** 145 candidates; Claude marked 45 as real plates (in 45 frames) and 100
as not, of which 15 were unsure. Almost all 45 are a robot's side plate seen nearly edge-on, next to
the labelled front plate. By run, unblinded afterwards: v8 19 of its 53 false alarms, v8_seed1 20 of
50, v9 28 of 73, v9_seed1 23 of 71. So version 8 was charged for unlabelled plates too, nearly as
often. Marks: `data/real/robot_cameras/unlabelled_verdicts.txt`; review sheets
`figures/unlabelled/review_<n>.jpg` (green = marked plate).

**Result: version 9 still rejected.** Mean of two runs, dev + dev_mixed, OURS, confidence 0.5:

| Measure | Version 8 | Version 9 | Needed | |
|---|---|---|---|---|
| Average AP | 0.943 | 0.962 | at least 0.933 | passes |
| Real plates found | 89.5% | 92.4% | more than 89.5% | passes |
| Real false alarms | 32 | 46.5 | at most 32 | **fails** |

Per run (AP / false alarms): v8 dev 0.925 / 5, dev_mixed 0.960 / 29; v8_seed1 0.925 / 10,
0.963 / 20; v9 0.951 / 6, 0.981 / 39; v9_seed1 0.944 / 6, 0.970 / 42. Both versions lose about a
third of their false alarms; version 9 still has about 15 more, nearly all in mixed_seen.

## Version 10: fewer unlit plates, and only readable ones (plan approved 2026-12-15)

**Why.** With the unlabelled plates left out, version 9's extra false alarms per run are: called
"unlit" in empty dark areas +7, floor reflections +4.5, half-plate boxes on labelled plates +4.5,
faces, lamps and screens +5 (some overlap). `tools/compare_unlit.py` puts synthetic and real
(development) unlit plates side by side: every real unlit plate has a readable number or icon
(contrast inside the label, grey 95th minus 5th percentile: median 84, none under 30; at 416 px the
1st / 5th percentile is 28 / 34), but a quarter of the synthetic ones are featureless dark smudges
(median 44, 25% under 30), and they are smaller (median 24 px against 49). Labelling smudges as
plates teaches the model to call dark patches unlit plates. The user also set unlit plates as the
lowest priority: an unlit robot is out of the match and only must not be shot.

**What changes** (`--features v10`, everything else as version 9):
1. `unlit30` removed; `unlit10`: unlit robots 10% (version 8: 20%, version 9: 30%).
2. `readable`: unlit robots get more light (the sticker's level at least 0.2 instead of 0.12), and
   after the image is finished an unlit plate with contrast under 30 inside its label is drawn but
   not labelled. In a 300-image test, 12 of 52 unlit plates lost their label (mostly smudges, two
   faded grey stickers), and unlit plates were 6.5% of the labelled plates.

Data: synth10 (20,000 / 1,000, seeds 61 / 60), synth10_dark and synth10_black (2,000 / 200 each,
`v10 faint` and `v10 faint black`, seeds 63 / 62 and 65 / 64), synth8_empty reused. Training as
version 9: `tools/train_trial.py --version regular --models model1_aug --epochs 40 --patience 6
--tilt 30 --workers 12`, runs v10 (seed 0) and v10_seed1 (seed 1).

**Rule, written before training.** Scored as in "Unlabelled plates in the development footage"
(`--unlabelled`, dev + dev_mixed, OURS, confidence 0.5, mean of two runs). Version 10 replaces
version 8 only if all three hold:

| Two runs, average | Version 8 | Needed |
|---|---|---|
| Average AP | 0.943 | at least 0.933 |
| Real plates found | 89.5% | more than 89.5% |
| Real false alarms | 32 | at most 32 |

The list of unlabelled plates was made from the false alarms of versions 8 and 9 only, so any
other unlabelled plate version 10 finds still counts against it: the test is, if anything, harder
for version 10. If it fails, version 8 stays, and the model is frozen on 2026-12-16 either way.

**Data as made.** Main set: 42,433 labelled plates, 8.2% unlit (version 9: 27.8%); 786 unlit plates
dropped as unreadable (20 in the dark set, 24 in the black set). `tools/show_synth.py 10` draws
12 training images and 27 kept against 27 dropped unlit plates (`figures/synth10/`). The contrast
measure is rough: a few kept plates are blurs that pass because an edge or bright background sits
inside the box, and a few dropped ones are readable plates just under 30. Both runs trained the full
40 epochs (141 minutes each).

**Result (2026-12-15): version 10 fails; version 8 stays.**

| Two runs, average | Version 8 | Version 9 | Version 10 | Needed |
|---|---|---|---|---|
| Average AP | 0.943 | 0.962 | 0.960 | at least 0.933 |
| Real plates found | 89.5% | 92.4% | 92.4% (94.0, 90.9) | more than 89.5% |
| Real false alarms | 32 (34, 30) | 46.5 (45, 48) | **63.5 (54, 73)** | at most 32 |

Per split (OURS, `--unlabelled`): v10 dev AP 0.957 / 13 false alarms, dev_mixed 0.975 / 41;
v10_seed1 dev 0.939 / 10, dev_mixed 0.968 / 63.

Where the false alarms are (same breakdown as for version 9; runs v8, v8_seed1 / v9, v9_seed1 /
v10, v10_seed1):

| | Version 8 | Version 9 | Version 10 |
|---|---|---|---|
| called unlit | 2, 0 | 5, 11 | 3, 2 |
| called blue | 17, 22 | 27, 24 | 34, 47 |
| called red | 15, 8 | 13, 13 | 17, 24 |
| beside a plate | 7, 7 | 8, 7 | 12, 16 |
| just above a plate | 1, 3 | 5, 5 | 13, 7 |
| just below a plate | 14, 12 | 12, 23 | 17, 21 |
| on / overlapping a plate | 2, 0 | 7, 4 | 2, 11 |
| far from any plate | 10, 8 | 13, 9 | 10, 18 |

What it shows: the unlit change did what it was meant to. False "unlit" plates fell from 8 a run
to 2.5, the same as version 8, and plates found stayed at version 9's level. But false alarms
called blue or red rose (blue 17–22 in version 8, 34–47 in version 10), in every place around the
plates. The two seeds differ by 19, so part of the rise may be noise, but even the better run (54)
is far over 32. Some may be real plates the list leaves out (it was made from versions 8 and 9
only); even if every "beside" and "on/overlapping" one were, version 10 would still have about 43.
So the lit false alarms that came in with version 9's other changes (light bars, RFID, muzzle,
loose plates, steep angles) are the remaining problem, not unlit plates.

**Version 10's new false alarms, by eye (not blind).** `tools/false_alarms.py --pair v9 v10
--unlabelled` draws the 86 false alarms v10 or v10_seed1 had that the v9 run of the same seed did
not (`figures/examples/fa_v10_<n>.jpg`). Looked at with run names shown, about 34 look like real plates
the labels miss (side plates nearly edge-on, a second plate beside the front one; `--pick` draws them
again as `fa_v10_picked_<n>.jpg`), 11 are floor reflections, 18 are office things (faces, hands, bags,
boxes), and 22 are arena lights, walls, dark patches and frame edges.

### Unlabelled plates, round 2 (plan written 2026-12-15, after the version 10 result, before re-judging)

**Why.** The round 1 list came from the false alarms of versions 8 and 9 only, so real plates that
only version 10 finds still count against it (said in advance in the rule above). The judge of round 1
(Claude) has now seen version 10's false alarms with run names and an opinion, so cannot judge them
blind.

**What.**
1. Round 1 is kept as it was: `unlabelled_{candidates,verdicts,plates}_round1.*` in
   data/real/robot_cameras, sheets in figures/unlabelled/round1/.
2. `tools/unlabelled_plates.py collect` again, now over the false alarms of v8, v9 and v10 (both
   seeds each), merged and shuffled the same way, sheets with numbers only.
3. A fresh judge (a new agent with none of this conversation, told only the round 1 rule for what
   counts as a plate, and allowed to open only the candidate sheets) judges every candidate, old and
   new mixed together. Unsure counts as no, as in round 1.
4. `decide` writes the new list. How often the two judges agree on the round 1 candidates is reported.
5. v8, v9 and v10 (both seeds) are scored again with `--unlabelled` on dev + dev_mixed.

**How it is read.** The round 1 result for version 10 (fails) stays recorded above. Round 2 is a
second measure that treats all three versions the same; it is reported beside round 1, comparing
version 10 with version 8 under the same list: AP at least version 8's minus 0.01, plates found more
than version 8's, false alarms no more than version 8's. This comparison was written after seeing
round 1, so it is weaker evidence than a rule written before training; which model to freeze stays
the user's decision.

**Result (2026-12-15).** 208 candidates (v8 and v9 give the same 53 / 50 / 73 / 71 as in round 1).
The fresh judge called 37 plates, 171 no, and said it answered no whenever a box beside a labelled
plate could be that plate's edge. On the 145 round 1 candidates the two judges agree on 123 (85%):
20 that round 1 called plates are now no (mostly the judge's own "hard to call" list), and 2 the
other way. Real plates among each run's false alarms: v8 15 / 53, v8_seed1 14 / 50, v9 15 / 73,
v9_seed1 15 / 71, v10 24 / 80, v10_seed1 18 / 91. So version 10 does find more real plates the
labels miss, but far fewer than the 34 picked by eye above.

Scores with the round 2 list (rows of `real_eval_log.csv` with `+unl` from 20:19 on 2026-12-15;
earlier `+unl` rows are round 1):

| Two runs, average | Version 8 | Version 9 | Version 10 | Version 10 needs (against version 8) |
|---|---|---|---|---|
| Average AP | 0.949 | 0.964 | 0.964 | at least 0.939 |
| Real plates found | 89.5% | 92.4% | 92.4% (94.0, 90.9) | more than 89.5% |
| Real false alarms | 37 (38, 36) | 57 (58, 56) | **64.5 (56, 73)** | at most 37 |

Round 2 agrees with round 1: version 10 finds more plates than version 8 but has far more false
alarms, and fails. Version 8 stays. The round 2 list is the one `--unlabelled` uses from now on.

**Check by the user (2026-12-15).** Looking at the 34 picked by eye (`fa_v10_picked_<n>.jpg`, round 1
numbering, redrawn with `--unlabelled --round1`), the user said 22, 23, 48, 49, 50, 53, 57, 59, 60, 61,
62, 78, 80, 81, 83, 85 are not plates, and 21 is a plate but at too steep an angle. The round 2 judge
said "no" to all 17 of these. Of the 17 the user did not name, the judge said plate to 12 (3, 4, 5,
10–15, 18–20) and no to 5 (9, 24, 42, 43, 55). So the eye-picks were too generous and the fresh judge
matches the user wherever both judged.

### Round 3: the user's corrections to the round 2 list (plan written 2026-12-15, before re-scoring)

**Why.** The user looked at every round 2 candidate (`figures/unlabelled/plate_<n>.jpg` and
`no_<n>.jpg`, with the judge's reason and no run names) and corrected the judge. The user knows the
robots and the footage, so the user's call wins where the two differ.

**The corrections** (round 2 candidate numbers, in `data/real/robot_cameras/unlabelled_verdicts_user.txt`;
the judge's file `unlabelled_verdicts.txt` is unchanged, and `decide` now reads the user's file over it):
- Real plates the judge called no: 10, 16, 18, 20, 33, 36, 48, 53, 59, 70, 75, 91, 107, 109, 112, 134, 162, 172.
- 66 and 124: real plates. The two labels of taber_outside1/0053 sit about 60 px (in 416 px space)
  below the robot, on the floor; the frames before and after are labelled correctly. A label error in
  one frame, so the boxes on the robot are excused, but the two misplaced labels still count as missed.
- A plate of a type we do not test: 17, 26, 63, 64, 69, 141, 142. Excused like a labelled plate with
  type −1 (IoU ≥ 0.2), not a false alarm.
- 82 and 140: the box is on the labelled plate itself. They stay "no", i.e. they still count as false alarms.

**What.** `decide` (62 of 208 candidates now excused, in 61 frames); then v8, v9 and v10 (both seeds)
scored again with `--unlabelled` on dev + dev_mixed. The round 1 and round 2 results above stay as
they were. Version 10 is compared with version 8 the same way as in round 2. The same caution applies:
this comparison comes after seeing the earlier results, and which model to freeze is the user's call.

**Result (2026-12-15).** Rows of `real_eval_log.csv` with `+unl` from 20:57 on 2026-12-15 (earlier
`+unl` rows are rounds 1 and 2). The excused boxes now among each run's round 2 false alarms:
v8 24 / 53, v8_seed1 24 / 50, v9 30 / 73, v9_seed1 29 / 71, v10 36 / 80, v10_seed1 31 / 91.

| Two runs, average | Version 8 | Version 9 | Version 10 | Version 10 needs (against version 8) |
|---|---|---|---|---|
| Average AP | 0.953 | 0.968 | 0.969 | at least 0.943 |
| Real plates found | 89.5% | 92.4% | 92.4% (94.0, 90.9) | more than 89.5% |
| Real false alarms | 27.5 (29, 26) | 42.5 (43, 42) | **52 (44, 60)** | at most 27.5 |

Per run, dev / dev_mixed AP and false alarms: v8 0.945 / 1, 0.960 / 28; v8_seed1 0.943 / 6, 0.963 / 20;
v9 0.967 / 3, 0.981 / 40; v9_seed1 0.955 / 2, 0.970 / 40; v10 0.971 / 7, 0.975 / 37; v10_seed1 0.960 / 4,
0.968 / 56. Plates found do not change (the list only excuses boxes).

All three rounds agree: version 10 finds more plates than version 8 but raises about twice its false
alarms, and fails. Version 8 stays. The round 3 list is the one `--unlabelled` uses from now on.

**82 and 140 checked.** In both frames the same run put two boxes on one large plate at the image
edge (IoU 0.86–0.95 and 0.60–0.68 with the label). The first counts as found and the second as a false
alarm. Model 1 has no NMS: `decode` keeps every 3x3 peak. This is rare: 1 of the 159 round 3 false
alarms of v8 and v10 (both seeds) is such a second box.

### Do the open-source detectors fire where ours do? (2026-12-15, at the user's request)

`python -I tools/fa_vs_sota.py` takes every round 3 false alarm of v8 and v10 (both seeds; dev +
dev_mixed), merges the same box from several runs into one spot, and checks each external model of
the section above for a box above 0.5 with IoU >= 0.3 there (cached detections in data/sota_cache; no
external code run). Related weights count as one team (9 teams). It draws `figures/fa_vs_sota/sheet_<n>.jpg`:
ours, then 7 external models side by side, most-agreed spots first.

- 110 spots: v8 29, v8_seed1 26, v10 44, v10_seed1 60 (the same counts the scorer gives).
- No other team fires on 78 of them. 1–2 teams fire on 15, and 3–7 teams on 17.
- Of v8's spots, 14 / 29 and 13 / 26 are shared with at least one team; of v10's, 18 / 44 and 26 / 60.
- Shared spots, looked at on sheets 1–3: mostly floor reflections of a robot's plate (we said we do
  not care about these), screens or stickers with a number, side plates at a steep angle, and
  plates of other types. External models fire on 2–18 of the 110 each (most: AT_NN c2psa 768, 18;
  Tongji yolov8, 17).
- Ours only, looked at on sheet 8: lights, bright strips and dim specks with no plate. These are the
  false alarms no team's real-trained model makes.

## Version 10 fine-tuned on real footage (plan written 2026-12-15, before training)

**Question (the user's).** How much does a little real footage improve version 10, and does it close
the gap to version 8's fine-tuned runs? A side test like "Fine-tuning on real footage" above. It does
not change the synthetic-only result.

**Exactly the ft_v8 recipe**, nothing changed:
- real train / val sets of `data/real/finetune/` as they are (1,084 / 178 images, development footage only)
- `ft_v10` starts from `runs/v10`, seed 0; `ft_v10_seed1` from `runs/v10_seed1`, seed 1
- lr 0.0003, up to 30 epochs, stop after 8 without a better val loss, Model 1 Aug changes with tilt 30
- the only difference is `--workers 4`, as for the real_only runs (same data, fewer loading processes)

**Scored** with `tools/finetune_real.py score` on QDU, mixed_new and GKD (test footage, never trained
on), with all earlier runs in the same table: v8, ft_v8, real_only, v10, ft_v10 (two seeds each). AP,
found and false alarms at confidence 0.5. Nothing is changed after seeing these scores.

**Result (2026-12-15).** `ft_v10` stopped at epoch 17 and kept epoch 8. `ft_v10_seed1` ran all 30 and
kept epoch 22. Two-run averages (`results/finetune_real.md`), AP / found / false alarms:

| Footage | v8 | v10 | ft_v8 | ft_v10 |
|---|---|---|---|---|
| QDU, cleanest | 1.000 / 99.9% / 11 | 1.000 / 99.9% / 11.5 | 1.000 / 100.0% / 4 | 1.000 / 100.0% / 3.5 |
| mixed_new | 0.967 / 89.8% / 38 | 0.978 / 93.1% / 44.5 | 0.988 / 96.5% / 37.5 | 0.991 / 97.1% / 38 |
| GKD (flatters real-trained) | 0.878 / 76.1% / 5.5 | 0.893 / 84.0% / 8.5 | 0.955 / 93.7% / 7 | 0.960 / 93.7% / 10.5 |

- Fine-tuning helps v10 as much as v8: on mixed_new it finds 4 more points of plates, with fewer
  false alarms (44.5 to 38). ft_v10 and ft_v8 are nearly level: ft_v10 is a little ahead on AP and
  found, and has 3.5 more false alarms on GKD.
- This is the first time v10 was scored on test footage. Synthetic-only v10 finds more plates than v8
  there too (mixed_new 93.1% against 89.8%, GKD 84.0% against 76.1%), with more false alarms, as on
  development footage. **Version 8 stays the synthetic-only model**: it was chosen by the rule on
  development footage, and switching after seeing test scores would be choosing on test data.

## Version 11 (proposed 2026-12-15, not approved yet)

From the user's look at synthetic images, and from the false alarms only our models make (see "Do the
open-source detectors fire where ours do?"). New `--features`; `--features v11` = version 10 +
`teamlights`, `colourglow` and `clutter` (`near` was dropped, see below). A 300-image trial is in
`data/synth11_try` (seed 7). Its sheets in `figures/synth11_try` are made by `tools/show_v11_idea.py`.
- `teamlights`. The user says the referee-system lights (light indicator, RFID) are always lit in the
  team colour. Version 9 made them yellow 10% / 5% of the time (the manual's offline and warning
  states) and sometimes off. Now they are always the team colour on lit robots and off on unlit
  ones. The light indicator's housing was rendered light grey (0.55) and now is drawn dark.
- `colourglow`. The user saw blue plates that look white or purple. Measured on development footage
  (pixels with saturation > 0.3 and value > 0.35 in each blue plate's box, median hue): real taber 94%
  blue, 5% cyan, 2% no colour; mixed_seen 96% / 3% / 0%. synth10 had 66% blue, 11% cyan, 16% no colour,
  7% other or purple.
  - Fix: blue LEDs are drawn blue, not violet (green 0.12–0.4, red 0.02–0.15 of blue). The
    blown-out "over" look gets LED gain 12–50 instead of 40–160, so the halo keeps its colour.
  - Trial: 83% blue, 5% cyan, 8% no colour. A first try with more green gave 49% cyan and was
    narrowed.
- `near`. Distractors next to the plates of 70% of robots, drawn on top of the robot, never on a
  plate (each plate's box + 20% kept clear). 1–4 per robot, 0.7–2.5 plate widths from a plate:
  - a lone bar shaped like a plate's bar
  - two bars that do not make a plate: unequal lengths, 25–60 degrees apart, too close or too far
  - a row of LED dots
  - shiny glints
  - a bright panel edge

  Bars, pairs and dots are in the team colour 80% of the time. The old distractors are anywhere in
  the image; these sit where the model looks.

  **Dropped from version 11 (same evening).** The user: the distractors wanted are not lights but
  "lines or boxes from white to black layered behind the plate". `near` stays in the code, off.

- `clutter` (replaces `near` in `--features v11`). Grey things, white to black, behind and around 75% of
  robots. They are drawn before the robot's plates, so plates sit on top. They reflect the room light
  and do not glow. They never touch another robot. Each robot gets 1–6, sized from its largest plate
  width W. 40% sit right behind a plate; the rest are anywhere within the robot's box ± W.
  Each kind copies false alarms on the development footage that no open-source detector shares
  (sheets 8, 10, 14 and 17 of `figures/fa_vs_sota`):

  | Kind | Share | What it is | Copies (spot #) |
  |---|---|---|---|
  | panel | 18% | 0.3–1.6 W panel; 80% have a contrasting edge strip | white edge of a dark panel (#55, #57), wall edge (#80) |
  | bar | 24% | rail, rod or frame edge, 0.8–5 W long | grey bar on a dark chassis (#59) |
  | stripes | 20% | grille or vent, 3–10 stripes | white grille (#81), striped metal (#102), window grilles (#101) |
  | frame | 10% | outline of a box, door or window | frames (#101) |
  | box | 10% | box seen from above at a slant; the top face is usually bright | white box on the floor (#60) |
  | cylinder | 10% | tube or motor, shaded across, with a highlight | grey cylinders (#83) |
  | gap | 8% | dark slit between two bright panels | dark gaps between bright panels (#99) |

  - Brightness is 50% bright, 30% dark, 20% mid. A fifth of the bright ones are lit by a spotlight,
    so they stay bright in a dark room.
  - 30% are out of focus. 60% get light falling off across them.
  - Each is logged in labels.json as `clutter: {kind, box, robot}`.
  - Trial: `data/synth11_try` again (300 images, seed 7, `--features v11`). Sheets:
    `figures/synth11_try/clutter.jpg` (12 robots zoomed in, plain and marked) and `whole_clutter.jpg`.
    These are synthetic images only.
  - Only the development footage was looked at to design this. None of the test footage was used.
- `x5` (trial, the user's request): 5 times the clutter per robot (5–30), meant as a large change to
  see what happens.
  - A first try also had 5 times the light distractors. The user: "do less lights", so they are back
    to version 10 amounts.
  - Same evening, also on the user's word, `clutter` itself changed:
    - More grey to black: bright 25%, grey 45% (0.02–0.6 of the room light, near black to light grey),
      dark 30%. Before it was 50% / 20% / 30%. Contrasting edges and stripes can now be grey on black.
    - New kind `chips` (23% of shapes): 1–4 small grey rectangles about the size of a light bar
      (0.6–1.3 times the robot's bar length, 0.12–0.4 of it wide). 60% are lined up with the bars.
    - The other kinds were scaled down to make room (panel 14, bar 18, stripes 15, frame 8, box 8,
      cylinder 8, gap 6%).
  - Trial: `data/synth11x5_try` (300 images, seed 7, `--features v11 x5`): 13 clutter shapes per
    image on average. Sheets: `figures/synth11x5_try` (`TRY=data/synth11x5_try python tools/show_v11_idea.py`).

### Version 11 run (approved by the user 2026-12-15, late evening)

**What is trained:** `--features v11 x5`, which is version 10 plus `teamlights`, `colourglow`,
`clutter` and `x5`. The light distractors stay at version 10 amounts.

**Data:**
- synth11 train / val: 20,000 / 1,000 images, seeds 71 / 70.
- synth11_dark: 2,000 / 200 images, `v11 x5 faint`, seeds 73 / 72.
- synth11_black: 2,000 / 200 images, `v11 x5 faint black`, seeds 75 / 74.
- synth8_empty is reused.

**Training:** the same as version 10. `tools/train_trial.py --version regular --models model1_aug
--epochs 40 --patience 6 --tilt 30 --workers 12`. Two runs: v11 (seed 0) and v11_seed1 (seed 1).
The script is `runs/logs/gen_train_v11.ps1`.

**Rule, written before training.** Scored with round 3 of the unlabelled list (`--unlabelled`, dev
+ dev_mixed, OURS, confidence 0.5, mean of two runs). Version 11 replaces version 8 only if all
three hold:

| Two runs, average | Version 8 (round 3) | Needed |
|---|---|---|
| Average AP | 0.953 | at least 0.943 |
| Real plates found | 89.5% | more than 89.5% |
| Real false alarms | 27.5 | at most 27.5 |

The unlabelled list was made from the false alarms of versions 8, 9 and 10 only. Any other
unlabelled plate that version 11 finds still counts against it. If it fails, version 8 stays. The
model is frozen on 2026-12-16 either way. Test footage is scored only after this decision.

**Result (2026-12-16, 01:31).** Rows of `real_eval_log.csv` with `+unl_ours` from 01:30–01:31 on
2026-12-16. Plates found is out of the 1,566 OURS plates (141 dev + 1,425 dev_mixed).

| Two runs, average | Version 8 | Version 10 | Version 11 | Needed | Version 11 |
|---|---|---|---|---|---|
| Average AP | 0.953 | 0.969 | 0.944 | at least 0.943 | passes (just) |
| Real plates found | 89.5% | 92.4% | 86.8% (87.8, 85.8) | more than 89.5% | **fails** |
| Real false alarms | 27.5 | 52 | 46 (56, 36) | at most 27.5 | **fails** |

Per run, dev / dev_mixed AP and false alarms: v11 0.941 / 1, 0.957 / 55; v11_seed1 0.924 / 2,
0.954 / 34. Version 11 finds fewer plates than both version 8 and version 10 and raises more false
alarms than version 8. It fails; version 8 stays under the rule.

**Model 2 on version 11 (asked for by the user 2026-12-16, after Model 1 finished).** So that the
poster compares both models on the same data: `runs/logs/train_v11_model2.ps1`, the same data and
settings with `--models model2_aug`, runs v11_model2 (seed 0) and v11_model2_seed1 (seed 1). This
was asked for before the result above was known.

**Model 2 on version 11, result (2026-12-16, 03:20).** Both runs **crashed two epochs before the end**
(seed 0 in epoch 39, seed 1 in epoch 38 of 40) when the PC ran out of memory at 02:53: the lab side
experiments (`lab/`) were running next to the two training runs. The scores below are from the best
checkpoints saved before the crash (epoch 37 and epoch 36). The learning rate was already close to
0 there, so two more epochs would have changed little, but these are not full 40-epoch runs. They
were not retrained, because version 11 had already failed its rule.

| Model 2, version 11 | dev AP / found / false alarms | dev_mixed AP / found / false alarms |
|---|---|---|
| v11_model2 (seed 0, epoch 37) | 0.875 / 83.0% / 11 | 0.898 / 83.5% / 100 |
| v11_model2_seed1 (epoch 36) | 0.895 / 84.4% / 9 | 0.865 / 80.6% / 127 |

Two-run average over all 1,566 plates: 82.2% found, 123.5 false alarms (Model 1 on the same data:
86.8% and 46). After the crash, Model 2 on version 10 (`runs/logs/train_v10_model2.ps1`) trains one
seed at a time, with the same settings, to need half the memory.

**Model 2 on version 10, result (2026-12-16, 05:22; asked for by the user, for the poster).** Same
data and settings as Model 1 on version 10, with `--models model2_aug`. Two things differ from the
other Model 2 runs, both only to save memory: the seeds ran one after the other, and each used 8
image-loading processes instead of 12. Both runs stopped by themselves (no better validation loss
for 6 epochs): seed 0 at epoch 34, keeping epoch 28; seed 1 at epoch 31, keeping epoch 25. Scored
like every version (`--thresh 0.5 --unlabelled`, plates of our three types):

| Model 2, version 10 | dev AP / found / false alarms | dev_mixed AP / found / false alarms |
|---|---|---|
| v10_model2 (seed 0) | 0.931 / 87.9% / 9 | 0.954 / 92.4% / 92 |
| v10_model2_seed1 | 0.941 / 88.7% / 5 | 0.934 / 86.0% / 76 |

Two-run average over all 1,566 plates: 89.1% found, 91 false alarms (Model 1 on the same data:
92.4% and 52). Model 2 does much better on version 10 than on version 11 (82.2% found, 123.5 false
alarms), the same order as for Model 1. The two seeds differ a lot on the mixed footage (92.4%
against 86.0% found), so one run alone says little.

**Model 2 on version 8 (asked for by the user 2026-12-16, 12:30).** So that both models can be
compared on version 8, the data the frozen Model 1 was trained on: `runs/logs/train_v8_model2.ps1`,
the same data (synth8 + synth8_dark + synth8_black + synth8_empty) and settings as Model 1 on
version 8 (40 epochs, early stop after 6, tilt 30), with `--models model2_aug`. Runs v8_model2
(seed 0) and v8_model2_seed1 (seed 1), one after the other with 8 image-loading processes, as for
Model 2 on version 10. Scored on development footage only. This is a comparison for the poster,
not a choice: the frozen model stays Model 1 on version 8 whatever it shows.

**Model 2 on version 8, result (2026-12-16, 13:13).** Both runs stopped by themselves, much earlier
than on version 10: seed 0 at epoch 19, keeping epoch 13; seed 1 at epoch 21, keeping epoch 15
(version 10: epochs 34 and 31). Model 2's validation loss jumps a lot from epoch to epoch, so the
early stop (6 epochs without a better loss) can end a run that would still have improved; the rule
was the same for every run and was not changed. Scored like every version:

| Model 2, version 8 | dev AP / found / false alarms | dev_mixed AP / found / false alarms |
|---|---|---|
| v8_model2 (seed 0) | 0.850 / 76.6% / 6 | 0.903 / 81.2% / 50 |
| v8_model2_seed1 | 0.887 / 80.1% / 6 | 0.898 / 80.6% / 67 |

Two-run average over all 1,566 plates: 80.7% found, 64.5 false alarms, average AP 0.885 (Model 1
on the same data: 89.5%, 27.5 and 0.953). Model 2 is behind Model 1 on every version tried (8, 10
and 11), and by the most on version 8.

## Poster uses version 10 (decided by the user, 2026-12-16, 14:45)

The poster's charts, model walk-throughs and real-footage tiles are all drawn from the version 10
runs: Model 1 = `v10`, `v10_seed1`; Model 2 = `v10_model2`, `v10_model2_seed1`. Before this the
charts and tiles were version 7 and nothing was version 10. This does not change the frozen project
model, which stays version 8 (version 10 failed its rule against it: more plates found, about twice
the false alarms). Development footage only, as before; nothing new is scored for choosing anything.

- `tools/poster_figures.py`, `tools/poster_frames.py` and `tools/poster_steps.py` now default to
  `v10`. `measure` checks its totals against the stored scores of each run; runs from version 10 on
  store the score with unlabelled plates skipped (`dev+unl`), so that is what they are checked
  against. All four version 10 runs matched.
- Charts redrawn (`measure`, `losses`, `bars`, `confusion`, `widths`): real F1 0.944 / 0.914, type
  accuracy 0.995 / 0.990, PCK @ 3 px 0.914 / 0.867 (Model 1 / Model 2, two-run averages, 1,566 plates).
  The version 7 files are kept in `Report_Poster/figures_v7/`.
- Walk-through figures (`poster_steps.py`): synthetic validation picture `synth10/val/images/000577.jpg`,
  picked so both models find the same plates and Model 2 has a duplicate proposal to remove.
- Real-footage section (changed by the user, 15:00 and 15:20): four cases instead of nine tiles: correct
  near, correct far, wrong colour, wrong type. Each row is the whole frame, not zoomed (user's request), then
  the area around the plate with both models and the label drawn on, then a line of text. A white square on
  the whole frame marks the zoomed area; that square is my addition (`PAIR_SQUARE` in `tools/poster_frames.py`,
  set it to False for a bare frame). The zoomed area is moved to stay inside the frame, so a near plate can sit
  off centre. Candidates per category are in `runs/poster_frame_sheets/v10/` (`poster_frames.py find`, then
  `sheet`). The user picked by sheet and tile number: near = `correct_near_on_robot` 3, far = `correct_far` 32,
  wrong colour = `fail_wrong_colour` 35, wrong type = `fail_wrong_type` 1 (`PAIRS["v10"]`;
  `poster_frames.py pairs` writes the pictures). The first near sheet was almost all one hand-held sentry
  clip, so `correct_near_on_robot` was added (60 px or wider, that clip left out). The user judged none of the
  blur and glare candidates to be real blur or glare.
  `Report_Poster/real_footage_pairs.ps1` puts the cases on the slides.
- Labelled synthetic grid (15:30, asked for by the user): `tools/poster_labelled.py` draws validation pictures of
  `data/synth10` with each label on them (outline and corner dots of the light-bar corners, colour and type as
  text). Pictures are picked for variety by a fixed rule written at the top of the tool (1 to 3 labelled plates,
  each 16 to 150 px wide; shuffled with seed 0; then the picture adding the most unseen colour + type pairs),
  and the tool prints which files it used. `labelled_grid.png` (5 x 2, 900 pt) is on Layout B and Layout C,
  `labelled_grid_4x4.png` (820 pt) on slide 1. Synthetic only, so it may be shared.
- Layout C (slide 4, 15:30, asked for by the user: use the space left and right of the title, diagrams up and
  smaller, plates table smaller, to make room for real frames with detections). Built from Layout B by
  `Report_Poster/layout_c.ps1`; its header lists every move. The room made is a row across the bottom,
  3384 x 200 pt. Where that room goes was my choice: each change frees height in a different column, and a
  row along the bottom is the one place all of it adds up. The frames in it are a DRAFT:
  `poster_frames.py strip` takes the first 11 of a seeded shuffle of the 1,078 development frames with a
  plate of 20 px or wider, chosen without looking. `STRIP["v10"]` in the tool takes the user's own picks;
  `runs/poster_frame_sheets/v10/whole_frames.jpg` numbers the first 60 of the same shuffle to pick from.
  Several of them show people's faces; that is for the user to weigh before printing.
- Outline style changed (15:45, user: with both models drawn the same way, Model 1 hid Model 2 wherever they
  agreed). `draw_marks` in `tools/poster_frames.py` now draws Model 1 as a solid light blue line and Model 2 as
  a dashed orange line on top, so an outline both models share alternates blue and orange. The label is four
  white dots at its corners in the zoomed pictures, and is left off the row of whole frames. The candidate
  sheets in `runs/poster_frame_sheets/v10/` made before this keep the old style until `sheet` is run again.
- Row of real frames, robots only (15:45, user): `STRIP["v10"]` lists sheet numbers 1, 3, 5, 6, 8, 9, 14, 15,
  17, 18, 19: the first 11 of the seeded shuffle whose plate is on a robot, judged by eye. Skipped: 2, 4, 7,
  10, 11, 12, 13, 16 (plate held in a hand or stood on a desk). Both models are right on all 11.
- `Report_Poster/layout_c_cleanup.ps1`: puts the new pictures on every slide, rewords the key lines, and tidies
  section 2 of Layout C after the user rearranged it (table 620 pt wide, the five glow pictures in a column
  beside it with a name each, captions on one line, nothing overlapping).
- False detections marked (16:00, user: false detections are the largest problem on real footage, show one).
  `poster_frames.py find` now marks every detection that is a false alarm, with the same rule the scoring uses
  (`false_dets` mirrors `eval_real.match_frame`, including the unlabelled-plates list). Check: it counts 44 for
  Model 1 and 101 for Model 2 in the two runs drawn, the same as those runs' recorded scores (the poster's 52
  and 91 are the two-run averages). `poster_frames.py false` draws all 145 on one sheet, surest first
  (`runs/poster_frame_sheets/v10/false_detections.jpg`, real frames, local only).
- False-detection case on the poster (16:15): the user's pick, sheet number 22 (`mixed_seen/mixed_armor_000402`;
  the sheet counts from 0). Model 2 outlines a red-lit part under the robot, between its two plates, as a red 3
  (score 0.88); Model 1 has no false detection in that frame, and both models find the two real plates. It is
  the fifth entry of `PAIRS["v10"]`; to use another, change the sheet number there, run `poster_frames.py pairs`,
  then `Report_Poster/layout_c_false_swap.ps1` (it swaps the two pictures in place and rewords the row; edit its
  text first). Before the user chose, the row showed number 13 (my pick: both models outlining a plate's
  reflection in the floor as a red 1). Floor reflections are a common kind among the surest 60 (roughly 15 to
  19 of them by eye); this was not counted over all 145, so nothing on the poster says "most".
  The five whole frames also got a thin grey edge, because this frame's white wall ran into the white poster.
- Layout C polish (16:00, user: apply their boxes and lines to the whole poster).
  `Report_Poster/layout_c_polish.ps1` moves and restyles shapes in place (it does not rebuild the slide):
  one line style everywhere (navy, 2 pt); upright lines between the four columns and a line above the row of
  real frames; a line between the two model walk-throughs, above "3 Training" and above "5 On real footage";
  boxes around the title, the glow pipeline and the conclusion. Section 5 now has five rows (near, far, false
  detection, wrong color, wrong type) with 180 pt pictures. Spelling made American on that slide and in the
  loss charts (color, center, labeled), plus "perform", "Blender", "a CNN that works on". Slides 1 and 3 were
  left as they were. The notes slide's section 5 describes the five cases.
- Results rearranged and two charts added (16:20, user: "put section 4 below 3 ... add the bar chart for
  different data designs, and add references and whatever else"). `Report_Poster/layout_c_results.ps1` does it
  in place on Layout C and prints every text change:
  - Column 3 is now 2 Synthetic data, 3 Training, 4 Synthetic vs real. The loss charts and the bar chart are
    redrawn small with text sized for it (`poster_figures.py losses compact`, `bars compact`; the full-size
    files are untouched), and the confusion matrices are 180 pt. A line under the section 4 header says what
    "real" is: 1,348 development frames, 1,566 plates, none used for training.
  - Column 4 is now 5 On real footage, 6 What in the data mattered, Conclusion, References.
  - **Versions chart** (`poster_figures.py versions`, `versions.png`): Model 1 on every data version, scored the
    same way as the poster's other real numbers (development footage, our three types only, boxes on unlabelled
    real plates skipped, confidence 0.5). For this the runs of versions 1 to 7 were scored once more with
    `eval_real.py score --run <run> --split dev --models <model> --unlabelled` and `--split dev_mixed`
    (`regular`, `v2_all`, `v3`, `v4`, `v5`, `v6` with `model1`; `v6_long`, `v6_long_seed1`, `v7`, `v7_seed1` with
    `model1_aug`). Development footage only, nothing was chosen with these scores; they are in
    `real_eval_log.csv`. Check: version 10 comes out as F1 0.944, 92.4% found, 52 false alarms, the poster's
    numbers, and version 8 as 89.5% and 27.5.

    | Version | Training | F1 | Found | False alarms |
    |---|---|---|---|---|
    | 1 | 10 epochs | 0.633 | 50.4% | 142 |
    | 2 | 10 epochs | 0.738 | 74.7% | 436 |
    | 3 | 10 epochs | 0.812 | 74.6% | 144 |
    | 4 | 10 epochs | 0.837 | 77.7% | 124 |
    | 5 | 10 epochs | 0.808 | 74.1% | 144 |
    | 6 | 10 epochs | 0.858 | 79.3% | 86 |
    | 6 (`v6_long`) | up to 40 epochs, random color and scale changes | 0.921 (0.922, 0.919) | 89.5% | 78 |
    | 7 | same, plus random tilt | 0.928 (0.926, 0.929) | 90.8% | 78.5 |
    | 8 | same | 0.936 (0.937, 0.934) | 89.5% | 27.5 |
    | 9 | same | 0.947 (0.953, 0.941) | 92.4% | 42.5 |
    | 10 | same | 0.944 (0.955, 0.933) | 92.4% | 52 |
    | 11 | same | 0.915 (0.918, 0.912) | 86.8% | 46 |

    How to read it: the training recipe changed once, so the chart has two groups with version 6 in both. The
    step 0.858 to 0.921 is the recipe; every other step is the data. Versions 1 to 5 and the 10-epoch version 6
    are single runs, so their small differences are not certain.
  - **Fine-tuning chart** (`poster_figures.py finetune`, `finetune.png`): plates found by Model 1 on mixed_new,
    read from `results/finetune_real.md` (two-run averages): synthetic only (version 10) 93.1%, real only 88.8%,
    synthetic then real 97.1%. This is test footage and the only test number on the poster; its title says so.
    Nothing new was scored for it.
  - Conclusion: the user's four bullets each got their number in brackets, two empty lines at the end were
    removed, and one bullet was added ("Data design alone took real F1 from 0.63 to 0.86": versions 1 to 6,
    same training). Title: "Robomaster" is now "RoboMaster".
  - References: CenterNet, YOLOv1, focal loss, COCO, Indoor67, Blender, and the two sources of the real footage.
    They run as one paragraph at 17 pt because seven separate lines did not fit.
  - Notes slide: new block "6 What in the data mattered".
- Plate-color theme (16:30, user: recolor the model diagrams and color the title box "in the theme of these
  plate colors red / blue / the ARC robotics style"). `Report_Poster/layout_c_theme.ps1`, Layout C only:
  - Diagrams and their legend: encoder (same in both models) is blue, decoder / neck and head (the parts that
    differ) red, input and output grey, header bars the plate's body color. Before: purple, green, grey.
    The colors are taken from the rendered plates in `Report_Poster/random_assets/all plates`.
  - Title: three tries. A dark plate-body box with a light bar at each end, then a pale blue and red swirl
    (16:35); the user liked neither ("it looks bad") and asked for "a simple one color background with a fading
    gradient on the edge (grey)" (16:37). Now the user's own box ("C box title") has a plain light grey fill
    (`E2E4E7`), no outline and PowerPoint's soft edge (28 pt), with black text. The bars, the swirl picture and
    the tool that drew it are deleted. To change it by hand: Format Shape > Fill (the grey) and Effects > Soft
    Edges (the width of the fade). The title is 72 pt and the subtitle 54 pt (they were 78 and 58 and reached
    the edges of the block).
    Then the user asked to "remove it and add back the box": the grey fill and soft edge are off and the box is the
    plain outlined one again (no fill, 2 pt navy outline copied from the conclusion box). This is how it stands.
  - Notes slide, section 1: "purple" and "green" reworded to "blue" and "red".
  - One thing to know: elsewhere on the poster light blue means Model 1 and orange means Model 2. In the
    diagrams blue and red mean encoder and decoder, in both models.
- Print file: `Report_Poster/export_poster_pdf.ps1` exports the "Layout C" slide of the open deck as
  `Report_Poster/poster_48x36in.pdf` (one page, 48 x 36 in, fonts embedded, pictures at about 200 dots per inch,
  no author properties). Checked by rendering the PDF: it matches the slide. Rerun it after any edit to the slide.
  The PDF contains real frames, so it stays local and is not committed.
- Slides: `Report_Poster/swap_figures.ps1` replaced the charts on both poster slides of the mockup;
  `Report_Poster/layout_b.ps1` built slide 3 ("Layout B", the layout with the model explanations).

## Rules from here on

1. Leave-one-out results explain version 3. They do not change it.
2. Version 4 is judged on the development footage only. The blind footage cannot judge it
   fairly any more. Our own Northstar frames are the remaining clean test.

## Which real images count (changed 2026-12-14)

The project only covers sentry, 1 and 3. Boxes on other labelled plates were never counted, but
images with other robots still caused false alarms, on plates that nobody labelled. From now on
the main score uses only images where every labelled plate is one of our three types: 1,348 of
3,662 development images, 1,566 of 2,136 plates. Every run was recounted the same way:
`results/real_scores.md`. The scores above this section use all images.

The decision for Model 1 Aug also holds with the new count: 0.926 and 0.914 against 0.835 for
model 1 (three version 3 runs differ by 0.029). YOLO26 small, pretrained, has 0.922.

## Training graphs and confusion matrices

`tools/charts.py` draws them for every finished run into `figures/charts/` (`count`, then `draw`).
The counts come from re-running the saved models on footage they were already scored on. All
totals match the stored scores, so nothing new was measured or chosen with them.

## Run it again

```powershell
$py = ".\.venv\Scripts\python.exe"
# version 3 images (same seeds = same images)
& $py image_generation.py --out data/synth3/train --n 20000 --seed 11 --workers 20 --bg-split train
& $py image_generation.py --out data/synth3/val   --n 1000  --seed 10 --workers 20 --bg-split val
# train, then score
& $py tools\train_trial.py --version regular --run v3 --train data/synth3/train --val data/synth3/val
& $py tools\eval_real.py score --run v3 --split dev
# version 4 images: add  --features light distractors body blur pairs lookalikes taper
# version 1 images: add  --features none --bg-split all --seed 1
# leave-one-out runs: start, or continue after an interruption
& $py tools\ablation.py
```

## compare.py: every model gets the same detail (2026-12-16, 17:05, at the user's request)

The user: "make it so the different input size does not make certain models seem better than others. They
should all get the same amount of info somehow."

- The problem: each network resized the original frame to its own input size (ours 416, the open-source ones
  416 to 768). A far plate then has almost twice as many pixels across in a 768 network as in ours.
- The change (`compare.py` only): each frame is reduced once so that its longer side is `--detail` pixels
  (default: the smallest input among the chosen models, 416 with ours in the list), and that one reduced
  picture goes to every model. Larger networks enlarge it again, which adds no detail. Corners are scaled back
  to the original frame for drawing. The bottom line of the picture says what the models were given.
  `--native` gives the old behaviour.
- Our models are not affected: the reduction is the same one `letterbox()` in `src/model/shared.py` does.
  Check on 12 development frames of 5 different sizes: versions 8 and 10 give the same plates, scores and
  corners both ways (largest difference 0.0000). SZU 0526 (640 input) went from 15 plates to 13, and HEBUST
  c2psa 768 kept its 12 with corners moved by up to 5.6 px.
- What this does not make fair: a network trained on sharp 640 or 768 pictures now gets a softer, enlarged
  picture it was not trained on, so it may do worse than it would at the same true resolution. And this is
  still a look, not a score. The scored comparison (`tools/sota_compare.py`, the tables above) is unchanged:
  there every model resizes the original frame itself, as its own repository does.

## compare.py: the lab's three models added (2026-12-16, 17:09, at the user's request)

The user: "can you add the best lab models into here as well."

- Added the three final candidates of the side experiment (`lab/final/CANDIDATES.md`) as models `compare.py`
  can show. They are in the default list, so the window now has nine tiles: our v8 and v10, the three lab
  models, four open-source detectors.

  | Name | What it is | Trained on |
  |---|---|---|
  | `lab_v10bias` | version 10 with its plate bias lowered by 0.30 (= v10 at threshold 0.574) | synthetic only; the amount was chosen on real development footage |
  | `lab_ft` | Model 1 fine-tuned (`lab/finetune/ckpt/r5_syn_v8s1_s0/last.pt`) | real development footage |
  | `lab_student` | slim student L, 0.74 million weights (`lab/student/ckpt/ft1/l_nokd.pt`) | real development footage |

- `lab/` is not in git, so the names are only offered where the weight files exist; elsewhere they are left
  out of the default list and `list` says they are missing.
- Read the tiles with this in mind: `lab_ft` and `lab_student` have seen the development recordings. On a
  clip from those they are not being tested, only our synthetic-only models and the open-source ones are.
  A recording none of them saw is the fair look.
- They run at full precision here (TensorRT engines built with `build --models lab_v10bias lab_ft
  lab_student`). The lab's speed claim was about 8-bit OpenVINO versions on the CPU, so the times on the
  tiles are not the lab's times.
- Checks: each engine against its original network on 20 synthetic pictures: same plates on 20 of 20, corners
  within 0.07 px, scores within 0.002 (`runs/engines/build_log.txt`). `lab_v10bias` gives exactly v10's plates
  with the scores moved down by 0.30 (logit) on 40 of 40 development frames. One development picture run end
  to end with all nine tiles.
- This is a viewing tool. Nothing here changes the project's frozen model or the poster, and the lab's test
  numbers are not used.

## compare.py on a PC without an NVIDIA card (2026-12-16, 17:55, at the user's request)

The user ran `compare.py` on their laptop (Intel Core Ultra 9 288V, Intel Arc 140V graphics, no NVIDIA card):
1.3 frames per second, our five models about 750 ms each. They asked: "can you make this any faster on my laptop?"

- Cause: without an NVIDIA card our models ran in plain PyTorch on the processor, five at once, each using
  every core, on top of four OpenVINO networks. They were fighting over 8 cores.
- Change (`compare.py` only): when our models are not on an NVIDIA card they now run through OpenVINO like
  the open-source ones (converted from the PyTorch network at start-up, class `OursOpenVINO`). OpenVINO uses
  an Intel graphics chip if it sees one (tile says "OV GPU"), else the processor with the cores shared out.
  `--ov cpu|gpu|npu` picks the device by hand; `--device cpu` now means "do not use the NVIDIA card".
  Networks prepared for a graphics chip are kept in `runs/openvino_cache`, so only the first start is slow.
  With an NVIDIA card in use nothing changes.
- Checked on the desktop, which also has an Intel graphics chip (UHD 770), with `--device cpu`:
  - Our five models, OpenVINO against PyTorch on 20 synthetic pictures: on the processor identical (0.000 px,
    score 0.0000); on the graphics chip the same plates on 20 of 20, corners within 0.12 px, scores within 0.006.
  - All nine models at once on an 80-frame synthetic clip: processor only, the slowest model takes about
    220 ms per frame; on the UHD 770 about 80 ms. The laptop's Arc 140V is a faster chip than the UHD 770,
    but it has not been run there yet, so its speed is not known.
- Also new: `tools/pack_compare.py` packs the weight files `compare.py` needs into three zips for a second
  PC (they are not in git): our v8 and v10, the lab's three models, the four open-source defaults. Tested by
  unpacking into a fresh clone and running all nine tiles.
- Follow-up (18:03): on the laptop the open-source models moved to the Arc chip (22 to 31 ms each, 5.5 frames
  per second in all), but our five still ran in PyTorch ("cpu", about 180 ms): converting them to OpenVINO
  at start-up had failed there. The reason was not visible from the desktop. Fix that does not depend on it:
  our networks are now read from OpenVINO files, `runs/openvino/<name>_<fingerprint of the weights>.xml`
  and `.bin` (half-precision weights). `tools/pack_compare.py` makes them on the desktop and packs them as a
  fourth zip, so the laptop does no conversion. If a file is missing, `compare.py` still makes it, now with
  a second route (by way of an ONNX file) if the first fails, and the start-up list says in capitals when a
  model is left in PyTorch and why. Checks: our five models from these files against PyTorch on 20 synthetic
  pictures: same plates on 20 of 20, corners within 0.015 px on the processor and 0.12 px on the graphics
  chip; a fresh copy of the repository with the four zips unpacked and conversion switched off brings all
  five up on OpenVINO; the desktop's normal run (NVIDIA card) is unchanged.
