# Scores on real footage, only images with our plates

Made by `tools/charts.py draw`. Only images where every labelled plate is a sentry, 1 or 3 are
used: 1,348 of 3,662 development images. AP is average precision, 1 is perfect. Counts are at
confidence 0.5. Best first. Development footage: it guided choices, so it is not a clean test.

| Model | Trained on | dev AP | dev_mixed AP | Average | Plates found | False alarms | Red called blue |
|---|---|---|---|---|---|---|---|
| Model 1 Large Aug | version 7 images, second seed (MSI) | 0.937 | 0.960 | **0.949** | 1451 of 1566 | 108 | 29 of 620 |
| Model 1 Aug | version 7, second seed | 0.937 | 0.955 | **0.946** | 1425 of 1566 | 102 | 12 of 620 |
| Model 1 Aug | version 7 + 20 epochs at lr 0.0003, second seed (MSI) | 0.934 | 0.954 | **0.944** | 1421 of 1566 | 100 | 17 of 620 |
| Model 1 Aug | version 6, 40 epochs, second seed (MSI) | 0.942 | 0.946 | **0.944** | 1408 of 1566 | 133 | 28 of 620 |
| Model 1 Aug | version 8, second seed | 0.918 | 0.961 | **0.939** | 1395 of 1566 | 50 | 16 of 620 |
| Model 1 Aug | version 6, 40 epochs (MSI) | 0.935 | 0.941 | **0.938** | 1396 of 1566 | 102 | 26 of 620 |
| Model 1 Aug | version 8: other icons, lamps, plate-free images | 0.917 | 0.958 | **0.938** | 1407 of 1566 | 53 | 24 of 620 |
| Model 1 Aug | version 7: tilt, very dark images, 40 epochs | 0.920 | 0.955 | **0.937** | 1420 of 1566 | 107 | 8 of 620 |
| Model 1 Large Aug | version 7 images (MSI) | 0.906 | 0.967 | **0.937** | 1440 of 1566 | 93 | 30 of 620 |
| Model 1 Aug | version 7 + 20 epochs at lr 0.0003 (MSI) | 0.913 | 0.957 | **0.935** | 1416 of 1566 | 94 | 13 of 620 |
| Model 1 Aug | images version 6 | 0.936 | 0.916 | **0.926** | 1348 of 1566 | 101 | 31 of 620 |
| YOLO26 | YOLO26 small, pretrained, v4 | 0.934 | 0.910 | **0.922** | 1361 of 1566 | 89 | 6 of 620 |
| Model 2 Aug | version 7 images, second seed (MSI) | 0.909 | 0.931 | **0.920** | 1405 of 1566 | 171 | 10 of 620 |
| Model 1 Aug | images version 6, second seed | 0.917 | 0.910 | **0.914** | 1323 of 1566 | 111 | 19 of 620 |
| Model 2 Aug | version 7 images (MSI) | 0.881 | 0.938 | **0.909** | 1413 of 1566 | 162 | 4 of 620 |
| YOLO26 | YOLO26 nano, pretrained, v6 | 0.841 | 0.892 | **0.867** | 1302 of 1566 | 153 | 12 of 620 |
| Model 1 Large | images version 6 | 0.826 | 0.903 | **0.865** | 1293 of 1566 | 108 | 51 of 620 |
| Model 1 Aug | images version 4 | 0.849 | 0.870 | **0.860** | 1256 of 1566 | 148 | 81 of 620 |
| YOLO26 | YOLO26 nano, pretrained, v4 | 0.832 | 0.843 | **0.837** | 1214 of 1566 | 104 | 37 of 620 |
| Model 1 | images version 6 | 0.784 | 0.889 | **0.836** | 1242 of 1566 | 105 | 34 of 620 |
| Model 1 | images version 4 | 0.819 | 0.850 | **0.835** | 1216 of 1566 | 132 | 122 of 620 |
| Model 1 Large | images version 4 | 0.786 | 0.860 | **0.823** | 1218 of 1566 | 135 | 104 of 620 |
| Model 1 | version 3, no distractors | 0.808 | 0.834 | **0.821** | 1198 of 1566 | 179 | 95 of 620 |
| Model 1 | version 3, no robot body | 0.802 | 0.817 | **0.810** | 1186 of 1566 | 207 | 112 of 620 |
| Model 1 | images version 3 | 0.787 | 0.830 | **0.809** | 1168 of 1566 | 152 | 88 of 620 |
| Model 1 | version 3, no lookalikes | 0.802 | 0.815 | **0.809** | 1211 of 1566 | 347 | 99 of 620 |
| Model 1 | version 3, no blur | 0.745 | 0.857 | **0.801** | 1180 of 1566 | 131 | 125 of 620 |
| Model 1 | version 3, all effects, repeat 1 | 0.773 | 0.816 | **0.795** | 1125 of 1566 | 195 | 76 of 620 |
| Model 1 | images version 5 | 0.752 | 0.837 | **0.794** | 1160 of 1566 | 157 | 62 of 620 |
| Model 1 | version 3, no size range | 0.740 | 0.832 | **0.786** | 1182 of 1566 | 229 | 129 of 620 |
| Model 1 | version 3, all effects, repeat 2 | 0.740 | 0.819 | **0.780** | 1136 of 1566 | 194 | 70 of 620 |
| Model 2 | images version 4 | 0.752 | 0.787 | **0.770** | 1137 of 1566 | 173 | 33 of 620 |
| Model 1 | version 3, no plate pairs | 0.727 | 0.805 | **0.766** | 1096 of 1566 | 172 | 117 of 620 |
| YOLO26 | YOLO26 nano, from scratch, v4 | 0.744 | 0.782 | **0.763** | 1072 of 1566 | 118 | 18 of 620 |
| Model 1 | version 3, no legible limit | 0.710 | 0.808 | **0.759** | 1168 of 1566 | 250 | 119 of 620 |
| Model 1 | images version 2 | 0.707 | 0.785 | **0.746** | 1170 of 1566 | 445 | 112 of 620 |
| Model 2 | images version 6 | 0.605 | 0.804 | **0.705** | 1165 of 1566 | 269 | 2 of 620 |
| Model 2 | version 3, no blur | 0.628 | 0.752 | **0.690** | 1083 of 1566 | 222 | 10 of 620 |
| Model 2 | version 3, no legible limit | 0.662 | 0.678 | **0.670** | 1039 of 1566 | 423 | 23 of 620 |
| Model 2 | version 3, all effects, repeat 1 | 0.662 | 0.675 | **0.669** | 1017 of 1566 | 312 | 13 of 620 |
| Model 2 | images version 3 | 0.601 | 0.731 | **0.666** | 1075 of 1566 | 239 | 21 of 620 |
| Model 2 | version 3, no size range | 0.610 | 0.718 | **0.664** | 1076 of 1566 | 262 | 11 of 620 |
| Model 2 | version 3, no distractors | 0.603 | 0.713 | **0.658** | 1088 of 1566 | 369 | 13 of 620 |
| Model 2 | version 3, no lookalikes | 0.615 | 0.696 | **0.655** | 1094 of 1566 | 540 | 29 of 620 |
| Model 2 | version 3, no robot body | 0.586 | 0.723 | **0.654** | 1091 of 1566 | 498 | 31 of 620 |
| Model 2 | images version 5 | 0.561 | 0.727 | **0.644** | 1059 of 1566 | 274 | 11 of 620 |
| Model 2 | version 3, all effects, repeat 2 | 0.565 | 0.687 | **0.626** | 953 of 1566 | 189 | 12 of 620 |
| Model 2 | images version 2 | 0.600 | 0.639 | **0.620** | 1052 of 1566 | 820 | 33 of 620 |
| Model 2 | version 3, no plate pairs | 0.553 | 0.646 | **0.600** | 865 of 1566 | 153 | 6 of 620 |
| Model 1 | images version 1 | 0.404 | 0.657 | **0.531** | 790 of 1566 | 147 | 93 of 620 |
| Model 1 | version 3, no arena light | 0.419 | 0.584 | **0.502** | 647 of 1566 | 73 | 50 of 620 |
| Model 2 | images version 1 | 0.293 | 0.451 | **0.372** | 689 of 1566 | 386 | 2 of 620 |
| Model 2 | version 3, no arena light | 0.241 | 0.423 | **0.332** | 509 of 1566 | 156 | 10 of 620 |
