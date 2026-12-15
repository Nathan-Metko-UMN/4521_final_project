# Every real image, only images with our plates

Made by `tools/score_all.py`. AP at IoU 0.5; found and false alarms at confidence 0.5. dev and dev_mixed
guided every choice; heldout and blind did not (blind was scored once before, early on); hbut is
new (boxes only, matched as whole-plate boxes, 2.1 times the light-bar height).

| Run | Footage | Images | Plates | AP | Found | False alarms |
|---|---|---|---|---|---|---|
| v7 | dev | 106 | 141 | 0.920 | 89.4% | 15 |
| v7 | dev_mixed | 1242 | 1425 | 0.955 | 90.8% | 92 |
| v7 | heldout | 75 | 94 | 0.881 | 78.7% | 10 |
| v7 | blind | 1907 | 3196 | 0.988 | 96.8% | 69 |
| v7 | hbut | 1455 | 3755 | 0.412 | 38.9% | 335 |
| v7_seed1 | dev | 106 | 141 | 0.937 | 90.8% | 16 |
| v7_seed1 | dev_mixed | 1242 | 1425 | 0.955 | 91.0% | 86 |
| v7_seed1 | heldout | 75 | 94 | 0.856 | 79.8% | 8 |
| v7_seed1 | blind | 1907 | 3196 | 0.987 | 96.5% | 74 |
| v7_seed1 | hbut | 1455 | 3755 | 0.383 | 37.3% | 393 |
| v8 | dev | 106 | 141 | 0.917 | 84.4% | 9 |
| v8 | dev_mixed | 1242 | 1425 | 0.958 | 90.4% | 44 |
| v8 | heldout | 75 | 94 | 0.881 | 78.7% | 7 |
| v8 | blind | 1907 | 3196 | 0.988 | 95.5% | 46 |
| v8 | hbut | 1455 | 3755 | 0.414 | 35.7% | 291 |
| v8_seed1 | dev | 106 | 141 | 0.918 | 81.6% | 13 |
| v8_seed1 | dev_mixed | 1242 | 1425 | 0.961 | 89.8% | 37 |
| v8_seed1 | heldout | 75 | 94 | 0.874 | 73.4% | 4 |
| v8_seed1 | blind | 1907 | 3196 | 0.988 | 95.3% | 52 |
| v8_seed1 | hbut | 1455 | 3755 | 0.417 | 33.5% | 240 |
