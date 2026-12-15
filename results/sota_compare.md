# Open-source RoboMaster armor detectors vs ours on the real frames

Made by `tools/sota_compare.py report`. Only images where every labelled plate is a sentry, 1 or 3
(the "OURS" count). AP at box IoU 0.5 from the four corners; found and false alarms at confidence 0.5
unless stated. Our models: mean of the two seeds. External models were trained on real footage of
unknown origin, which may include these public frames: see EXPERIMENTS.md, "Open-source RoboMaster
detectors compared (2026-12-15)". qdu labels were made by a model; mixed_* corners were checked against
a consensus of four unnamed models.

Footage: dev 106 images / 141 plates, dev_mixed 1242 images / 1425 plates, heldout (gkd) 75 images / 94 plates, blind 1907 images / 3196 plates, blind: qdu 867 images / 1784 plates, blind: mixed_new 1040 images / 1412 plates

## Average precision

| Model | dev | dev_mixed | heldout (gkd) | blind | blind: qdu | blind: mixed_new |
|---|---|---|---|---|---|---|
| ours v8 (2 seeds) | 0.918 | 0.959 | 0.878 | 0.988 | 1.000 | 0.967 |
| ours ft_v8 (2 seeds) | 0.973 | 0.997 | 0.955 | 0.995 | 1.000 | 0.987 |
| ours real_only (2 seeds) | 0.968 | 0.990 | 0.932 | 0.981 | 0.999 | 0.956 |
| SZU RobotPilots yolov5 0526 | 0.956 | 0.983 | 0.974 | 0.995 | 1.000 | 0.982 |
| SZU RobotPilots yolov5 0708 | 0.915 | 0.975 | 0.942 | 0.992 | 0.999 | 0.980 |
| Tongji sp_vision_25 yolov5 | 0.915 | 0.975 | 0.942 | 0.992 | 0.999 | 0.980 |
| Tongji sp_vision_25 yolo11 | 0.950 | 0.977 | 0.938 | 0.978 | 0.987 | 0.974 |
| Tongji sp_vision_25 yolov8 + tiny_resnet | 0.871 | 0.852 | 0.962 | 0.935 | 0.997 | 0.855 |
| rm_auto_aim (classical + mlp) | 0.199 | 0.277 | 0.096 | 0.720 | 0.947 | 0.433 |
| BIT armor-ulm (YOLO26-ULM) 640 | 0.857 | 0.916 | 0.918 | 0.975 | 1.000 | 0.938 |
| BIT armor-ulm (YOLO26-ULM) 416 | 0.900 | 0.915 | 0.925 | 0.977 | 0.999 | 0.940 |
| SZU RobotPilots 2026 v8n (20260726) | 0.953 | 0.972 | 0.978 | 0.989 | 1.000 | 0.969 |
| SZU RobotPilots 2026 v5n (20250725) | 0.954 | 0.981 | 0.974 | 0.992 | 1.000 | 0.979 |
| HEBUST AT_NN coord 0331 768x576 | 0.955 | 0.958 | 0.962 | 0.979 | 1.000 | 0.949 |
| HEBUST AT_NN coord 0331 640 | 0.957 | 0.964 | 0.968 | 0.981 | 1.000 | 0.957 |
| HEBUST AT_NN c2psa 0228 768x576 | 0.964 | 0.965 | 0.963 | 0.982 | 1.000 | 0.957 |
| HEBUST AT_NN c2psa 0228 640 | 0.958 | 0.966 | 0.964 | 0.983 | 1.000 | 0.960 |
| ShanghaiTech SKD250526 | 0.847 | 0.764 | 0.919 | 0.917 | 0.988 | 0.828 |
| TUP opt-1208-001 (WUST awakening) | 0.880 | 0.879 | 0.941 | 0.987 | 0.994 | 0.976 |
| TUP opt-0527-001 (2022) | 0.914 | 0.882 | 0.949 | 0.990 | 0.994 | 0.980 |

## Found / false alarms at confidence 0.5

| Model | dev | dev_mixed | heldout (gkd) | blind | blind: qdu | blind: mixed_new |
|---|---|---|---|---|---|---|
| ours v8 (2 seeds) | 83.0% / 11 | 90.1% / 40.5 | 76.1% / 5.5 | 95.4% / 49 | 99.9% / 11 | 89.8% / 38 |
| ours ft_v8 (2 seeds) | 95.7% / 9.5 | 97.8% / 26 | 93.6% / 7 | 98.4% / 41.5 | 100.0% / 4 | 96.5% / 37.5 |
| ours real_only (2 seeds) | 89.7% / 9.5 | 97.1% / 33.5 | 86.2% / 3.5 | 94.3% / 73 | 98.7% / 25.5 | 88.8% / 47.5 |
| SZU RobotPilots yolov5 0526 | 94.3% / 11 | 98.7% / 139 | 96.8% / 8 | 99.4% / 130 | 99.7% / 4 | 99.1% / 126 |
| SZU RobotPilots yolov5 0708 | 83.0% / 12 | 94.5% / 91 | 88.3% / 6 | 98.0% / 81 | 99.6% / 16 | 96.1% / 65 |
| Tongji sp_vision_25 yolov5 | 82.3% / 12 | 94.5% / 92 | 88.3% / 6 | 98.0% / 82 | 99.6% / 16 | 96.1% / 66 |
| Tongji sp_vision_25 yolo11 | 83.7% / 9 | 92.6% / 47 | 89.4% / 9 | 95.9% / 117 | 98.9% / 23 | 92.2% / 94 |
| Tongji sp_vision_25 yolov8 + tiny_resnet | 85.8% / 10 | 81.3% / 81 | 97.9% / 10 | 91.9% / 91 | 99.3% / 9 | 82.6% / 82 |
| rm_auto_aim (classical + mlp) | 19.9% / 0 | 27.8% / 3 | 9.6% / 0 | 72.0% / 5 | 94.7% / 0 | 43.3% / 5 |
| BIT armor-ulm (YOLO26-ULM) 640 | 73.0% / 6 | 85.6% / 43 | 84.0% / 7 | 97.0% / 138 | 100.0% / 28 | 93.1% / 110 |
| BIT armor-ulm (YOLO26-ULM) 416 | 80.1% / 11 | 84.5% / 62 | 86.2% / 8 | 96.4% / 142 | 99.4% / 11 | 92.6% / 131 |
| SZU RobotPilots 2026 v8n (20260726) | 95.7% / 21 | 95.8% / 90 | 98.9% / 12 | 98.9% / 161 | 100.0% / 7 | 97.6% / 154 |
| SZU RobotPilots 2026 v5n (20250725) | 91.5% / 9 | 97.9% / 70 | 98.9% / 11 | 98.9% / 111 | 99.6% / 1 | 98.0% / 110 |
| HEBUST AT_NN coord 0331 768x576 | 91.5% / 9 | 94.2% / 52 | 100.0% / 12 | 97.6% / 77 | 100.0% / 0 | 94.5% / 77 |
| HEBUST AT_NN coord 0331 640 | 92.2% / 7 | 94.6% / 47 | 98.9% / 9 | 97.5% / 74 | 100.0% / 0 | 94.3% / 74 |
| HEBUST AT_NN c2psa 0228 768x576 | 89.4% / 8 | 91.0% / 57 | 95.7% / 13 | 97.0% / 86 | 99.8% / 4 | 93.3% / 82 |
| HEBUST AT_NN c2psa 0228 640 | 90.8% / 14 | 91.3% / 56 | 97.9% / 10 | 96.2% / 74 | 99.3% / 3 | 92.1% / 71 |
| ShanghaiTech SKD250526 | 80.1% / 8 | 67.4% / 15 | 84.0% / 3 | 83.3% / 25 | 90.1% / 0 | 74.6% / 25 |
| TUP opt-1208-001 (WUST awakening) | 87.9% / 24 | 84.7% / 128 | 94.7% / 14 | 97.6% / 86 | 98.4% / 5 | 96.5% / 81 |
| TUP opt-0527-001 (2022) | 92.2% / 21 | 83.6% / 128 | 95.7% / 12 | 98.1% / 118 | 99.2% / 16 | 96.7% / 102 |

## Found / false alarms at each repo's own threshold

| Model | threshold | dev | dev_mixed | heldout (gkd) | blind | blind: qdu | blind: mixed_new |
|---|---|---|---|---|---|---|---|
| SZU RobotPilots yolov5 0526 | 0.7 | 87.9% / 6 | 97.3% / 71 | 95.7% / 6 | 98.7% / 81 | 99.4% / 0 | 97.9% / 81 |
| SZU RobotPilots yolov5 0708 | 0.7 | 70.9% / 6 | 89.1% / 39 | 80.9% / 5 | 96.2% / 33 | 99.2% / 2 | 92.4% / 31 |
| Tongji sp_vision_25 yolov5 | 0.8 | 62.4% / 3 | 81.6% / 17 | 72.3% / 4 | 94.0% / 18 | 98.3% / 0 | 88.5% / 18 |
| Tongji sp_vision_25 yolo11 | 0.8 | 66.7% / 4 | 79.9% / 10 | 71.3% / 2 | 73.5% / 39 | 70.2% / 20 | 77.6% / 19 |
| Tongji sp_vision_25 yolov8 + tiny_resnet | 0.7 | 83.7% / 9 | 80.5% / 60 | 97.9% / 7 | 91.3% / 54 | 99.0% / 3 | 81.4% / 51 |
| rm_auto_aim (classical + mlp) | 0.7 | 19.9% / 0 | 26.9% / 3 | 9.6% / 0 | 71.7% / 3 | 94.3% / 0 | 43.1% / 3 |
| SZU RobotPilots 2026 v8n (20260726) | 0.5 | 95.7% / 21 | 95.8% / 90 | 98.9% / 12 | 98.9% / 161 | 100.0% / 7 | 97.6% / 154 |
| SZU RobotPilots 2026 v5n (20250725) | 0.5 | 91.5% / 9 | 97.9% / 70 | 98.9% / 11 | 98.9% / 111 | 99.6% / 1 | 98.0% / 110 |
| HEBUST AT_NN coord 0331 768x576 | 0.25 | 96.5% / 17 | 96.6% / 90 | 100.0% / 14 | 98.2% / 114 | 100.0% / 2 | 95.8% / 112 |
| HEBUST AT_NN coord 0331 640 | 0.25 | 97.2% / 21 | 97.1% / 95 | 100.0% / 15 | 98.4% / 115 | 100.0% / 5 | 96.5% / 110 |
| HEBUST AT_NN c2psa 0228 768x576 | 0.25 | 94.3% / 19 | 93.7% / 104 | 98.9% / 14 | 97.8% / 142 | 100.0% / 12 | 95.0% / 130 |
| HEBUST AT_NN c2psa 0228 640 | 0.25 | 95.0% / 25 | 94.9% / 107 | 98.9% / 15 | 97.8% / 137 | 99.9% / 22 | 95.1% / 115 |
| ShanghaiTech SKD250526 | 0.1 | 83.0% / 11 | 74.4% / 26 | 91.5% / 4 | 90.8% / 44 | 98.5% / 2 | 81.0% / 42 |
| TUP opt-1208-001 (WUST awakening) | 0.2 | 90.1% / 31 | 88.0% / 219 | 95.7% / 30 | 98.3% / 227 | 98.7% / 66 | 97.8% / 161 |
| TUP opt-0527-001 (2022) | 0.2 | 94.3% / 30 | 88.6% / 267 | 95.7% / 25 | 98.7% / 289 | 99.2% / 97 | 98.2% / 192 |

## Colour / number right, of the plates found at 0.5

| Model | dev | dev_mixed | heldout (gkd) | blind | blind: qdu | blind: mixed_new |
|---|---|---|---|---|---|---|
| ours v8 (2 seeds) | 100.0% / 99.6% | 97.5% / 99.6% | 97.9% / 98.6% | 99.7% / 100.0% | 99.9% / 100.0% | 99.4% / 100.0% |
| ours ft_v8 (2 seeds) | 100.0% / 98.5% | 98.7% / 99.8% | 98.3% / 96.6% | 98.9% / 99.9% | 100.0% / 100.0% | 97.5% / 99.7% |
| ours real_only (2 seeds) | 94.8% / 96.4% | 96.7% / 98.2% | 93.9% / 92.6% | 96.1% / 98.0% | 100.0% / 99.8% | 90.6% / 95.5% |
| SZU RobotPilots yolov5 0526 | 99.2% / 100.0% | 99.5% / 99.6% | 98.9% / 100.0% | 100.0% / 99.9% | 100.0% / 100.0% | 99.9% / 99.8% |
| SZU RobotPilots yolov5 0708 | 98.3% / 94.9% | 99.0% / 97.6% | 98.8% / 96.4% | 99.7% / 97.4% | 99.7% / 98.8% | 99.7% / 95.5% |
| Tongji sp_vision_25 yolov5 | 98.3% / 94.8% | 99.0% / 97.6% | 98.8% / 96.4% | 99.7% / 97.3% | 99.7% / 98.6% | 99.7% / 95.5% |
| Tongji sp_vision_25 yolo11 | 100.0% / 98.3% | 99.5% / 99.8% | 98.8% / 98.8% | 99.7% / 99.7% | 100.0% / 99.9% | 99.3% / 99.5% |
| Tongji sp_vision_25 yolov8 + tiny_resnet | 99.2% / 84.3% | 99.2% / 79.1% | 100.0% / 82.6% | 99.4% / 92.6% | 100.0% / 100.0% | 98.5% / 81.4% |
| rm_auto_aim (classical + mlp) | 100.0% / 100.0% | 97.7% / 99.5% | 88.9% / 100.0% | 99.8% / 100.0% | 100.0% / 100.0% | 99.2% / 100.0% |
| BIT armor-ulm (YOLO26-ULM) 640 | 98.1% / 97.1% | 99.0% / 99.3% | 100.0% / 100.0% | 99.3% / 99.9% | 100.0% / 100.0% | 98.3% / 99.8% |
| BIT armor-ulm (YOLO26-ULM) 416 | 98.2% / 93.8% | 98.8% / 96.9% | 100.0% / 97.5% | 99.4% / 99.6% | 100.0% / 99.9% | 98.6% / 99.3% |
| SZU RobotPilots 2026 v8n (20260726) | 99.3% / 99.3% | 98.5% / 99.9% | 98.9% / 100.0% | 99.7% / 99.9% | 100.0% / 100.0% | 99.2% / 99.7% |
| SZU RobotPilots 2026 v5n (20250725) | 99.2% / 99.2% | 99.6% / 99.6% | 98.9% / 100.0% | 100.0% / 99.9% | 100.0% / 99.9% | 100.0% / 99.9% |
| HEBUST AT_NN coord 0331 768x576 | 100.0% / 99.2% | 99.5% / 100.0% | 98.9% / 98.9% | 100.0% / 100.0% | 100.0% / 100.0% | 100.0% / 100.0% |
| HEBUST AT_NN coord 0331 640 | 98.5% / 98.5% | 99.4% / 99.9% | 98.9% / 100.0% | 99.9% / 99.9% | 100.0% / 100.0% | 99.8% / 99.7% |
| HEBUST AT_NN c2psa 0228 768x576 | 100.0% / 100.0% | 99.6% / 99.8% | 98.9% / 100.0% | 99.9% / 100.0% | 100.0% / 100.0% | 99.8% / 100.0% |
| HEBUST AT_NN c2psa 0228 640 | 100.0% / 100.0% | 99.5% / 100.0% | 98.9% / 100.0% | 100.0% / 99.9% | 100.0% / 100.0% | 99.9% / 99.8% |
| ShanghaiTech SKD250526 | 100.0% / 99.1% | 98.3% / 91.1% | 100.0% / 91.1% | 98.9% / 94.0% | 100.0% / 95.5% | 97.3% / 91.7% |
| TUP opt-1208-001 (WUST awakening) | 91.9% / 92.7% | 91.0% / 71.1% | 100.0% / 92.1% | 92.8% / 69.6% | 99.9% / 58.1% | 83.5% / 84.4% |
| TUP opt-0527-001 (2022) | 92.3% / 92.3% | 90.8% / 69.1% | 97.8% / 93.3% | 92.7% / 69.7% | 99.9% / 57.8% | 83.4% / 85.2% |

## Input size and speed

| Model | Input | Device | ms per frame (median, incl. pre/post) |
|---|---|---|---|
| ours v8 (2 seeds) | 416 | GPU | 5.7 |
| ours ft_v8 (2 seeds) | 416 | GPU | 5.7 |
| ours real_only (2 seeds) | 416 | GPU | 6.0 |
| SZU RobotPilots yolov5 0526 | 640 | CPU | 46.3 |
| SZU RobotPilots yolov5 0708 | 640 | CPU | 23.4 |
| Tongji sp_vision_25 yolov5 | 640 | CPU | 27.1 |
| Tongji sp_vision_25 yolo11 | 640 | CPU | 15.3 |
| Tongji sp_vision_25 yolov8 + tiny_resnet | 416 | CPU | 13.4 |
| rm_auto_aim (classical + mlp) | full image | CPU | 3.7 |
| BIT armor-ulm (YOLO26-ULM) 640 | 640 | CPU | 54.6 |
| BIT armor-ulm (YOLO26-ULM) 416 | 416 | CPU | 30.0 |
| SZU RobotPilots 2026 v8n (20260726) | 640x480 | CPU | 38.2 |
| SZU RobotPilots 2026 v5n (20250725) | 640 | CPU | 31.6 |
| HEBUST AT_NN coord 0331 768x576 | 768x576 | CPU | 42.4 |
| HEBUST AT_NN coord 0331 640 | 640 | CPU | 39.2 |
| HEBUST AT_NN c2psa 0228 768x576 | 768x576 | CPU | 38.2 |
| HEBUST AT_NN c2psa 0228 640 | 640 | CPU | 34.9 |
| ShanghaiTech SKD250526 | 640x512 (stretched) | CPU | 32.8 |
| TUP opt-1208-001 (WUST awakening) | 416 | CPU | 8.7 |
| TUP opt-0527-001 (2022) | 416 | CPU | 8.4 |

GPU = RTX 4060 Ti (PyTorch, batch 1); CPU = OpenVINO on this PC's CPU, batch 1. A training job shared the GPU.

## Notes

- Tongji's yolov5 and SZU 0708 give almost the same detections: very likely the same weights (FP16 IR vs ONNX).
- Tongji yolov8 is a 2-class (blue/red) detector; its number comes from Tongji's tiny_resnet.onnx on a crop.
  The score used here is the detector's, not the classifier's.
- rm_auto_aim runs with its default parameters (binary threshold 160, classifier threshold 0.7), both
  colours searched; its score is the number classifier's confidence. It cannot see unlit plates.
- External models: no class filter applied beyond what is listed; NMS as in each repo's code (0.3 for
  the SZU 2025 / Tongji models, 0.2 for SZU 2026, built into the model for AT_NN, any overlap for
  ShanghaiTech, 0.35 for TUP via awakening).
- SZU 2026: purple plates and plates with a corner outside the image are dropped, as in their code.
- ShanghaiTech SKD250526 has only red/blue colours (no unlit class). Its 8 number classes have no label
  table in the repo; read as 0 outpost, 1-5, 6 base, 7 sentry from its tracker code (raw tag 0 gets the
  outpost model; robots are 1-7, 7 = sentry). Sentry plates in dev_mixed do come out as 7.
- Both TUP models often call our sentry plates 2, 6 or 7 (their sentry class is 0), so their number
  accuracy is low where sentries are common (qdu). The 2022 weights may predate the current sentry icon.
- TUP models: network output only. awakening also re-checks the number with chenjunnn's mlp.onnx and
  the colour by light-bar brightness; neither is reproduced.
- ft_v8 and real_only were trained on taber_outside1, taber_inside1 and mixed_seen seq0002, so their dev and
  dev_mixed numbers are not test numbers.
- Nearly all false alarms of every model are far from any labelled plate. On mixed_new about half of the
  external models' false alarms are boxes that at least 2 other external models also mark, so some may be
  unlabelled plates; nobody looked at the frames to check.
