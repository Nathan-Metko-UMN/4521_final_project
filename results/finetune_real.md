# Fine-tuning on real footage

Made by `tools/finetune_real.py score`. Only images where every labelled plate is a sentry, 1 or 3.
AP at IoU 0.5; found and false alarms at confidence 0.5. qdu is the cleanest test; gkd flatters
the models trained on real footage (same recordings); val chose their epoch.

| Run | Footage | Images | Plates | AP | Found | False alarms |
|---|---|---|---|---|---|---|
| v8 | qdu | 867 | 1784 | 1.000 | 99.9% | 10 |
| v8 | mixed_new | 1040 | 1412 | 0.967 | 90.0% | 36 |
| v8 | gkd | 75 | 94 | 0.881 | 78.7% | 7 |
| v8 | val | 178 | 195 | 0.987 | 95.4% | 7 |
| v8_seed1 | qdu | 867 | 1784 | 1.000 | 99.8% | 12 |
| v8_seed1 | mixed_new | 1040 | 1412 | 0.967 | 89.5% | 40 |
| v8_seed1 | gkd | 75 | 94 | 0.874 | 73.4% | 4 |
| v8_seed1 | val | 178 | 195 | 0.983 | 95.9% | 10 |
| ft_v8 | qdu | 867 | 1784 | 1.000 | 100.0% | 5 |
| ft_v8 | mixed_new | 1040 | 1412 | 0.986 | 96.0% | 37 |
| ft_v8 | gkd | 75 | 94 | 0.949 | 92.6% | 6 |
| ft_v8 | val | 178 | 195 | 0.997 | 98.5% | 8 |
| ft_v8_seed1 | qdu | 867 | 1784 | 1.000 | 99.9% | 3 |
| ft_v8_seed1 | mixed_new | 1040 | 1412 | 0.989 | 97.0% | 38 |
| ft_v8_seed1 | gkd | 75 | 94 | 0.961 | 94.7% | 8 |
| ft_v8_seed1 | val | 178 | 195 | 0.998 | 98.5% | 8 |
| real_only | qdu | 867 | 1784 | 1.000 | 99.0% | 7 |
| real_only | mixed_new | 1040 | 1412 | 0.960 | 89.8% | 42 |
| real_only | gkd | 75 | 94 | 0.928 | 88.3% | 4 |
| real_only | val | 178 | 195 | 0.981 | 93.8% | 7 |
| real_only_seed1 | qdu | 867 | 1784 | 0.998 | 98.3% | 44 |
| real_only_seed1 | mixed_new | 1040 | 1412 | 0.953 | 87.7% | 53 |
| real_only_seed1 | gkd | 75 | 94 | 0.936 | 84.0% | 3 |
| real_only_seed1 | val | 178 | 195 | 0.987 | 93.3% | 6 |
| v10 | qdu | 867 | 1784 | 1.000 | 100.0% | 19 |
| v10 | mixed_new | 1040 | 1412 | 0.982 | 94.9% | 51 |
| v10 | gkd | 75 | 94 | 0.899 | 89.4% | 8 |
| v10 | val | 178 | 195 | 0.985 | 98.5% | 19 |
| v10_seed1 | qdu | 867 | 1784 | 1.000 | 99.7% | 4 |
| v10_seed1 | mixed_new | 1040 | 1412 | 0.974 | 91.2% | 38 |
| v10_seed1 | gkd | 75 | 94 | 0.887 | 78.7% | 9 |
| v10_seed1 | val | 178 | 195 | 0.986 | 97.9% | 19 |
| ft_v10 | qdu | 867 | 1784 | 1.000 | 100.0% | 5 |
| ft_v10 | mixed_new | 1040 | 1412 | 0.990 | 96.8% | 30 |
| ft_v10 | gkd | 75 | 94 | 0.951 | 92.6% | 11 |
| ft_v10 | val | 178 | 195 | 0.988 | 97.9% | 9 |
| ft_v10_seed1 | qdu | 867 | 1784 | 1.000 | 100.0% | 2 |
| ft_v10_seed1 | mixed_new | 1040 | 1412 | 0.991 | 97.4% | 46 |
| ft_v10_seed1 | gkd | 75 | 94 | 0.968 | 94.7% | 10 |
| ft_v10_seed1 | val | 178 | 195 | 0.997 | 99.0% | 9 |
