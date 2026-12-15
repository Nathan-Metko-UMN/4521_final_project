# Training on MSI (UMN supercomputer)

Group `csci4521`. Log in with your UMN internet ID; below, replace `YOURID`. Only synthetic images
go up. Scoring on real footage stays on the PC.

**1. On the PC** (PowerShell, in the project folder): pack and upload

```powershell
.\.venv\Scripts\python.exe msi\pack.py synth6 synth7_dark
scp msi\armor_msi.tar YOURID@agate.msi.umn.edu:
ssh YOURID@agate.msi.umn.edu
```

**2. On MSI, once**: unpack, set up, test

```bash
tar -xf armor_msi.tar && cd armor
bash msi/setup.sh
sbatch msi/test.sbatch
squeue --me                  # ST: PD = waiting, R = running, gone = finished
tail msi/logs/armor_test_*   # last line must be TEST PASSED
```

**3. Train**, two GPUs at once (seeds 0 and 1)

```bash
sbatch msi/train.sbatch v6_long
grep -h "^epoch" msi/logs/armor_*_seed0.log | tail -3      # progress
```

`v6_long` = version 6 images, only trained longer (40 epochs). `v7` and `v8` are the same runs as
on the PC; `v8` first needs its images: pack and upload `synth8 synth8_dark synth8_black synth8_empty`.
If the A100s have a long queue:
`sbatch --partition=interactive-gpu --gres=gpu:a40:1 msi/train.sbatch v6_long`

**4. On the PC**: bring the results back and score them

```powershell
scp -r YOURID@agate.msi.umn.edu:armor/runs/v6_long YOURID@agate.msi.umn.edu:armor/runs/v6_long_seed1 runs/
.\.venv\Scripts\python.exe tools\check_weak_spots.py v6_long v6_long_seed1
```

**Other networks** (Model 1 Large and Model 2, trained like version 7; needs the latest code):

```powershell
.\.venv\Scripts\python.exe msi\pack.py --runs                 # code only -> msi\armor_update.tar
scp msi\armor_update.tar YOURID@agate.msi.umn.edu:
```
```bash
cd ~ && tar -xf armor_update.tar && cd armor && sbatch msi/networks.sbatch
grep -h "^epoch" msi/logs/armor_nets_*_0.log | tail -3
```
```powershell
scp -r "YOURID@agate.msi.umn.edu:armor/runs/v7_large*" "YOURID@agate.msi.umn.edu:armor/runs/v7_model2*" runs/
.\.venv\Scripts\python.exe tools\check_weak_spots.py v7_large v7_large_seed1 v7_model2 v7_model2_seed1
```

Stop a job: `scancel JOBID`. Never train directly on the login node. Class accounts are closed after
the semester, so copy everything you need back.
