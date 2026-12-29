# Run the project with Docker

One Docker image can generate images with Blender, split them, train YOLO and test a model.
The ControlNet stage is **not** included yet.

## What is tested

Tested on 2026-12-29 with Windows, Docker Desktop (WSL2), an RTX 4050 Laptop GPU (6 GB) and NVIDIA driver 529.04.

| Step | Status | Result |
|---|---|---|
| Build the image | Tested | Passed. The image uses 11.9 GB. |
| Check the published split | Tested | 800/100/100, no overlaps |
| Test 1: PyTorch sees the GPU | Tested | Passed |
| Test 2: Blender renders 4 images with 4 samples | Tested | Passed on **CUDA** |
| Test 3: `weights/best.pt` on the synthetic test split | Tested | 88.2868% mAP50-95, same as published |
| Real photo test: `weights/best.pt` on 282 photos | Tested | 37.2769% mAP50-95, same as published |
| Render 1,000 images with 64 samples | Tested | Passed on **CUDA** in 49 minutes |
| Split a new dataset | Tested | 800/100/100, check passed |
| Training for 30 epochs | Tested | Passed in 13 minutes |
| The full pipeline from start to end | Tested | Passed in 65 minutes |

The save function worked after the real training run. For a **failed** training, it was tested only with small dummy containers.

### Scores of the full pipeline model

These scores are from **one run** with one training seed. They show that the Docker pipeline works. They are not a new published result.

| Test of the new `best.pt` | Images | mAP50-95 |
|---|---:|---:|
| Validation split of the new dataset | 100 | 88.94% |
| Synthetic test split of the new dataset | 100 | 87.76% |
| Real photos (`dataset/real_test/`) | 282 | 48.56% |

The closest published result is the un-stylized control: 48.32 +/- 1.64% on the same real photos, from 10 training seeds (range 45.75% to 51.04%). The Docker result is inside this range. One run cannot show that Docker is better or worse.

## What you need

- Windows with Docker Desktop and WSL2.
- An NVIDIA GPU that works in Docker. The test GPU has 6 GB.
- An NVIDIA driver that supports CUDA 12. Version 529.04 works.
- About 12 GB of free disk space for the image, plus space for the build and new output.
- An internet connection for the build. Training may also download a small file.
- This repository with its datasets, `weights/`, `results/` and `yolov8n-obb.pt`.

## Good to know

- **One GPU job at a time.** Every job uses the container name `ur16e-gpu`. Docker refuses a second container with this name. It does not stop GPU programs that run directly on Windows, so close those first.
- **Published files are safe.** Datasets, weights and results are read-only in the container.
- **New output goes to `runs/docker/`.** Every run makes a new folder. In the container this folder is `/app/output`. Git ignores it.
- **Expect CUDA, not OptiX.** The OptiX library was missing in the container on the test computer. CUDA is fine. CPU counts as a failure.
- **Code is copied into the image.** Build again after you change `blender/`, `scripts/` or `stl_models/`.
- **A cache warning is normal.** Ultralytics cannot save its label cache in a read-only dataset.

Paste **each block whole** into PowerShell. If a step fails, the rest of that block does not run.

## 1. Setup

Paste this again in every new PowerShell window. Change the first line if your project is in another folder.

```powershell
Set-Location D:\Projects\ROS2-Synthetic-Dataset-Generator
New-Item -ItemType Directory -Force "runs\docker" | Out-Null

function Assert-Step($Name) {
    if ($LASTEXITCODE -ne 0) { throw "STOPPED: $Name failed (exit code $LASTEXITCODE)" }
    "OK: $Name"
}

# Saves log, details and previews. Removes the container only if all were saved.
function Save-GpuContainer([switch]$RequirePreviews) {
    $state = docker inspect -f "{{.State.Status}}" ur16e-gpu
    if ($LASTEXITCODE -ne 0) { throw "No ur16e-gpu container found." }
    if ($state -ne "exited") { throw "Container state is '$state'. Wait, or run: docker stop ur16e-gpu" }
    $save = "runs\docker\saved-" + (Get-Date -Format "yyyyMMdd-HHmmss")
    New-Item -ItemType Directory $save -ErrorAction Stop | Out-Null
    cmd /c "docker logs ur16e-gpu > $save\container.log 2>&1"
    if ($LASTEXITCODE -ne 0) { throw "Log not saved. Container kept." }
    cmd /c "docker inspect ur16e-gpu > $save\container.json"
    if ($LASTEXITCODE -ne 0) { throw "Details not saved. Container kept." }
    $changes = docker diff ur16e-gpu
    if ($LASTEXITCODE -ne 0) { throw "Could not look for previews. Container kept." }
    $previews = @($changes | Where-Object { $_ -match "^A /app/test_predictions_preview_[^/]+$" })
    if ($RequirePreviews -and $previews.Count -eq 0) { throw "No previews found. Container kept." }
    foreach ($line in $previews) {
        docker cp "ur16e-gpu:$($line.Substring(2))" $save
        if ($LASTEXITCODE -ne 0) { throw "Previews not saved. Container kept." }
    }
    docker rm ur16e-gpu | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "Files saved in $save, but the container was not removed." }
    "Saved in $save ($($previews.Count) preview folder). Container removed."
}
```

## 2. Build and check the published split

The first build is long because it downloads Blender and PyTorch.

```powershell
& {
    docker compose build
    Assert-Step "Build"
    docker compose run --rm --name ur16e-gpu lab python scripts/yolo_dataset_splitter.py --dataset dataset --check
    Assert-Step "Published split check"
}
```

## 3. Run the three tests

Test 3 passes if the score is within 0.10 points of the published 88.29% mAP50-95.

```powershell
$test = "test-" + (Get-Date -Format "yyyyMMdd-HHmmss")
& {
    $dir = "runs\docker\$test"
    New-Item -ItemType Directory $dir -ErrorAction Stop | Out-Null

    # Test 1: PyTorch sees the GPU
    docker compose run --rm --name ur16e-gpu lab python -c "import torch; assert torch.cuda.is_available(); x=torch.rand(1000,1000,device='cuda'); print(torch.__version__, torch.cuda.get_device_name(0), (x@x).sum().item())"
    Assert-Step "Test 1"

    # Test 2: Blender renders 4 images
    docker compose run --rm -T --name ur16e-gpu lab bash -c "exec blender -b --python-exit-code 1 -P blender/generate_synthetic_dataset.py -- --num-images 4 --samples 4 --seed 42 --engine cycles --out-dir /app/output/$test/smoke 2>&1" | Tee-Object "$dir\smoke.log"
    Assert-Step "Test 2 render"
    $match = Select-String "$dir\smoke.log" -Pattern "render device: (.+)$" | Select-Object -First 1
    if (-not $match) { throw "TEST 2 FAILED: no render device in the log" }
    $device = $match.Matches[0].Groups[1].Value
    $images = @(Get-ChildItem "$dir\smoke\images\train\*.png").Count
    $labels = @(Get-ChildItem "$dir\smoke\labels\train\*.txt").Count
    "Device: $device | Images: $images | Labels: $labels"
    if ($images -ne 4 -or $labels -ne 4 -or $device -notmatch "^GPU/(OPTIX|CUDA)") { throw "TEST 2 FAILED" }
    "OK: Test 2"

    # Test 3: compare with the published 88.29%
    docker compose run --rm --name ur16e-gpu lab python scripts/evaluate_yolo.py --weights weights/best.pt --dataset dataset --split test --imgsz 640 --batch 16 --device 0 --output /app/output/$test/eval_test
    Assert-Step "Test 3 evaluation"
    $new = Get-Content "$dir\eval_test\metrics.json" -Raw | ConvertFrom-Json
    $old = Get-Content "results\baseline\test\metrics.json" -Raw | ConvertFrom-Json
    $a = $new.overall.'mAP50-95'; $b = $old.overall.'mAP50-95'
    "Docker: {0:P4} | Published: {1:P4} | Difference: {2:N4} points" -f $a, $b, (100*($a-$b))
    if ($new.checkpoint_sha256 -ne $old.checkpoint_sha256 -or $new.split_manifest_sha256 -ne $old.split_manifest_sha256 -or [math]::Abs($a-$b) -gt 0.001) { throw "TEST 3 FAILED" }
    "OK: Test 3"
}
```

## 4. Full pipeline

This renders 1,000 images, splits them, trains for 30 epochs and tests the new model once.
It took 65 minutes on the test computer.
It stops if any step fails, or if Blender chooses the CPU. The render log is saved as `render.log`.

The new images are not the same as the published `dataset/`: the current generator also adds Falcon tubes, loose tubes and distractors. Do not compare the new score directly with 88.29%.

```powershell
$run = "full-" + (Get-Date -Format "yyyyMMdd-HHmmss")
& {
    $dir = "runs\docker\$run"
    New-Item -ItemType Directory $dir -ErrorAction Stop | Out-Null
    "Run folder: $dir"

    # Generate 1,000 images
    $cpu = $false
    docker compose run --rm -T --name ur16e-gpu lab bash -c "exec blender -b --python-exit-code 1 -P blender/generate_synthetic_dataset.py -- --num-images 1000 --samples 64 --seed 42 --engine cycles --scene-json --out-dir /app/output/$run/dataset 2>&1" |
        Tee-Object "$dir\render.log" | ForEach-Object {
            $_
            if ($_ -match "render device: CPU") { $cpu = $true; docker stop ur16e-gpu | Out-Null }
        }
    $code = $LASTEXITCODE
    if ($cpu) { throw "STOPPED: Blender chose the CPU. See $dir\render.log" }
    if ($code -ne 0) { throw "STOPPED: render failed (exit code $code). See $dir\render.log" }
    if (-not (Select-String "$dir\render.log" -Pattern "render device: GPU/(OPTIX|CUDA)" -Quiet)) { throw "STOPPED: no GPU line in render.log" }
    $images = @(Get-ChildItem "$dir\dataset\images\train\*.png").Count
    $labels = @(Get-ChildItem "$dir\dataset\labels\train\*.txt").Count
    if ($images -ne 1000 -or $labels -ne 1000) { throw "STOPPED: found $images images and $labels labels" }
    "OK: Render"

    # Split and check
    docker compose run --rm --name ur16e-gpu lab python scripts/yolo_dataset_splitter.py --dataset /app/output/$run/dataset --seed 42 --apply
    Assert-Step "Split"
    docker compose run --rm --name ur16e-gpu lab python scripts/yolo_dataset_splitter.py --dataset /app/output/$run/dataset --seed 42 --check
    Assert-Step "Split check"

    # Train. No --rm: the previews are inside the container
    docker compose run --name ur16e-gpu lab python -u scripts/train_yolo.py --dataset /app/output/$run/dataset --weights yolov8n-obb.pt --epochs 30 --imgsz 640 --batch 16 --device 0 --project /app/output/$run/train --name docker_$run
    Assert-Step "Training"
    Save-GpuContainer -RequirePreviews

    # Final test, once
    docker compose run --rm --name ur16e-gpu lab python scripts/evaluate_yolo.py --weights /app/output/$run/train/docker_$run/weights/best.pt --dataset /app/output/$run/dataset --split test --device 0 --output /app/output/$run/eval_test
    Assert-Step "Final test"
}
```

## 5. If training fails

The pipeline stops and keeps the `ur16e-gpu` container, so that nothing is lost.
**Do not run `docker rm` yourself first.** The log and previews may exist only in the container.

1. If you opened a new PowerShell window, paste the setup block again.
2. Check the container:

   ```powershell
   docker ps -a --filter name=ur16e-gpu
   ```

3. If it says `Up`, training is still running. Wait, or stop it with `docker stop ur16e-gpu`.
4. If it says `Exited`, save everything and then remove the container:

   ```powershell
   Save-GpuContainer
   ```

5. Read `container.log` in the new `runs\docker\saved-<time>\` folder.

More help:

- **`0 preview folder`** is normal if training failed early. Previews are made at the very end.
- **Checkpoints** that were already written are in `runs\docker\<run>\train\`.
- **If saving fails**, the container is kept. Fix the problem and run `Save-GpuContainer` again.
- **If the state is `Created`**, the container never started and has no log or previews. Only then is `docker rm ur16e-gpu` safe.
- **To train again**, you can use the same rendered dataset, but give `--name` a new value.

## 6. Real photo test

This tests a model on the 282 real photos in `dataset/real_test/`. The published result for `weights/best.pt` is 37.28% mAP50-95.

```powershell
$real = "real-" + (Get-Date -Format "yyyyMMdd-HHmmss")
& {
    docker compose run --rm --name ur16e-gpu lab python scripts/eval_real_test.py --weights weights/best.pt --dataset dataset/real_test --imgsz 640 --batch 16 --device 0 --output /app/output/$real
    Assert-Step "Real photo test"
    (Get-Content "runs\docker\$real\metrics.json" -Raw | ConvertFrom-Json).overall
}
```

To test a new model, change `--weights` to `/app/output/<run>/train/docker_<run>/weights/best.pt`.

This is test data. Do not use the score to choose settings.

## Later step

The ControlNet stage needs `requirements-controlnet.txt`, a folder for the downloaded models and a GPU memory check. It is not part of this image yet.
