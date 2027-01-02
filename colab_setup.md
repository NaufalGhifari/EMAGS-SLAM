# Running EMAGS-SLAM on Google Colab

> **One-click template:** Open [`emags_slam_colab.ipynb`](./emags_slam_colab.ipynb) directly in Google Colab (`https://colab.research.google.com/github/NaufalGhifari/EMAGS-SLAM/blob/master/emags_slam_colab.ipynb`) instead of copy-pasting cells manually. The steps below document what each cell does.

Google Colab cannot run Docker containers, so this guide sets up an isolated **Python 3.9 Conda environment** directly on a Colab GPU runtime (**T4 16 GB**, **L4 24 GB**, or **A100 40/80 GB**), compiles the 3 public CUDA extensions via [`setup.sh`](./setup.sh), and persists datasets/results on Google Drive.

> **Runtime requirement:** In Colab, go to **Runtime → Change runtime type → Hardware accelerator → GPU** (T4 works for smoke tests; L4 or A100 recommended for full 2,000-frame HM3D/Gibson runs).

---

## Step 1 — Verify GPU & Mount Google Drive

Run in Cell 1:

```python
from google.colab import drive
drive.mount('/content/drive')

!nvidia-smi
```

Create persistent folders on Google Drive for datasets and experiment outputs:

```bash
%%bash
mkdir -p /content/drive/MyDrive/EMAGS-SLAM/data/scene_datasets
mkdir -p /content/drive/MyDrive/EMAGS-SLAM/experiments
```

---

## Step 2 — Install Miniconda (Python 3.9)

Colab's default system Python is 3.11+, whereas pre-built `habitat-sim=0.2.4` conda binaries require **Python 3.9** (matching [`README.md:78`](./README.md#L78)). Installing Miniconda into `/opt/conda` takes ~45 seconds and avoids compiling Habitat-Sim from C++ source.

```bash
%%bash
set -e
if [ ! -d "/opt/conda" ]; then
  wget -q https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O /tmp/miniconda.sh
  bash /tmp/miniconda.sh -b -p /opt/conda
  rm /tmp/miniconda.sh
fi
/opt/conda/bin/conda --version
```

Create the `habitat` environment with PyTorch + CUDA 12.1 and headless Habitat-Sim 0.2.4:

```bash
%%bash
set -e
source /opt/conda/etc/profile.d/conda.sh
unset PYTHONPATH

# Accept Anaconda channel Terms of Service non-interactively (required by recent Miniconda)
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main 2>/dev/null || true
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r 2>/dev/null || true

conda create -y -n habitat python=3.9 cmake=3.26
conda activate habitat

# Headless Habitat-Sim 0.2.4 + ninja + hermetic CUDA 12.1 toolkit (matches torch cu121
# regardless of Colab host CUDA version) + PyTorch cu121 wheel via pip
conda install -y habitat-sim=0.2.4 headless "numpy<2" ninja \
  cuda-nvcc=12.1.105 cuda-cudart-dev=12.1.105 cuda-cccl=12.1.109 \
  -c nvidia/label/cuda-12.1.1 -c aihabitat -c conda-forge
pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121
```

*(Note: If Colab's `nvcc` version differs from 12.1, check `nvcc --version` and match `pytorch-cuda` accordingly—e.g. `pytorch-cuda=12.4`—so PyTorch and `nvcc` match when compiling CUDA extensions in Step 5.)*

---

## Step 3 — Install Habitat-Lab 0.2.4 & Python Dependencies

```bash
%%bash
set -e
source /opt/conda/etc/profile.d/conda.sh
conda activate habitat
unset PYTHONPATH

# Install Habitat-Lab v0.2.4
git clone --depth 1 --branch v0.2.4 https://github.com/facebookresearch/habitat-lab.git /content/habitat-lab
pip install -e /content/habitat-lab/habitat-lab
pip install -e /content/habitat-lab/habitat-baselines

# Core Python dependencies for MonoGS + planning + evaluation
# (matplotlib>=3.8, scipy>=1.11, tensorboard>=2.15, protobuf<5 override older
# builds pulled in by habitat-sim / habitat-baselines v0.2.4)
pip install \
  "numpy<2" "scipy>=1.11,<1.14" opencv-python "matplotlib>=3.8,<3.10" imageio tqdm pyyaml pillow \
  yacs omegaconf einops munch easydict rich tensorboardX "tensorboard>=2.15,<2.20" "protobuf==3.20.1" "wandb==0.18.7" \
  torchmetrics scikit-learn open3d plyfile trimesh numba \
  numpy-quaternion evo openai ipython rerun-sdk

# Configure headless plotting for evo
evo_config set plot_backend Agg
```

---

## Step 4 — Clone EMAGS-SLAM (with Submodules)

All 3 CUDA submodules (`simple-knn`, `diff-gaussian-rasterization-w-pose`, `diff-eig`) use public HTTPS URLs—no SSH keys required.

```bash
%%bash
set -e
cd /content
git clone --recursive https://github.com/NaufalGhifari/EMAGS-SLAM.git
cd /content/EMAGS-SLAM
git submodule status --recursive
```

*(If your repository is private, clone with a GitHub Personal Access Token: `https://<TOKEN>@github.com/NaufalGhifari/EMAGS-SLAM.git`.)*

---

## Step 5 — Compile the 3 CUDA Extensions (`setup.sh`)

[`setup.sh`](./setup.sh) automatically detects the active Colab GPU compute capability (`7.5` for T4, `8.9` for L4, `8.0` for A100) and builds `simple-knn`, `diff-gaussian-rasterization-w-pose`, and `diff-eig`:

```bash
%%bash
set -e
source /opt/conda/etc/profile.d/conda.sh
conda activate habitat
unset PYTHONPATH
cd /content/EMAGS-SLAM

# CUDA 12.1 nvcc requires GCC <= 12 (Colab Ubuntu 24.04 defaults to GCC 13)
apt-get update -qq && apt-get install -y -qq g++-12 >/dev/null
export CC=/usr/bin/gcc-12 CXX=/usr/bin/g++-12 CUDAHOSTCXX=/usr/bin/g++-12
export CUDA_HOME="$CONDA_PREFIX"
export PATH="$CUDA_HOME/bin:$PATH"
bash setup.sh
```

Verify all imports and CUDA kernels before loading any scene:

```bash
%%bash
source /opt/conda/etc/profile.d/conda.sh
conda activate habitat
unset PYTHONPATH
cd /content/EMAGS-SLAM

# Register NVIDIA EGL ICD so headless Habitat-Sim renders on the Colab GPU
if [ -f "/usr/lib64-nvidia/libEGL_nvidia.so.0" ] && [ ! -f "/usr/share/glvnd/egl_vendor.d/10_nvidia.json" ]; then
  mkdir -p /usr/share/glvnd/egl_vendor.d
  printf '{"file_format_version":"1.0.0","ICD":{"library_path":"libEGL_nvidia.so.0"}}\n' > /usr/share/glvnd/egl_vendor.d/10_nvidia.json
fi

export MPLBACKEND=Agg
python scripts/verify_glue.py
python -c "import torch; from simple_knn._C import distCUDA2; print('distCUDA2 OK:', distCUDA2(torch.randn(1000, 3, device='cuda')).shape)"
```

Expected output: `ALL CHECKS PASSED.` and `distCUDA2 OK: torch.Size([1000])`.

---

## Step 6 — Link Datasets & Persistent Output Directory

### Option A — Use your dataset stored on Google Drive (Recommended)
Upload your scene folder (e.g. `Replica/apartment_0` or Gibson/HM3D `.glb` scenes) to `/content/drive/MyDrive/EMAGS-SLAM/data/scene_datasets/`, then copy to local SSD (faster I/O than streaming meshes over Drive) and symlink `experiments/` back to Drive so results survive disconnects:

```bash
%%bash
set -e
cd /content/EMAGS-SLAM

# Copy datasets to local Colab SSD for fast Habitat-Sim loading
cp -r /content/drive/MyDrive/EMAGS-SLAM/data ./data

# Symlink experiments/ directly to Google Drive so outputs persist automatically
rm -rf ./experiments
ln -s /content/drive/MyDrive/EMAGS-SLAM/experiments ./experiments
```

*(For Replica scenes like `apartment_0`, ensure `data/scene_datasets/Replica/apartment_0/habitat/replica_stage.stage_config.json` exists; if not, run `echo '{}' > data/scene_datasets/Replica/apartment_0/habitat/replica_stage.stage_config.json`.)*

### Option B — Quick Sanity Check with Habitat's Free Built-In Test Scene (~20 MB)
If you don't have Replica/Gibson/HM3D uploaded yet:

```bash
%%bash
source /opt/conda/etc/profile.d/conda.sh
conda activate habitat
unset PYTHONPATH
cd /content/EMAGS-SLAM

export MPLBACKEND=Agg
python -m habitat_sim.utils.datasets_download --uids habitat_test_scenes --data-path ./data
python scripts/verify_glue.py --scene ./data/scene_datasets/habitat-test-scenes/skokloster-castle.glb
```

---

## Step 7 — Run the Offline Baseline Smoke Test

First verify Habitat-Sim kinematics & state round-trip on your scene:

```bash
%%bash
source /opt/conda/etc/profile.d/conda.sh
conda activate habitat
unset PYTHONPATH
cd /content/EMAGS-SLAM

# Register NVIDIA EGL ICD so headless Habitat-Sim renders on the Colab GPU
if [ -f "/usr/lib64-nvidia/libEGL_nvidia.so.0" ] && [ ! -f "/usr/share/glvnd/egl_vendor.d/10_nvidia.json" ]; then
  mkdir -p /usr/share/glvnd/egl_vendor.d
  printf '{"file_format_version":"1.0.0","ICD":{"library_path":"libEGL_nvidia.so.0"}}\n' > /usr/share/glvnd/egl_vendor.d/10_nvidia.json
fi

export MPLBACKEND=Agg
python scripts/verify_glue.py --scene ./data/scene_datasets/Replica/apartment_0/habitat/mesh_semantic.ply
```

Then run the 100-frame offline vanilla smoke test (`frontier_select_method: "combined"`, no `OPENAI_API_KEY` needed). Using `!bash` + `python -u` (instead of `%%bash`) streams logs and `tqdm` progress bars **live** in Colab:

```python
import pathlib

script = r'''set -e
source /opt/conda/etc/profile.d/conda.sh
conda activate habitat
unset PYTHONPATH
cd /content/EMAGS-SLAM

export PYTHONUNBUFFERED=1
export MPLBACKEND=Agg
export MAGNUM_LOG=quiet
export HABITAT_SIM_LOG=quiet

python -u main.py \
  --slam_config configs/smoke_replica_offline.yml \
  --dataset_type replica \
  --scenes_dir Replica/ \
  --root_path . \
  --log_dir logs/ \
  --scenes_list apartment_0 \
  --debug \
  --record_replay
'''
pathlib.Path("/tmp/run_emags.sh").write_text(script)
!bash /tmp/run_emags.sh
```

*(To run the GPT-4o VLM baseline instead, set `export OPENAI_API_KEY="sk-..."` before `python main.py` and use a config with `frontier_select_method: "vlm"`.)*

---

## Step 8 — Inspect Outputs

Once complete, outputs are written to `experiments/GaussianSLAM/apartment_0-smoke-replica-offline/` (synced to your Google Drive if symlinked in Step 6):

- `results.txt` — `psnr`, `depth_mae`, `ssim`, `lpips`, `coverage(m^2)`, `coverage(%)`
- `plot/stats_final.json` & `plot/evo_2dplot_final_*.png` — ATE RMSE & 2D trajectory plot
- `metrics_summary.json` / `metrics_summary.csv` & `experiments/GaussianSLAM/benchmark_summary.csv` — unified reconstruction, ATE, GPU FIM eval count, and per-module `runtime_breakdown`
- `point_cloud/final/point_cloud.ply` — final post-refinement 3DGS map (download and open in [SuperSplat](https://playcanvas.com/supersplat/editor) or Open3D)
- `replay.rrd` *(when `--record_replay` is enabled)* — interactive 3D timeline recording of the growing 3DGS map, moving camera frustum, trajectories, occupancy grid, planned paths, and metrics (download from Drive and run `rerun replay.rrd` locally or drop into [app.rerun.io](https://app.rerun.io))
- `occ_*.png`, `tracking/*.png`, `pathviz/gt_pos_path_*.png`, `top_down_eval_viz.png` — occupancy, rendering, and coverage visualizations

Quick inline preview in a Colab cell:

```python
import glob
from IPython.display import Image, display

run_dir = "/content/EMAGS-SLAM/experiments/GaussianSLAM/apartment_0-smoke-replica-offline"
print(open(f"{run_dir}/results.txt").read())
print(open(f"{run_dir}/plot/stats_final.json").read())

for p in [f"{run_dir}/top_down_eval_viz.png", f"{run_dir}/tracking/0095.png", f"{run_dir}/occ_92.png"]:
    if glob.glob(p):
        display(Image(filename=p))
```

---

## Troubleshooting on Colab

| Symptom | Fix |
|---|---|
| `nvcc` / PyTorch CUDA or GCC version mismatch during `bash setup.sh` | Ensure `cuda-nvcc=12.1.105` is installed in the `habitat` conda env, `g++-12` is installed via `apt-get`, and `CC`/`CXX`/`CUDAHOSTCXX` point to `gcc-12`/`g++-12` before running `bash setup.sh`. |
| `AttributeError: module 'matplotlib' has no attribute '__version_info__'` | Conda's `habitat-sim=0.2.4` installs `matplotlib 3.3.2`, which breaks both Colab's `MPLBACKEND=matplotlib_inline` and `matplotlib.colormaps` in `planning/astar.py`. Run `pip install -q "numpy<2" "matplotlib>=3.8,<3.10" "scipy>=1.11,<1.14"` and `export MPLBACKEND=Agg`. |
| `TypeError: Descriptors cannot be created directly` or `wandb` `protobuf` conflict | `habitat-baselines 0.2.4` requires `protobuf==3.20.1`, while `wandb>=0.20` dropped `protobuf 3.x` support. Pin both together: `pip install -q "protobuf==3.20.1" "wandb==0.18.7"`. |
| `unable to find CUDA device 0 among 1 EGL devices` (`WindowlessContext`) | Colab mounts `/usr/lib64-nvidia/libEGL_nvidia.so.0` without registering its GLVND ICD JSON. Create `/usr/share/glvnd/egl_vendor.d/10_nvidia.json` pointing to `libEGL_nvidia.so.0` (handled automatically in Step 5 / Cell 6). |
| `Evaluate path actions: 0` on a new scene | Check the scene's floor/camera Y height (`agent_state.position[1]` and `sensor_states['rgb'].position[1]`) and adjust `policy.height_lower` / `policy.height_upper` in your YAML config (remember to delete the old run folder's cached `config.yaml` before re-running). |
| Colab disconnects mid-run | Keep `experiments/` symlinked to Google Drive and set `checkpoint_interval: 200` in your YAML so runs auto-resume from the latest checkpoint. |
