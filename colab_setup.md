# Running EMAGS-SLAM on Google Colab

> **One-click template:** Open [`emags_slam_colab.ipynb`](./emags_slam_colab.ipynb) directly in Google Colab (`https://colab.research.google.com/github/NaufalGhifari/EMAGS-SLAM/blob/master/emags_slam_colab.ipynb`) instead of copy-pasting cells manually. The steps below document what each cell does.

Google Colab cannot run Docker containers, so this guide sets up an isolated **Python 3.10 Conda environment** directly on a Colab GPU runtime (**T4 16 GB**, **L4 24 GB**, or **A100 40/80 GB**), compiles the 3 public CUDA extensions via [`setup.sh`](./setup.sh), and persists datasets/results on Google Drive.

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

## Step 2 — Install Miniconda (Python 3.10)

Colab's default system Python is 3.11+, whereas `habitat-sim 0.2.4` and `habitat-lab 0.2.4` require **Python 3.10**. Installing Miniconda into `/opt/conda` takes ~45 seconds and avoids compiling Habitat-Sim from C++ source.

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

conda create -y -n habitat python=3.10 cmake=3.26
conda activate habitat

# PyTorch (CUDA 12.1) + headless Habitat-Sim 0.2.4
conda install -y pytorch=2.5.1 torchvision torchaudio pytorch-cuda=12.1 -c pytorch -c nvidia
conda install -y habitat-sim=0.2.4 headless -c aihabitat -c conda-forge
```

*(Note: If Colab's `nvcc` version differs from 12.1, check `nvcc --version` and match `pytorch-cuda` accordingly—e.g. `pytorch-cuda=12.4`—so PyTorch and `nvcc` match when compiling CUDA extensions in Step 5.)*

---

## Step 3 — Install Habitat-Lab 0.2.4 & Python Dependencies

```bash
%%bash
set -e
source /opt/conda/etc/profile.d/conda.sh
conda activate habitat

# Install Habitat-Lab v0.2.4
git clone --depth 1 --branch v0.2.4 https://github.com/facebookresearch/habitat-lab.git /content/habitat-lab
pip install -e /content/habitat-lab/habitat-lab
pip install -e /content/habitat-lab/habitat-baselines

# Core Python dependencies for MonoGS + planning + evaluation
pip install \
  "numpy<2" scipy opencv-python matplotlib imageio tqdm pyyaml pillow \
  yacs omegaconf einops munch easydict rich tensorboardX wandb \
  torchmetrics scikit-learn open3d plyfile trimesh numba \
  numpy-quaternion evo openai ipython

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
cd /content/EMAGS-SLAM

bash setup.sh
```

Verify all imports and CUDA kernels before loading any scene:

```bash
%%bash
source /opt/conda/etc/profile.d/conda.sh
conda activate habitat
cd /content/EMAGS-SLAM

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
cd /content/EMAGS-SLAM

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
cd /content/EMAGS-SLAM

python scripts/verify_glue.py --scene ./data/scene_datasets/Replica/apartment_0/habitat/mesh_semantic.ply
```

Then run the 100-frame offline vanilla smoke test (`frontier_select_method: "combined"`, no `OPENAI_API_KEY` needed):

```bash
%%bash
source /opt/conda/etc/profile.d/conda.sh
conda activate habitat
cd /content/EMAGS-SLAM

export MPLBACKEND=Agg
export MAGNUM_LOG=quiet
export HABITAT_SIM_LOG=quiet

python main.py \
  --slam_config configs/smoke_replica_offline.yml \
  --dataset_type replica \
  --scenes_dir Replica/ \
  --root_path . \
  --log_dir logs/ \
  --scenes_list apartment_0 \
  --debug
```

*(To run the GPT-4o VLM baseline instead, set `export OPENAI_API_KEY="sk-..."` before `python main.py` and use a config with `frontier_select_method: "vlm"`.)*

---

## Step 8 — Inspect Outputs

Once complete, outputs are written to `experiments/GaussianSLAM/apartment_0-smoke-replica-offline/` (synced to your Google Drive if symlinked in Step 6):

- `results.txt` — `psnr`, `depth_mae`, `ssim`, `lpips`, `coverage(m^2)`, `coverage(%)`
- `plot/stats_final.json` & `plot/evo_2dplot_final_*.png` — ATE RMSE & 2D trajectory plot
- `point_cloud/final/point_cloud.ply` — final post-refinement 3DGS map (download and open in [SuperSplat](https://playcanvas.com/supersplat/editor) or Open3D)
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
| `nvcc` / PyTorch CUDA version mismatch during `bash setup.sh` | Check `nvcc --version` on Colab; install the matching `pytorch-cuda` version in Step 2, or install `cuda-nvcc=12.1` inside the conda env (`conda install -y -c nvidia cuda-toolkit=12.1`). |
| `EGL` / `WindowlessContext` error in Habitat-Sim | Confirm `habitat-sim=0.2.4 headless` (not GUI) was installed, and try `export EGL_PLATFORM=surfaceless`. |
| `Evaluate path actions: 0` on a new scene | Check the scene's floor/camera Y height (`agent_state.position[1]` and `sensor_states['rgb'].position[1]`) and adjust `policy.height_lower` / `policy.height_upper` in your YAML config (remember to delete the old run folder's cached `config.yaml` before re-running). |
| Colab disconnects mid-run | Keep `experiments/` symlinked to Google Drive and set `checkpoint_interval: 200` in your YAML so runs auto-resume from the latest checkpoint. |
