# CMSR: Calibrated Matching with Semantic Reshaping

The minimal workflow uses BiomedCoOp prompts, Static-SVF, support recalibration (`trainers/srm.py`) and image-conditioned semantic reshaping (`trainers/icsr.py`). Run commands from the project root. The training code depends on specific versions of Dassl and OpenCLIP, which are restored locally rather than bundled in this repository.

## Installation

Install [Git](https://git-scm.com/downloads) and Python 3.10. Open a terminal at the repository root, create a clean Python 3.10 environment and activate it. For CUDA, install the matching PyTorch 2.7.1 and torchvision 0.22.1 builds first (the development environment used CUDA 12.8).

```bash
git --version
python -m pip install -r requirements.txt
python tools/prepare_frameworks.py
python train.py --help
```

The preparation script downloads the [BiomedCoOp source snapshot](https://github.com/HealthX-Lab/BiomedCoOp/tree/23710b0b867e8cb4a5ea95b0ccbaa5e35203db0d), extracts only the required framework files and licenses, applies `tools/dassl.patch` to five Dassl files with Git, and verifies the resulting runtime against a fixed SHA-256 digest. It creates `Dassl.pytorch/` and `open_clip/` next to `train.py`. Do not substitute generic pip releases. If verification reports an existing mismatch, move both framework directories aside and rerun the preparation command. Run this command before training or evaluation, including after downloading the repository as a ZIP. The first training run also needs access to [BiomedCLIP weights](https://huggingface.co/microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224).

## Data and checks

No dataset images, feature caches or per-image split lists are distributed with this code. Download the required dataset from the [BiomedCoOp authors on Hugging Face](https://huggingface.co/datasets/TahaKoleilat/BiomedCoOp/tree/main) and follow its access and usage terms. Extract only the datasets you need and preserve the original class folders and filenames:

```text
data/BUSI/benign_tumor/...
data/CHMNIST/adipose_tissue/...
data/Kvasir/dyed_lifted_polyps/...
data/LungColon/colon_adenocarcinoma/...
```

Install the matching author split separately. The preparation tool downloads JSON only, verifies it against `configs/datasets/official_splits.json`, and never generates a partition. For a damaged JSON, use `--restore-official`. The example below uses CHMNIST; substitute the exact folder name for preparation and its lowercase form for the experiment commands.

```powershell
$env:PYTHONPATH = "$PWD;$PWD\Dassl.pytorch"
python tools/prepare_official_splits.py --datasets CHMNIST
python tools/prepare_official_splits.py --datasets CHMNIST --check-only
python reproduce.py check --dataset chmnist --shots 8
```

`check` verifies the split and parses both configurations. It does not load images, models or checkpoints.

## Training and evaluation

```powershell
python reproduce.py train --dataset chmnist --shots 8
python reproduce.py evaluate --dataset chmnist --shots 8 --fusion-weight 0.35
```

Training runs baseline and static models for 100 epochs for seeds 1, 2 and 3. Evaluation expects those final checkpoints and their manifests in `output/cmsr_minimal/upstream`. It fits SRM from training features, selects the static share on sampled validation across seeds, trains eight ICSR heads per seed and reports per-seed metrics in `output/cmsr_minimal/chmnist/shots_8/metrics.json`. Use a separate `--output-root` for an independent run. A fixed `--static-weight` bypasses validation selection. The ICSR share (`--fusion-weight`) must be specified before testing; 0.35 is the historical CHMNIST validation choice, not a universal default. Do not tune on test results.

Supported dataset keys: `busi`, `chmnist`, `kvasir`, `lungcolon`. Shots: 1, 2, 4, 8, 16. New runs do not consume historical feature dumps. End-to-end paper scores have not been revalidated after refactoring.

Based on Health-X Lab BiomedCoOp, Dassl, OpenCLIP and VICO-UoE/CDPS. See `LICENSE`, `CDPS_LICENSE`, `DASSL_LICENSE` and the restored `open_clip/LICENSE`.
