# Workstation Reference -- SentinelDrift

> Team onboarding guide for WM9B7 lab machines.
> Your machine may differ from the reference spec below -- adapt GPU/CUDA steps accordingly.

---

## Hardware (Reference Spec)

| Component | Spec |
|-----------|------|
| OS | Windows 11 Pro 64 for Workstations |
| CPU | Intel Xeon W7-3545 (24 cores, 4.80 GHz) |
| RAM | 128 GB DDR5 ECC (4 x 32 GB) |
| GPU | NVIDIA RTX PRO 5000 Blackwell 48 GB (sm_120) |
| Storage | 1 TB NVMe SSD |

> This is the tested reference machine. If your GPU is different, see [GPU / CUDA Setup](#gpu--cuda-setup) to choose the correct PyTorch install.

---

## Admin Access Restrictions

Lab machines are IT-managed. These restrictions apply on all accounts:

- **No admin access** -- no elevation for installs.
- **`pip` is blocked by Group Policy** -- always use `python -m pip` instead.
- **Direct app installs are blocked** -- use Anaconda (pre-installed by IT) or `python -m pip`.
- **`conda update conda` is permission-denied** -- don't update base; create project envs only.
- **conda write permissions** may be restricted. If `conda env create` fails with a write error, redirect to user space:

```powershell
conda config --add pkgs_dirs  C:\Users\<your_username>\.conda\pkgs
conda config --add envs_dirs  C:\Users\<your_username>\.conda\envs
```

---

## First-Time Setup

The fastest path is the automated setup script:

```powershell
powershell -ExecutionPolicy Bypass -File setup_env.ps1
```

This creates the `sentineldrift` conda environment, installs PyTorch with the correct CUDA version, downloads NLTK data, and verifies GPU + imports.

For manual step-by-step setup, see **README.md > Setup > Option B**.

> **Note:** `setup_env.ps1` currently installs PyTorch with `cu128` (Blackwell). If your GPU needs a different CUDA version, run the script first, then reinstall PyTorch manually using the correct index URL from the [GPU table below](#choosing-your-pytorch-cuda-version).

---

## Environment Overview

SentinelDrift uses a **single** conda environment.

| Item | Value |
|------|-------|
| Environment name | `sentineldrift` |
| Python version | 3.11 |
| Defined in | `environment.yml` |
| Resolved deps | `requirements.txt` |

### Key dependency pins

| Package | Pin | Reason |
|---------|-----|--------|
| `numpy` | `==1.26.4` | pyabsa -> spacy -> thinc requires numpy < 2.0 |
| `pyabsa` | `==2.4.2` | Known working version with transformers 5.x compatibility patch |
| `transformers` | `>=5.4` | HuggingFace ecosystem; requires monkey-patch for PyABSA (see [Dependency Gotchas](#dependency-gotchas)) |

### Why PyTorch is not in environment.yml

PyTorch requires a custom `--index-url` pointing to a GPU-specific wheel index (e.g. `cu128`). Including this in `environment.yml` would break pip resolution for every other package. PyTorch is installed separately -- either by `setup_env.ps1` or manually.

---

## Conda Workarounds

### Activating the environment in PowerShell

`conda activate` may silently stay on base Python, especially in VS Code terminals. Fix:

```powershell
# Option 1: source the hook first (run once per terminal session)
& "C:\ProgramData\anaconda3\shell\condabin\conda-hook.ps1"
conda activate sentineldrift
python --version   # verify it's 3.11

# Option 2: bypass activation entirely (safe for one-off commands)
conda run -n sentineldrift python --version
```

### Installing packages

```powershell
# Always use python -m pip, never bare pip
conda run -n sentineldrift python -m pip install <package>
```

When installing multiple packages with version constraints, do it in a **single command** so the resolver sees all constraints at once.

### Launching Jupyter

**Anaconda Navigator:** Home tab -> select `sentineldrift` from "Applications on" dropdown -> Launch Jupyter Notebook.

**Terminal:**

```powershell
conda run -n sentineldrift jupyter notebook
```

---

## GPU / CUDA Setup

### Identifying your GPU

```powershell
# From any terminal (no conda env needed)
nvidia-smi
```

Look for the GPU name and CUDA version in the output.

### Choosing your PyTorch CUDA version

Match your GPU architecture to the correct PyTorch index URL:

| GPU family | Architecture | PyTorch index URL |
|------------|-------------|-------------------|
| RTX 40-series (Ada Lovelace) | sm_89 | `https://download.pytorch.org/whl/cu124` |
| RTX 50-series / RTX PRO 5000 (Blackwell) | sm_120 | `https://download.pytorch.org/whl/cu128` |
| Older (Ampere, Turing, etc.) | sm_80, sm_75 | `https://download.pytorch.org/whl/cu124` |
| No GPU / CPU only | -- | `https://download.pytorch.org/whl/cpu` |

> Check the [PyTorch get-started page](https://pytorch.org/get-started/locally/) if your GPU isn't listed.

### Installing PyTorch

```powershell
# Replace <index-url> with the URL from the table above
conda run -n sentineldrift python -m pip install torch torchvision torchaudio `
    --index-url <index-url> `
    --extra-index-url https://pypi.org/simple
```

> **`--extra-index-url` is mandatory.** Without it, `--index-url` replaces PyPI entirely and packages like `scipy`, `scikit-learn`, etc. won't resolve.

### Blackwell-specific notes (RTX PRO 5000 / sm_120)

The Blackwell architecture (`sm_120`) is only supported in cu128 wheels. Two common failure modes:

| Symptom | Cause | Fix |
|---------|-------|-----|
| `torch` imports fine but GPU ops fail: `no kernel image is available` | Installed cu124 (no sm_120 kernels) | Reinstall with `cu128` index URL |
| Same error | Installed from `conda pytorch` channel (deprecated past PyTorch 2.5) | Reinstall via pip with `cu128` index URL |

### Verifying your GPU setup

```powershell
conda run -n sentineldrift python -c "
import torch
print(f'PyTorch {torch.__version__}, CUDA {torch.version.cuda}')
print(f'Arch list: {torch.cuda.get_arch_list()}')
if torch.cuda.is_available():
    print(f'GPU: {torch.cuda.get_device_name(0)}')
    print(f'VRAM: {torch.cuda.get_device_properties(0).total_mem / 1e9:.1f} GB')
else:
    print('WARNING: No GPU detected')
"
```

---

## Dependency Gotchas

### PyABSA + transformers 5.x compatibility

`transformers >= 5.0` removed `is_decoder` from `PreTrainedConfig`. PyABSA uses DeBERTa-v2 which expects this attribute. The fix is a monkey-patch applied at import time in `src/absa/pyabsa_runner.py`:

```python
from transformers import DebertaV2Config
if not hasattr(DebertaV2Config, "is_decoder"):
    DebertaV2Config.is_decoder = False
```

This is already handled in the codebase -- no action needed unless you're writing new code that imports PyABSA directly.

### numpy hard pin

`numpy` is pinned to `1.26.4` because the chain `pyabsa -> spacy -> thinc` requires `numpy < 2.0`. Do not upgrade numpy -- it will break the ABSA pipeline.

### Notebook validation

After manually editing any `.ipynb` file, always validate the JSON:

```powershell
conda run -n sentineldrift python -c "import json; json.load(open('notebooks/YOUR_NOTEBOOK.ipynb'))"
```

Corrupted notebook JSON causes silent failures in Jupyter.

---

## Dashboard (React)

The interactive dashboard is a separate React/Vite/Tailwind app under `dashboard/react/`. It does **not** use the conda environment.

```powershell
cd dashboard/react
npm install
npm run dev
```

> Requires Node.js. If Node is not available on your machine, ask IT or use a portable install.

---

## Troubleshooting

| Symptom | Fix |
|---------|-----|
| `conda activate sentineldrift` stays on base Python | Run `& "C:\ProgramData\anaconda3\shell\condabin\conda-hook.ps1"` first, or use `conda run -n sentineldrift ...` |
| `pip install` blocked by Group Policy | Use `python -m pip install` instead |
| `conda env create` write permission error | Add user-space dirs with `conda config` (see [Admin Access Restrictions](#admin-access-restrictions)) |
| `torch` imports but GPU ops fail with `no kernel image` | Wrong CUDA version for your GPU. Reinstall PyTorch with the correct index URL (see [GPU table](#choosing-your-pytorch-cuda-version)) |
| `pyabsa` import error mentioning `is_decoder` | `transformers >= 5.0` compat issue. Already patched in `src/absa/pyabsa_runner.py`. If writing new code, apply the monkey-patch (see [Dependency Gotchas](#dependency-gotchas)) |
| `numpy` version conflict or `numpy >= 2.0` pulled in | Something overrode the pin. Run: `conda run -n sentineldrift python -m pip install numpy==1.26.4` |
| Notebook won't open or cells missing after edit | JSON corruption. Validate with `python -c "import json; json.load(open('FILE'))"` and fix syntax errors |
| Non-torch packages not found during PyTorch install | Missing `--extra-index-url https://pypi.org/simple` in the pip command |
| `NLTK punkt_tab not found` error in ABSA | Run: `conda run -n sentineldrift python -c "import nltk; nltk.download('punkt_tab')"` |
| React dashboard `npm install` fails | Check Node.js is installed. If not available, ask IT or use portable Node |
