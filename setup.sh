#!/usr/bin/env bash
# First-time setup for the H-Net latent training environment.
# Run once on a new pod: bash setup.sh
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$PROJECT_DIR"

# Shared helpers (have_cmd, apt_install, load_env) live in setup/lib.sh; the repo-independent workflow tooling
# (CLIs, Claude Code hooks, the Gemini reviewer, logins) in setup/workflow.sh (see setup/README.md).
# shellcheck disable=SC1091
source "${PROJECT_DIR}/setup/lib.sh"
# .env holds WANDB_/HF_/GH_ creds; the training code also auto-loads it via python-dotenv.
load_env "${PROJECT_DIR}"

mkdir -p runs "${WANDB_DIR:-runs/wandb}"

ensure_python_env() {
    # The pinned kernel wheels are CPython 3.12 builds. Use the system python3 when it is 3.12 and pip may install
    # into it (RunPod). Otherwise create .venv with a Python 3.12 from uv: Ubuntu 24.04 images (e.g. Lambda
    # "GPU Base 24.04") mark the system Python as externally managed, Ubuntu 22.04 images only have 3.10.
    if [[ -n "${VIRTUAL_ENV:-}" ]]; then
        :
    elif [[ -x .venv/bin/python ]]; then
        source .venv/bin/activate
    elif python3 -c "import os, sys, sysconfig; m = os.path.join(sysconfig.get_path('stdlib'), 'EXTERNALLY-MANAGED'); sys.exit(0 if sys.version_info[:2] == (3, 12) and not os.path.exists(m) else 1)"; then
        :
    else
        if ! have_cmd uv; then
            curl -LsSf https://astral.sh/uv/install.sh | sh
            export PATH="${HOME}/.local/bin:${PATH}"
        fi
        uv venv --python 3.12 --seed .venv
        source .venv/bin/activate
        echo "  created .venv (Python 3.12); run 'source .venv/bin/activate' in every new shell"
    fi
    if ! python3 -c "import sys; sys.exit(0 if sys.version_info[:2] == (3, 12) else 1)"; then
        echo "  ERROR: the pinned kernel wheels need Python 3.12, got $(python3 --version)"
        exit 1
    fi
    have_cmd python || ln -sf "$(command -v python3)" "$(dirname "$(command -v python3)")/python"
}

require_env() {
    local missing=0
    for key in WANDB_API_KEY HF_TOKEN GH_TOKEN; do
        if [[ -z "${!key:-}" ]]; then
            echo "  ERROR: required env var $key is not set (see .env)"
            missing=1
        fi
    done
    if [[ $missing -ne 0 ]]; then
        echo "  Fill in .env before running setup."
        exit 1
    fi
}

ensure_ml_stack() {
    # Prebuilt wheels for torch 2.8 / CUDA 12 / cp312, installed with --no-deps so pip can never
    # replace the pod's torch (an unpinned `pip install mamba-ssm` pulls torch 2.15+cu13 and breaks it).
    python3 -c "import torch,sys; sys.exit(0 if torch.__version__.startswith('2.8.0') else 1)" || {
        echo "  torch != 2.8.0 -> installing torch 2.8.0+cu128"
        python3 -m pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 triton==3.4.0 \
            --index-url https://download.pytorch.org/whl/cu128
    }
    local gh=https://github.com tag=cu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64
    python3 -c "import mamba_ssm, causal_conv1d, flash_attn" 2>/dev/null || python3 -m pip install --no-deps \
        "${gh}/Dao-AILab/causal-conv1d/releases/download/v1.5.2/causal_conv1d-1.5.2+${tag}.whl" \
        "${gh}/state-spaces/mamba/releases/download/v2.2.5/mamba_ssm-2.2.5+${tag}.whl" \
        "${gh}/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+${tag}.whl"
    # mamba-ssm 2.2.5 imports old transformers names; latents/__init__.py shims them. A modern
    # transformers would break that import, so keep it uninstalled.
    python3 -m pip uninstall -y transformers >/dev/null 2>&1 || true
    # Official H-Net (goombalab/hnet), pinned commit.
    mkdir -p third_party
    if [[ ! -d third_party/hnet ]]; then
        git clone -q https://github.com/goombalab/hnet.git third_party/hnet
    fi
    git -C third_party/hnet checkout -q 3673fe1217ebeb0d1438c7c71d58d32bdd190ec2
    python3 -m pip install --no-deps -e third_party/hnet
    python3 -m pip install --no-deps -e .   # re-link project after kernels (no torch changes)
    python3 -c "import latents, mamba_ssm, flash_attn; from hnet.models.mixer_seq import HNetForCausalLM; print('  ML stack OK')"
}

ensure_data() {
    # ~8.6GB download + ~10 min tokenization (128 cores). Skip with SKIP_DATA=1.
    if [[ "${SKIP_DATA:-0}" == "1" ]]; then echo "  SKIP_DATA=1, skipping"; return; fi
    if [[ -f data/fwe/train.u8 && -f data/fwe/val.u8 ]]; then echo "  data/fwe already prepared"; return; fi
    python3 -c "
from huggingface_hub import hf_hub_download
for s in ['000','001','002','013']:
    print(hf_hub_download('HuggingFaceFW/fineweb-edu', f'sample/10BT/{s}_00000.parquet', repo_type='dataset', local_dir='data/raw'))
"
    python3 -m latents.prepare_data
}

echo "=== H-Net Latents Setup ==="
ensure_python_env

python_version=$(python3 --version 2>&1 | awk '{print $2}')
echo "Python: $python_version"
if python3 -c "import sys; assert sys.version_info >= (3, 10)" 2>/dev/null; then
    echo "  OK (>= 3.10)"
else
    echo "  ERROR: Python >= 3.10 required"
    exit 1
fi

require_env

echo ""
echo "=== Installing dependencies ==="
python3 -m pip install --upgrade pip setuptools wheel
# torch is preinstalled on the pod; don't touch it.
if [[ -f "${PROJECT_DIR}/pyproject.toml" ]]; then
    python3 -m pip install -e ".[dev]"
else
    python3 -m pip install datasets einops wandb python-dotenv
fi

echo ""
echo "=== Installing GPU kernels + official H-Net (pinned) ==="
ensure_ml_stack

echo ""
echo "=== Preparing data (FineWeb-Edu sample-10BT -> byte/GPT-2 streams) ==="
ensure_data

echo ""
bash "${PROJECT_DIR}/setup/workflow.sh"

echo ""
echo "=== GPU Check ==="
python3 -c "
import torch
if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    print(f'  CUDA available: {torch.cuda.get_device_name(0)}')
    print(f'  CUDA version: {torch.version.cuda}')
    print(f'  GPU memory: {props.total_memory / 1e9:.1f} GB')
else:
    print('  WARNING: No CUDA GPU detected')
"

echo ""
echo "=== Setup Complete ==="
echo ""
echo "Notes:"
echo "  - .env is auto-loaded by setup (WANDB_API_KEY, HF_TOKEN, GH_TOKEN, optional PUSHOVER_*)"
echo "  - Gemini reviewer: sign in once per pod (Claude does it from the chat: setup/neon_login.sh); off: touch ~/.claude/neon/off"
echo "  - train: python -m latents.train configs/<cfg>.yaml [key=value ...]   (see README.md)"
echo "  - ladder: bash scripts/ladder/run_all.sh [--gpus 0,1,2] ; table: python scripts/ladder.py report"
if [[ -n "${VIRTUAL_ENV:-}" ]]; then echo "  - new shells: source ${VIRTUAL_ENV}/bin/activate"; fi
