#!/usr/bin/env bash
# Repo-independent workflow tooling for a GPU pod (RunPod / Lambda), shared by every project:
#   Node + Codex CLI, tmux, GitHub CLI, bubblewrap, Hugging Face CLI, Claude Code CLI,
#   Claude Code -> Pushover notifications (setup/pushover.sh),
#   Gemini 4 Neon as an automatic reviewer for Claude Code (setup/neon.sh) and its sign-in (setup/neon_login.sh),
#   logins for gh / hf / wandb from <repo>/.env.
# usage (from any repo that contains this folder): bash setup/workflow.sh
# Skips: SKIP_NEON=1 (no reviewer). A project's own setup.sh does its Python / ML stack / data and then calls this.
set -euo pipefail
SETUP_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "${SETUP_DIR}/.." && pwd)"
# shellcheck disable=SC1091
source "${SETUP_DIR}/lib.sh"
load_env "${PROJECT_DIR}"

ensure_node_tooling() {
    export NVM_DIR="${HOME}/.nvm"
    if [[ ! -s "${NVM_DIR}/nvm.sh" ]]; then
        echo "Installing nvm"
        curl -fsSL https://raw.githubusercontent.com/nvm-sh/nvm/master/install.sh | bash
    fi
    set +u
    # shellcheck disable=SC1091
    . "${NVM_DIR}/nvm.sh"
    [[ -s "${NVM_DIR}/bash_completion" ]] && . "${NVM_DIR}/bash_completion"
    nvm install --lts
    nvm use --lts
    nvm alias default 'lts/*'
    set -u
    echo "Installing Codex CLI"
    npm install -g @openai/codex
}

ensure_gh_cli() {
    if have_cmd gh; then return; fi
    echo "Installing GitHub CLI"
    apt_install gh
}

ensure_tmux() {
    if have_cmd tmux; then return; fi
    echo "Installing tmux"
    apt_install tmux
}

ensure_bwrap() {
    if have_cmd bwrap; then return; fi
    echo "Installing bwrap"
    apt_install bubblewrap
}

ensure_hf_cli() {
    if have_cmd hf; then return; fi
    echo "Installing Hugging Face CLI"
    python3 -m pip install -U "huggingface_hub[cli]"
}

ensure_claude_cli() {
    export PATH="${HOME}/.local/bin:${PATH}"
    if have_cmd claude; then return; fi
    echo "Installing Claude CLI"
    curl -fsSL https://claude.ai/install.sh | bash
    echo 'export PATH="$HOME/.local/bin:$PATH"' >> ~/.bashrc
    export PATH="$HOME/.local/bin:$PATH"
}

configure_optional_auth() {
    if have_cmd gh; then
        if [[ -n "${GH_TOKEN:-}" ]]; then
            printf '%s' "$GH_TOKEN" | gh auth login --with-token >/dev/null 2>&1 || true
        fi
        gh auth setup-git || true
        gh auth status || true
    fi
    if have_cmd hf; then
        if [[ -n "${HF_TOKEN:-}" ]]; then
            hf auth login --token "$HF_TOKEN" >/dev/null 2>&1 || true
        fi
        hf auth whoami || true
    fi
    if have_cmd wandb; then
        if [[ -n "${WANDB_API_KEY:-}" ]]; then
            wandb login --relogin "$WANDB_API_KEY" >/dev/null 2>&1 || true
        fi
    fi
}


ensure_neon_reviewer() {
    # Optional: SKIP_NEON=1 skips it, and a failure only warns. Must run after setup/pushover.sh, which replaces the
    # whole Stop hook list; this adds its own Stop hook back. No API key: a one-time Google sign-in per pod.
    if [[ "${SKIP_NEON:-0}" == "1" ]]; then echo "  SKIP_NEON=1, skipping"; return; fi
    bash "${SETUP_DIR}/neon.sh" || { echo "  WARNING: Neon reviewer setup failed (optional, continuing)"; return; }
    # Sign-in: try to get the Google link straight to the phone (Pushover). If agy first shows a menu, Claude on the pod
    # finishes it at the start of its next session (CLAUDE.md, "Gemini reviewer sign-in").
    if ! bash "${SETUP_DIR}/neon_login.sh" status >/dev/null 2>&1; then
        echo "  Neon reviewer not signed in: trying to send the sign-in link to your phone"
        bash "${SETUP_DIR}/neon_login.sh" start >/dev/null 2>&1 || true
        bash "${SETUP_DIR}/neon_login.sh" link 20 \
            || echo "  (agy shows a menu first: ask Claude on the pod to sign in the reviewer, or run agy yourself)"
    fi
}

echo "=== Workflow tooling (setup/workflow.sh) ==="
ensure_node_tooling
ensure_tmux
ensure_gh_cli
ensure_bwrap
ensure_hf_cli
ensure_claude_cli
bash "${SETUP_DIR}/pushover.sh"
ensure_neon_reviewer

echo ""
echo "=== Auth Check ==="
configure_optional_auth
