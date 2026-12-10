# Shared helpers for the setup scripts (sourced, not run).
have_cmd() { command -v "$1" >/dev/null 2>&1; }

# Root on RunPod; the "ubuntu" user with passwordless sudo on Lambda.
SUDO=""
if [[ $EUID -ne 0 ]]; then SUDO="sudo"; fi
apt_install() {
    $SUDO env DEBIAN_FRONTEND=noninteractive apt-get update -qq
    $SUDO env DEBIAN_FRONTEND=noninteractive apt-get install -y "$@"
}

# load_env <repo dir>: export every variable in <repo>/.env (credentials: WANDB_/HF_/GH_/PUSHOVER_...).
load_env() {
    if [[ -f "$1/.env" ]]; then
        set -a
        # shellcheck disable=SC1091
        source "$1/.env"
        set +a
    fi
}
