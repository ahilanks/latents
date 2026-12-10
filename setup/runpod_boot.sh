#!/usr/bin/env bash
# Runs on the pod at boot (setup/runpod_launch.py passes it in BOOT_B64): clone, write .env from the pod's
# environment, run setup.sh. Log: /workspace/setup.log; /workspace/SETUP_DONE holds setup.sh's exit code.
REPO_URL="${REPO_URL:-https://github.com/ahilanks/latents}"
DIR="/workspace/$(basename "$REPO_URL" .git)"
cd /workspace
[[ -d "$DIR" ]] || until git clone "$REPO_URL" "$DIR"; do sleep 5; done
cd "$DIR"

[[ -n "${runpod_key:-}" ]] && export RUNPOD_API_KEY="$runpod_key"
[[ -n "${GH_TOKEN:-}" ]] && export GITHUB_API_KEY="$GH_TOKEN"
umask 077
: > .env
for k in WANDB_API_KEY HF_TOKEN GH_TOKEN GITHUB_API_KEY runpod_key RUNPOD_API_KEY AWS_ACCESS_KEY_ID \
         AWS_SECRET_ACCESS_KEY lambda_key PUSHOVER_APPLICATION_KEY PUSHOVER_KEY; do
    [[ -n "${!k:-}" ]] && printf "%s='%s'\n" "$k" "${!k}" >> .env
done
umask 022

bash setup.sh < /dev/null
rc=$?
echo "=== setup.sh exit code: $rc ==="
echo "$rc" > /workspace/SETUP_DONE
