# setup/ — the workflow, reusable in any repo

Everything here is independent of this project, so a new repo can inherit the same pod workflow by copying this
folder. The project's own `setup.sh` (Python environment, ML stack, data) calls `setup/workflow.sh` at the end.

| file | what it does |
|---|---|
| `workflow.sh` | the entry point: Node + Codex CLI, tmux, GitHub CLI, bubblewrap, Hugging Face CLI, Claude Code CLI, then `pushover.sh`, the Gemini reviewer (`neon.sh` + a sign-in attempt), and logins for gh / hf / wandb from `<repo>/.env` |
| `lib.sh` | helpers sourced by the scripts: `have_cmd`, `apt_install` (sudo when not root), `load_env <repo>` |
| `pushover.sh` | Claude Code → Pushover notifications on your phone when Claude finishes or needs input (`PUSHOVER_APPLICATION_KEY` / `PUSHOVER_KEY` in `.env`; off without them) |
| `neon.sh` | Gemini 4 Neon (Antigravity CLI, `agy`) as an automatic reviewer: when Claude stops with uncommitted changes, Gemini reviews them and can send Claude back once to fix real issues; also a `/neon` skill for manual reviews. Off: `touch ~/.claude/neon/off` |
| `neon_login.sh` | the reviewer's Google sign-in on a headless pod: runs `agy` in tmux, sends the sign-in link to your phone (Pushover) and prints it, then types in the code you send back |
| `runpod_launch.py` | creates a RunPod pod (default A100 80GB) over the HTTPS API only, so it works from a Claude Code cloud session with no SSH: the pod clones the repo, writes `.env` from the launcher's environment and runs `setup.sh` on boot (`runpod_boot.sh`), with Jupyter on so `podsh.py` can reach it |
| `runpod_boot.sh` | what the pod runs at boot; log in `/workspace/setup.log`, `/workspace/SETUP_DONE` holds setup's exit code |
| `podsh.py` | runs a shell command on that pod through Jupyter's terminal (HTTPS), e.g. `python3 setup/podsh.py 'tail /workspace/setup.log'` |
| `claude_login.sh` | on the pod: signs Claude Code in (prints the link, types in the code you send back) and starts `claude --remote-control` in the tmux session `session` |
| `CLAUDE.workflow.md` | the general working rules for Claude (figures, diagrams, plain English, fast iteration, pod etiquette, reviewer sign-in); paste into a new repo's `CLAUDE.md` |

## Use it in a new repo
1. Copy this folder into the repo as `setup/`.
2. Put the credentials in `<repo>/.env` (git-ignored): `GH_TOKEN`, `HF_TOKEN`, `WANDB_API_KEY`,
   `PUSHOVER_APPLICATION_KEY`, `PUSHOVER_KEY` (any can be missing; that piece is then skipped or stays off).
3. On the pod: `bash setup/workflow.sh` (or call it at the end of the repo's own setup script).
   Skip the reviewer with `SKIP_NEON=1`.
4. Copy `CLAUDE.workflow.md` into the repo's `CLAUDE.md` and add the project-specific notes below it.

## Order matters
`pushover.sh` replaces Claude Code's whole list of Stop hooks, so it runs before `neon.sh`, which adds its own Stop
hook back; `workflow.sh` keeps that order, and re-running it leaves both hooks installed.

## Reviewer sign-in (once per pod)
No API key: the reviewer signs in with your Google account, and the sign-in lives in `~/.gemini` on the container
disk, so it is gone after a pod stop. `workflow.sh` tries to send the sign-in link to your phone; if `agy` first
shows a menu, Claude on the pod finishes it at the start of its next session (rule in `CLAUDE.workflow.md`): it
pushes the link to your phone, you approve in the browser and paste the code into the chat (Remote Control works).

## New pod from a Claude Code cloud session
The cloud session cannot SSH out, so everything goes over HTTPS:
1. `python3 setup/runpod_launch.py` (keys from the environment: `runpod_key`, `WANDB_API_KEY`, `HF_TOKEN`,
   `GITHUB_API_KEY`, optional `AWS_*`, `lambda_key`, `PUSHOVER_*`; pod id and Jupyter token go to `~/.runpod_pod.json`).
2. `python3 setup/podsh.py '/workspace/latents/setup/claude_login.sh start'` prints a sign-in link; you open it and
   send back the code; then `.../claude_login.sh code <code>`. A `claude setup-token` token cannot do Remote Control,
   so each new pod needs this one real login (it lasts about a month).
3. `python3 setup/podsh.py '/workspace/latents/setup/claude_login.sh session latents-a100'` starts Claude in tmux with
   Remote Control on; the session shows up in the Code tab of the Claude app. Setup keeps running in the background.
