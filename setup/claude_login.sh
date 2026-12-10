#!/usr/bin/env bash
# Signs Claude Code in on a headless pod and starts it with Remote Control in the tmux session "session".
# A token from `claude setup-token` cannot do Remote Control, so each new pod needs one real login: the user opens
# the link and sends back the code. Same pattern as setup/neon_login.sh.
#
#   setup/claude_login.sh status          signed in | not signed in   (exit 0 only when signed in)
#   setup/claude_login.sh start           run `claude auth login` in tmux "claude-login" and print the sign-in link
#   setup/claude_login.sh code CODE       type the user's code in, then check the sign-in (never echo the code)
#   setup/claude_login.sh session [NAME]  start claude --remote-control NAME in tmux "session" (repo dir, venv on)
#   setup/claude_login.sh screen          print the screen of tmux "session"
#   setup/claude_login.sh keys KEY...     send keys to tmux "session" (Enter, Down, or text) and print the screen
set -uo pipefail

REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
export PATH="$HOME/.local/bin:$PATH"
LOGIN="claude-login"
SESSION="session"

screen() { tmux capture-pane -p -J -t "$1" 2>/dev/null | grep -v '^[[:space:]]*$' | tail -n 30; }

status() {
    if claude auth status 2>/dev/null | grep -q '"loggedIn": true'; then echo "signed in"; return 0; fi
    echo "not signed in"
    return 1
}

case "${1:-}" in
    status) status ;;
    start)
        command -v claude >/dev/null || curl -fsSL https://claude.ai/install.sh | bash
        tmux kill-session -t "$LOGIN" 2>/dev/null
        tmux new-session -d -s "$LOGIN" -x 250 -y 50 \
            "CLAUDE_CODE_FULL_SIGN_IN_LINK=1 claude auth login; echo LOGIN-EXITED; sleep 600"
        for _ in $(seq 30); do
            url="$(tmux capture-pane -p -J -t "$LOGIN" | grep -o 'https://[^ ]*oauth/authorize[^ ]*' | head -1)"
            [[ -n "$url" ]] && { echo "$url"; exit 0; }
            sleep 1
        done
        screen "$LOGIN"; exit 1 ;;
    code)
        [[ -n "${2:-}" ]] || { echo "usage: $0 code CODE"; exit 2; }
        tmux send-keys -t "$LOGIN" -l "$2"
        tmux send-keys -t "$LOGIN" Enter
        sleep 8
        tmux capture-pane -p -J -t "$LOGIN" | grep -i -E 'success|error|fail|invalid' | tail -3
        status ;;
    session)
        name="${2:-$(basename "$REPO_DIR")}"
        # Mark first-run onboarding done and trust the repo folder, so claude opens straight to the prompt.
        python3 - "$REPO_DIR" <<'PY'
import json, os, sys
p = os.path.expanduser("~/.claude.json")
d = json.load(open(p)) if os.path.exists(p) else {}
d["hasCompletedOnboarding"] = True
d.setdefault("projects", {}).setdefault(sys.argv[1], {})["hasTrustDialogAccepted"] = True
json.dump(d, open(p, "w"), indent=2)
PY
        tmux has-session -t "$SESSION" 2>/dev/null || tmux new-session -d -s "$SESSION" -x 200 -y 50 -c "$REPO_DIR"
        venv=""
        [[ -f "$REPO_DIR/.venv/bin/activate" ]] && venv="source .venv/bin/activate && "
        tmux send-keys -t "$SESSION" "cd $REPO_DIR && ${venv}claude --remote-control $name" Enter
        sleep 8
        screen "$SESSION"
        echo "(if an 'Enable Remote Control' menu shows: $0 keys Enter)" ;;
    screen) screen "$SESSION" ;;
    keys)
        shift
        for k in "$@"; do
            case "$k" in Enter|Down|Up|Tab|Escape|Space|BSpace) tmux send-keys -t "$SESSION" "$k" ;;
                         *) tmux send-keys -t "$SESSION" -l "$k" ;; esac
            sleep 0.5
        done
        sleep 3
        screen "$SESSION" ;;
    *) sed -n '2,13p' "$0"; exit 2 ;;
esac
