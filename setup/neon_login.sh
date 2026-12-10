#!/usr/bin/env bash
# Signs the Gemini 4 Neon reviewer (Antigravity CLI, `agy`; installed by setup/neon.sh) in to Google on a
# headless pod. Only the approval in the browser needs the user: this script runs agy in a tmux session, sends the
# sign-in link to the user's phone (Pushover, if ~/.claude/pushover.env exists) and prints it, and types in the code
# the user sends back. Claude drives it (CLAUDE.md, "Gemini reviewer sign-in"); setup/workflow.sh tries `start` + `link` once.
#
#   setup/neon_login.sh status          signed in | not signed in | not installed   (exit 0 only when signed in)
#   setup/neon_login.sh start           start agy in the tmux session "neon-login" and print its screen
#   setup/neon_login.sh screen          print the current screen
#   setup/neon_login.sh keys KEY...     send keys (tmux names: Enter, Down, Up, Tab, or text) and print the screen
#   setup/neon_login.sh link [SECONDS]  wait (default 120 s) for a sign-in link on screen, push it to the phone, print it
#   setup/neon_login.sh code CODE       type the user's code into agy, then check the sign-in (never echo the code)
set -uo pipefail

SESSION="neon-login"
AGY="${NEON_AGY:-$(command -v agy 2>/dev/null || echo "$HOME/.local/bin/agy")}"

screen() {
    tmux capture-pane -p -J -t "$SESSION" 2>/dev/null | grep -v '^[[:space:]]*$' | tail -n 40
}

status() {
    if [[ ! -x "$AGY" ]]; then echo "not installed"; return 2; fi
    local out
    out="$(timeout 60 "$AGY" models </dev/null 2>&1)"
    if grep -Eq 'gemini-[0-9]' <<<"$out"; then echo "signed in"; return 0; fi
    echo "not signed in"
    return 1
}

push_link() {
    local url="$1" title="Sign in the Gemini reviewer"
    local msg="Open the link, approve with your Google account, then paste the code into the Claude chat."
    [[ -f "$HOME/.claude/pushover.env" ]] && . "$HOME/.claude/pushover.env"
    if [[ -z "${PUSHOVER_TOKEN:-}" || -z "${PUSHOVER_USER:-}" ]]; then
        echo "(Pushover not configured: link printed only)"
        return 0
    fi
    local args=(--form-string "token=${PUSHOVER_TOKEN}" --form-string "user=${PUSHOVER_USER}"
                --form-string "title=${title}")
    if (( ${#url} <= 512 )); then  # Pushover's limit for a separate link
        args+=(--form-string "message=${msg}" --form-string "url=${url}" --form-string "url_title=Google sign-in")
    else
        args+=(--form-string "message=${msg} ${url}")
    fi
    if curl -sf --max-time 10 "${args[@]}" https://api.pushover.net/1/messages.json >/dev/null; then
        echo "(sent to your phone via Pushover)"
    else
        echo "(Pushover send failed: link printed only)"
    fi
}

case "${1:-}" in
    status)
        status
        ;;
    start)
        command -v tmux >/dev/null || { echo "tmux is missing (setup.sh installs it)"; exit 1; }
        [[ -x "$AGY" ]] || { echo "agy is not installed (run setup/neon.sh)"; exit 1; }
        tmux kill-session -t "$SESSION" 2>/dev/null || true
        tmux new-session -d -s "$SESSION" -x 250 -y 50 "NO_BROWSER=true '$AGY'"
        sleep 5
        screen
        ;;
    screen)
        screen
        ;;
    keys)
        shift
        tmux send-keys -t "$SESSION" "$@"
        sleep 2
        screen
        ;;
    link)
        wait_s="${2:-120}"
        for _ in $(seq 1 $(( (wait_s + 1) / 2 ))); do
            urls="$(screen | grep -Eo 'https://[^[:space:]"<>]+' || true)"
            url="$(grep -m1 -E 'accounts\.google\.com' <<<"$urls" || true)"
            [[ -z "$url" ]] && url="$(head -n 1 <<<"$urls")"
            if [[ -n "$url" ]]; then
                echo "SIGN-IN LINK: $url"
                push_link "$url"
                exit 0
            fi
            sleep 2
        done
        echo "No sign-in link on screen yet. Current screen:"
        screen
        exit 1
        ;;
    code)
        [[ -n "${2:-}" ]] || { echo "usage: setup/neon_login.sh code CODE"; exit 1; }
        tmux send-keys -t "$SESSION" -l "$2"
        tmux send-keys -t "$SESSION" Enter
        sleep 8
        if status; then
            tmux kill-session -t "$SESSION" 2>/dev/null || true
        else
            echo "Screen after the code:"
            screen | tail -n 15
            exit 1
        fi
        ;;
    *)
        sed -n '2,14p' "$0"
        exit 1
        ;;
esac
