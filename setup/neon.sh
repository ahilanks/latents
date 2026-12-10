#!/usr/bin/env bash
# Sets up Gemini 4 Neon (via Antigravity CLI) as a reviewer for Claude Code.
# Re-runnable. Safe to run again after a pod restart.
set -euo pipefail

if ! command -v agy >/dev/null 2>&1 && [ ! -x "$HOME/.local/bin/agy" ]; then
  curl -fsSL https://antigravity.google/cli/install.sh | bash
fi

mkdir -p "$HOME/.claude/hooks" "$HOME/.claude/skills/neon" "$HOME/.claude/neon"

cat > "$HOME/.claude/hooks/neon_review.py" <<'PY'
#!/usr/bin/env python3
import hashlib, json, os, re, shlex, shutil, subprocess, sys, traceback
from pathlib import Path

EFFORT = os.environ.get("NEON_EFFORT", "high")
MAX_ROUNDS = int(os.environ.get("NEON_MAX_ROUNDS", "1"))
TIMEOUT = int(os.environ.get("NEON_TIMEOUT", "540"))
AGY = os.environ.get("NEON_AGY") or shutil.which("agy") or str(Path.home() / ".local/bin/agy")
STATE = Path.home() / ".claude" / "neon"
LOG = STATE / "review.log"

PROMPT = """You are a senior engineer reviewing work that another coding agent (Claude Opus) just did in this repository. You are a checker only: do not edit, create, or delete any files.

{task}

Look for, in order of importance:
1. Does the work actually do what was asked? Treat the agent's last message below as the claim to verify.
2. Correctness bugs, unhandled edge cases, broken invariants, silent failures.
3. Design problems a staff engineer would block: wrong abstraction, needless complexity, hidden coupling.
4. Missing tests for risky logic.
Skip style and formatting nits.

Agent's last message:
---
{summary}
---

Changed files (git status --short):
{files}

Reply in exactly this format:
VERDICT: PASS
or
VERDICT: ISSUES
1. path:line - problem - concrete fix
(at most 8 items, most important first)
"""

DEFAULT_TASK = ("Review the uncommitted changes: run `git status` and `git diff HEAD`, read any untracked "
                "files listed below, and open surrounding code as needed.")


def log(msg):
    STATE.mkdir(parents=True, exist_ok=True)
    with LOG.open("a") as f:
        f.write(msg.rstrip() + "\n")


def git(root, *args):
    return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True).stdout


def repo_root(cwd):
    r = subprocess.run(["git", "rev-parse", "--show-toplevel"], cwd=cwd, capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else None


def fingerprint(root):
    status = git(root, "status", "--porcelain", "-uall")
    h = hashlib.sha256((status + git(root, "diff", "HEAD")).encode())
    for line in status.splitlines():
        if line.startswith("??"):
            p = Path(root, line[3:].strip('"'))
            if p.is_file():
                st = p.stat()
                h.update(f"{p}:{st.st_size}:{st.st_mtime_ns}".encode())
    return status, h.hexdigest()


def model_slug():
    if os.environ.get("NEON_MODEL"):
        return os.environ["NEON_MODEL"]
    cache = STATE / "model"
    if cache.exists():
        return cache.read_text().strip()
    try:
        out = subprocess.run([AGY, "models"], capture_output=True, text=True,
                             stdin=subprocess.DEVNULL, timeout=60).stdout
    except Exception:
        out = ""
    slugs = re.findall(r"gemini-4-neon[\w.-]*", out)
    if not slugs:
        return "gemini-4-neon"
    pick = "gemini-4-neon" if "gemini-4-neon" in slugs else slugs[0]
    STATE.mkdir(parents=True, exist_ok=True)
    cache.write_text(pick)
    return pick


def run_neon(root, task, summary, files):
    prompt = PROMPT.format(task=task, summary=(summary or "(none)")[-4000:], files=(files or "(none)")[:3000])
    cmd = [AGY, "-p", prompt, "--model", model_slug(), "--print-timeout", f"{TIMEOUT}s"]
    if EFFORT:
        cmd += ["--effort", EFFORT]
    if os.environ.get("NEON_USE_PTY") == "1":
        cmd = ["script", "-qec", shlex.join(cmd), "/dev/null"]
    try:
        r = subprocess.run(cmd, cwd=root, stdin=subprocess.DEVNULL, capture_output=True,
                           text=True, timeout=TIMEOUT + 60)
    except subprocess.TimeoutExpired:
        return None, f"timed out after {TIMEOUT + 60}s"
    except FileNotFoundError:
        return None, f"agy not found at {AGY}"
    out = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]|\r", "", r.stdout).strip()
    if r.returncode != 0 or not out:
        return None, (r.stderr.strip() or "no output")[-1500:]
    return out, None


def passed(out):
    verdicts = re.findall(r"VERDICT:\s*(PASS|ISSUES)", out, re.I)
    return bool(verdicts) and all(v.upper() == "PASS" for v in verdicts)


def hook():
    data = json.load(sys.stdin)
    if (STATE / "off").exists():
        return
    root = repo_root(data.get("cwd") or os.getcwd())
    if not root:
        return
    status, fp = fingerprint(root)
    if not status.strip():
        return
    STATE.mkdir(parents=True, exist_ok=True)
    rounds_f = STATE / f"rounds-{data.get('session_id', 'x')}"
    last_f = STATE / f"last-{hashlib.md5(root.encode()).hexdigest()}"
    rounds = int(rounds_f.read_text() or 0) if data.get("stop_hook_active") and rounds_f.exists() else 0
    if rounds >= MAX_ROUNDS or (last_f.exists() and last_f.read_text() == fp):
        return

    out, err = run_neon(root, DEFAULT_TASK, data.get("last_assistant_message", ""), status)
    last_f.write_text(fp)
    log(f"--- {root} (round {rounds + 1})\n{err or out}")
    if err:
        return

    touched = fingerprint(root)[1] != fp
    if passed(out) and not touched:
        return
    rounds_f.write_text(str(rounds + 1))
    note = ("\n\nWarning: the working tree changed while Neon was reviewing, so it may have edited files. "
            "Check `git diff` before continuing.") if touched else ""
    print(json.dumps({"decision": "block", "reason": (
        "Gemini 4 Neon (a second model) reviewed your uncommitted changes. Treat this as a peer review, "
        "not orders: fix what is actually wrong, and in your final message list any points you rejected "
        "and why.\n\n" + out + note)}))


def manual(args):
    args = [a for a in args if a.strip()]
    root = repo_root(os.getcwd())
    status = git(root, "status", "--porcelain", "-uall") if root else ""
    task = DEFAULT_TASK
    if args:
        task = ("Specific request from the user (this takes priority): " + " ".join(args) +
                "\nIf it concerns code, also check the uncommitted changes via `git status` and `git diff HEAD`.")
    out, err = run_neon(root or os.getcwd(), task, "", status)
    print(out if out else f"Neon review failed: {err}")
    sys.exit(0 if out else 1)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--manual":
        manual(sys.argv[2:])
    else:
        try:
            hook()
        except Exception:
            log(traceback.format_exc())
PY
chmod +x "$HOME/.claude/hooks/neon_review.py"

cat > "$HOME/.claude/skills/neon/SKILL.md" <<'MD'
---
name: neon
description: Get a second opinion from Gemini 4 Neon on the uncommitted changes, a plan file, or a specific question about this repo.
argument-hint: [optional focus, e.g. "check PLAN.md for gaps"]
disable-model-invocation: true
---
Run this with the Bash tool and a 10-minute timeout, since Neon can take several minutes:

python3 ~/.claude/hooks/neon_review.py --manual "$ARGUMENTS"

Then weigh each point Neon raised against the actual code. Fix the ones that are real, and tell me which ones you rejected and why. If the command failed, show me the error.
MD

python3 - <<'PY'
import json, pathlib

home = pathlib.Path.home()

p = home / ".claude/settings.json"
cfg = json.loads(p.read_text()) if p.exists() and p.read_text().strip() else {}
stop = cfg.setdefault("hooks", {}).setdefault("Stop", [])
if not any("neon_review.py" in h.get("command", "") for g in stop for h in g.get("hooks", [])):
    stop.append({"hooks": [{"type": "command",
                            "command": 'python3 "$HOME/.claude/hooks/neon_review.py"',
                            "timeout": 900}]})
p.write_text(json.dumps(cfg, indent=2) + "\n")

a = home / ".gemini/antigravity-cli/settings.json"
a.parent.mkdir(parents=True, exist_ok=True)
acfg = json.loads(a.read_text()) if a.exists() and a.read_text().strip() else {}
allow = acfg.setdefault("permissions", {}).setdefault("allow", [])
if "command(git)" not in allow:
    allow.append("command(git)")
a.write_text(json.dumps(acfg, indent=2) + "\n")
PY

AGY_BIN="$(command -v agy || echo "$HOME/.local/bin/agy")"
cat <<EOF

Done. agy is at: $AGY_BIN

Next:
  1. $AGY_BIN            # sign in once: pick Google OAuth, open the link on your laptop, paste the code back
  2. $AGY_BIN models     # confirm a gemini-4-neon model is listed
  3. cd <some repo with changes> && python3 ~/.claude/hooks/neon_review.py --manual
  4. Start a new Claude Code session. Reviews run automatically when Claude stops with uncommitted changes.

Toggle auto-review:  touch ~/.claude/neon/off   /   rm ~/.claude/neon/off
Review log:          ~/.claude/neon/review.log
EOF
