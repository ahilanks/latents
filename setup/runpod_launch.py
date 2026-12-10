#!/usr/bin/env python3
"""Create a RunPod GPU pod that clones the repo, writes .env and runs setup.sh on boot.

Works from a machine with no outbound SSH (e.g. a Claude Code cloud session): it uses only the RunPod GraphQL API
over HTTPS and turns on Jupyter, so setup/podsh.py can run commands on the pod through the RunPod HTTPS proxy.

    python3 setup/runpod_launch.py [--gpu "NVIDIA A100 80GB PCIe"] [--name latents-a100] [--cloud ALL]

Reads credentials from the environment (runpod_key or RUNPOD_API_KEY, WANDB_API_KEY, HF_TOKEN, GITHUB_API_KEY or
GH_TOKEN, optional AWS_*, lambda_key, PUSHOVER_*), and saves the pod id and Jupyter token to ~/.runpod_pod.json.
"""
import argparse, base64, json, os, secrets, sys, time, urllib.error, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
STATE = os.path.expanduser("~/.runpod_pod.json")
GRAPHQL = "https://api.runpod.io/graphql"
IMAGE = "runpod/pytorch:2.2.0-cu1281-torch280-ubuntu2404"
PASS_THROUGH = ["WANDB_API_KEY", "HF_TOKEN", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "lambda_key",
                "PUSHOVER_APPLICATION_KEY", "PUSHOVER_KEY"]


def runpod_key():
    key = os.environ.get("runpod_key") or os.environ.get("RUNPOD_API_KEY")
    if not key:
        sys.exit("set runpod_key or RUNPOD_API_KEY")
    return key


def gql(query, variables=None):
    req = urllib.request.Request(GRAPHQL, data=json.dumps({"query": query, "variables": variables or {}}).encode(),
                                 headers={"Content-Type": "application/json", "User-Agent": "curl/8.5.0",
                                          "Authorization": "Bearer " + runpod_key()})
    out = json.load(urllib.request.urlopen(req, timeout=60))
    if out.get("errors"):
        raise RuntimeError(out["errors"])
    return out["data"]


def pod_env(repo_url):
    env = {k: os.environ[k] for k in PASS_THROUGH if os.environ.get(k)}
    # In a Claude Code cloud session GH_TOKEN is the session's own token; the user's is GITHUB_API_KEY.
    gh = os.environ.get("GITHUB_API_KEY") or os.environ.get("GH_TOKEN")
    if gh:
        env["GH_TOKEN"] = gh
    env["runpod_key"] = runpod_key()
    env["REPO_URL"] = repo_url
    env["JUPYTER_PASSWORD"] = secrets.token_urlsafe(24)
    with open(os.path.join(HERE, "runpod_boot.sh"), "rb") as f:
        env["BOOT_B64"] = base64.b64encode(f.read()).decode()
    return env


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", action="append", help="RunPod gpuTypeId; repeat for fallbacks")
    ap.add_argument("--name", default="latents-a100")
    ap.add_argument("--image", default=IMAGE)
    ap.add_argument("--cloud", default="ALL", choices=["ALL", "SECURE", "COMMUNITY"])
    ap.add_argument("--disk", type=int, default=60, help="container disk GB")
    ap.add_argument("--volume", type=int, default=150, help="/workspace volume GB")
    ap.add_argument("--repo", default="https://github.com/ahilanks/latents")
    a = ap.parse_args()
    gpus = a.gpu or ["NVIDIA A100 80GB PCIe", "NVIDIA A100-SXM4-80GB"]

    env = pod_env(a.repo)
    docker_args = ("bash -c 'echo $BOOT_B64 | base64 -d > /boot.sh; "
                   "nohup bash /boot.sh > /workspace/setup.log 2>&1 & "
                   "if [ -x /start.sh ]; then exec /start.sh; else sleep infinity; fi'")
    q = ("mutation($input: PodFindAndDeployOnDemandInput) { podFindAndDeployOnDemand(input: $input) "
         "{ id name costPerHr machine { gpuDisplayName } } }")
    pod = None
    for gpu in gpus:
        inp = {"cloudType": a.cloud, "gpuCount": 1, "gpuTypeId": gpu, "name": a.name, "imageName": a.image,
               "containerDiskInGb": a.disk, "volumeInGb": a.volume, "volumeMountPath": "/workspace",
               "minVcpuCount": 8, "minMemoryInGb": 60, "ports": "22/tcp,8888/http", "supportPublicIp": True,
               "startSsh": True, "dockerArgs": docker_args,
               "env": [{"key": k, "value": v} for k, v in env.items()]}
        try:
            pod = gql(q, {"input": inp})["podFindAndDeployOnDemand"]
        except RuntimeError as e:
            print(f"{gpu}: {e}")
        if pod:
            break
    if not pod:
        sys.exit("no pod created")

    with open(os.open(STATE, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as f:
        json.dump({"pod_id": pod["id"], "jupyter_token": env["JUPYTER_PASSWORD"]}, f)
    print(f"pod {pod['id']} ({pod['name']}, ${pod['costPerHr']}/hr); state in {STATE}")

    url = f"https://{pod['id']}-8888.proxy.runpod.net/api/status"
    hdr = {"Authorization": "token " + env["JUPYTER_PASSWORD"], "User-Agent": "curl/8.5.0"}
    for _ in range(60):
        try:
            urllib.request.urlopen(urllib.request.Request(url, headers=hdr), timeout=10)
            print("Jupyter is up: python3 setup/podsh.py 'tail /workspace/setup.log'")
            return
        except (urllib.error.URLError, TimeoutError):
            time.sleep(10)
    print("Jupyter not up after 10 min; check the pod in the RunPod console")


if __name__ == "__main__":
    main()
