#!/usr/bin/env python3
"""Run a shell command on the pod through Jupyter's terminal API (HTTPS only, no SSH needed).

    python3 setup/podsh.py 'tail -5 /workspace/setup.log' [TIMEOUT_SECONDS]

Reads the pod id and Jupyter token from ~/.runpod_pod.json (written by setup/runpod_launch.py).
Needs websocket-client (pip install websocket-client). Uses HTTPS_PROXY when it is set.
"""
import json, os, re, sys, time, urllib.parse, urllib.request

try:
    import websocket
except ImportError:
    sys.exit("pip install websocket-client")

STATE = json.load(open(os.path.expanduser("~/.runpod_pod.json")))
HOST = f"{STATE['pod_id']}-8888.proxy.runpod.net"
# RunPod's Cloudflare front rejects urllib's default User-Agent.
HDR = {"Authorization": "token " + STATE["jupyter_token"], "User-Agent": "curl/8.5.0"}
ANSI = re.compile(r"\x1b\[[0-9;?]*[a-zA-Z]|\x1b\][^\x07]*\x07")


def api(method, path):
    req = urllib.request.Request(f"https://{HOST}{path}", method=method, headers=HDR,
                                 data=b"" if method == "POST" else None)
    return json.load(urllib.request.urlopen(req, timeout=30))


def connect(timeout):
    terms = api("GET", "/api/terminals")
    name = terms[0]["name"] if terms else api("POST", "/api/terminals")["name"]
    kw = {}
    proxy = os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy")
    if proxy:
        p = urllib.parse.urlparse(proxy)
        kw.update(http_proxy_host=p.hostname, http_proxy_port=p.port, proxy_type="http")
    ca = os.environ.get("SSL_CERT_FILE") or os.environ.get("REQUESTS_CA_BUNDLE")
    if ca:
        kw["sslopt"] = {"ca_certs": ca}
    return websocket.create_connection(f"wss://{HOST}/terminals/websocket/{name}",
                                       header=[f"{k}: {v}" for k, v in HDR.items()], timeout=timeout, **kw)


def run(cmd, timeout=300):
    ws = connect(timeout)
    tag = str(time.time_ns())
    # The quotes keep the echoed command line from matching the markers.
    ws.send(json.dumps(["stdin", f"printf '%s\\n' S{tag}\"\"S; {cmd}; printf '%s\\n' E{tag}\"\"E$?\r"]))
    buf, end = "", time.time() + timeout
    try:
        while time.time() < end:
            msg = json.loads(ws.recv())
            if msg[0] != "stdout":
                continue
            buf += msg[1]
            clean = ANSI.sub("", buf).replace("\r", "")
            m = re.search(rf"(?:^|\n)S{tag}S\n(.*?)\n?E{tag}E(\d+)", clean, re.S)
            if m:
                return m.group(1), int(m.group(2))
    finally:
        ws.close()
    return ANSI.sub("", buf)[-3000:] + "\n[TIMEOUT]", 124


if __name__ == "__main__":
    out, rc = run(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 300)
    print(out)
    sys.exit(rc)
