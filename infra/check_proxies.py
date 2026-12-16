import argparse
import json
import os
import time
from datetime import datetime, timezone

import requests

IP_ENDPOINT = "https://api.ipify.org"
YT_ENDPOINT = "https://www.youtube.com/generate_204"
TIMEOUT = 12
AQUI = os.path.dirname(os.path.abspath(__file__))


def test_proxy(name, url):
    proxies = {"http": url, "https": url}
    result = {
        "name": name,
        "url": url,
        "ok": False,
        "exit_ip": None,
        "latency_ms": None,
        "error": None,
    }
    try:
        t0 = time.monotonic()
        r = requests.get(IP_ENDPOINT, proxies=proxies, timeout=TIMEOUT)
        r.raise_for_status()
        result["exit_ip"] = r.text.strip()
        r2 = requests.get(YT_ENDPOINT, proxies=proxies, timeout=TIMEOUT)
        if r2.status_code not in (204, 200):
            raise RuntimeError(f"youtube status {r2.status_code}")
        result["latency_ms"] = round((time.monotonic() - t0) * 1000)
        result["ok"] = True
    except Exception as e:
        result["error"] = str(e)[:200]
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start-port", type=int, default=8001)
    parser.add_argument("--end-port", type=int, default=8020)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--output", default=os.path.join(AQUI, "proxies.conf"))
    parser.add_argument("--log", default=os.path.join(AQUI, "proxies_health.log"))
    args = parser.parse_args()

    candidates = []
    for i, port in enumerate(range(args.start_port, args.end_port + 1), start=1):
        candidates.append((f"vpn-{i}", f"http://{args.host}:{port}"))

    results = [test_proxy(name, url) for name, url in candidates]

    seen_ips = {}
    for r in results:
        if r["ok"]:
            if r["exit_ip"] in seen_ips:
                r["ok"] = False
                r["error"] = f"IP duplicado com {seen_ips[r['exit_ip']]}"
            else:
                seen_ips[r["exit_ip"]] = r["name"]

    healthy = [r for r in results if r["ok"]]

    with open(args.output, "w") as f:
        for r in healthy:
            f.write(f"{r['name']}|{r['url']}\n")

    pc_dir = os.path.join(os.path.dirname(os.path.abspath(args.output)),
                          "proxychains")
    os.makedirs(pc_dir, exist_ok=True)
    for r in healthy:
        port = r["url"].rsplit(":", 1)[1]
        with open(os.path.join(pc_dir, f"{r['name']}.conf"), "w") as f:
            f.write("strict_chain\nquiet_mode\nproxy_dns\n"
                    "localnet 127.0.0.0/255.0.0.0\n"
                    "[ProxyList]\n"
                    f"http 127.0.0.1 {port}\n")

    timestamp = datetime.now(timezone.utc).isoformat()
    with open(args.log, "a") as f:
        for r in results:
            f.write(json.dumps({"ts": timestamp, **r}) + "\n")

    for r in results:
        status = "OK " if r["ok"] else "DEAD"
        detail = f"{r['exit_ip']} {r['latency_ms']}ms" if r["ok"] else r["error"]
        print(f"[{status}] {r['name']:8s} {detail}")

    print(f"\n{len(healthy)}/{len(results)} proxies saudáveis -> {args.output}")
    if not healthy:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
