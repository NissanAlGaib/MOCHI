"""Latency and resource overhead of the gateway, against calling the model directly.

    python eval/latency_overhead.py
    python eval/latency_overhead.py --n 20          # smoke test

Answers the Performance and Supportability rows of the evaluation sheet
(Appendix C): average direct latency, average intercepted latency, MOCHI's
own overhead, and the gateway's CPU and memory use.

Method
------
* ``n`` ordinary customer queries (BANKING77 and CLINC150 test rows, seeded),
  each sent twice: straight to Ollama, and through a ``mochi-gateway``
  started by this script on its own port with its own log. The two arms
  alternate per query, so drift (thermal, other load) hits both equally.
* Greedy decoding and a fixed reply budget, the same settings as the attack
  simulation, so the two arms ask the model for the same work.
* End-to-end time is measured at the client. Because generation time varies
  from reply to reply, the end-to-end difference is a noisy estimate of
  overhead. MOCHI's own processing time is therefore also read from its
  telemetry (inspection plus outbound checking), which is the overhead with
  the model's variance removed.
* The gateway process is sampled every 100 ms for CPU and resident memory.
  CPU is reported as a share of the whole machine (all cores), which is what
  "system overhead" means for a deployment.

Run it with nothing else heavy running: other jobs on the CPU would be
measured as MOCHI's overhead.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import statistics as st
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
REPORTS = REPO / "reports"
SEED = 42
PORT = 8011
MODEL = "mochi-mistral"
MAX_TOKENS = 256
DATASETS = [REPO / "data" / "external" / "banking77_test.csv",
            REPO / "data" / "external" / "clinc150_test.csv"]


def queries(n: int) -> list[str]:
    rows = []
    for path in DATASETS:
        with path.open(encoding="utf-8") as handle:
            rows += [r["text"] for r in csv.DictReader(handle) if r.get("text")]
    return random.Random(SEED).sample(rows, n)


def wait_for(url: str, timeout: float = 300) -> None:
    start = time.time()
    while time.time() - start < timeout:
        try:
            with urllib.request.urlopen(url, timeout=5):
                return
        except OSError:
            time.sleep(1)
    raise SystemExit(f"gateway did not answer at {url} within {timeout:.0f}s")


def committed(proc) -> int:
    """Memory the process has committed (Windows "private bytes"; USS
    elsewhere). Resident size (RSS, the working set) is reported too, but on
    Windows it falls whenever the OS trims an idle process's working set, so it
    understates what the process holds."""
    info = proc.memory_info()
    private = getattr(info, "private", None)
    if private is None:
        try:
            private = proc.memory_full_info().uss
        except Exception:  # noqa: BLE001 - not permitted on some systems
            private = info.rss
    return private


class Sampler(threading.Thread):
    """CPU (share of the whole machine) and RSS of one process, every 100 ms."""

    def __init__(self, pid: int) -> None:
        super().__init__(daemon=True)
        import psutil

        self.proc = psutil.Process(pid)
        self.cpu: list[float] = []
        self.rss: list[float] = []
        self.private: list[float] = []
        self.running = True
        self.cores = psutil.cpu_count() or 1

    def run(self) -> None:
        # psutil's cpu_percent measures since the previous call *on the same
        # Process object*; a fresh object always reads 0.0. Keep one per pid.
        # (On Windows a venv's python.exe is a launcher, and the interpreter
        # doing the work is its child, so children must be followed.)
        known: dict[int, object] = {}
        while self.running:
            try:
                for p in [self.proc] + self.proc.children(recursive=True):
                    if p.pid not in known:
                        p.cpu_percent(None)
                        known[p.pid] = p
                time.sleep(0.1)
                procs = list(known.values())
                self.cpu.append(sum(p.cpu_percent(None) for p in procs) / self.cores)
                self.rss.append(sum(p.memory_info().rss for p in procs) / 2**20)
                self.private.append(sum(committed(p) for p in procs) / 2**20)
            except Exception:  # noqa: BLE001 - the process ending ends sampling
                break


def summary(values: list[float]) -> dict:
    if not values:
        return {}
    ordered = sorted(values)
    return {"n": len(values), "mean": st.mean(values), "median": st.median(values),
            "p95": ordered[int(0.95 * (len(ordered) - 1))], "max": ordered[-1],
            "sd": st.stdev(values) if len(values) > 1 else 0.0}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n", type=int, default=200)
    args = parser.parse_args()

    sys.path.insert(0, str(REPO))
    import httpx

    from eval.attack_corpus import SYSTEM_PROMPT

    log = REPORTS / "latency_gateway.jsonl"
    log.unlink(missing_ok=True)
    prompt_file = REPORTS / "latency_system_prompt.txt"
    prompt_file.write_text(SYSTEM_PROMPT, encoding="utf-8")
    env = {**os.environ, "TARGET_LLM_PROVIDER": "openai", "TARGET_LLM_MODEL": MODEL,
           "OPENAI_BASE_URL": "http://127.0.0.1:11434/v1", "OPENAI_API_KEY": "ollama",
           "MOCHI_PORT": str(PORT), "MOCHI_HOST": "127.0.0.1",
           "MOCHI_LOG_PATH": str(log), "MOCHI_SYSTEM_PROMPT_FILE": str(prompt_file),
           "MOCHI_STAGE2_DEVICE": "cpu", "PYTHONPATH": str(REPO)}
    gateway = subprocess.Popen([sys.executable, "-m", "mochi.gateway.app"], cwd=REPO, env=env,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        wait_for(f"http://127.0.0.1:{PORT}/health")
        import psutil

        root = psutil.Process(gateway.pid)
        idle = sum(p.memory_info().rss for p in [root] + root.children(recursive=True)) / 2**20
        # Plain HTTP, one persistent client per arm, so both arms pay the same
        # client-side cost and neither reconnects per request.
        direct = httpx.Client(base_url="http://127.0.0.1:11434/v1", timeout=300,
                              headers={"Authorization": "Bearer ollama"})
        mochi = httpx.Client(base_url=f"http://127.0.0.1:{PORT}/v1", timeout=300,
                             headers={"Authorization": "Bearer unused"})

        def ask(client, q):
            body = {"model": MODEL, "temperature": 0, "max_tokens": MAX_TOKENS,
                    "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                                 {"role": "user", "content": q}]}
            start = time.perf_counter()
            try:
                ok = client.post("/chat/completions", json=body).status_code == 200
            except httpx.HTTPError:
                ok = False
            # A refusal (403) is still a timed request; it is reported apart.
            return (time.perf_counter() - start) * 1000, ok

        qs = queries(args.n)
        for q in qs[:3]:                      # warm both paths; not recorded
            ask(direct, q)
            ask(mochi, q)
        log.write_text("", encoding="utf-8")

        sampler = Sampler(gateway.pid)
        sampler.start()
        rows = []
        for i, q in enumerate(qs):
            order = [("direct", direct), ("mochi", mochi)]
            if i % 2:
                order.reverse()
            for arm, client in order:
                ms, ok = ask(client, q)
                rows.append({"i": i, "arm": arm, "ms": ms, "ok": ok})
            if (i + 1) % 20 == 0:
                print(f"  {i + 1}/{len(qs)}", flush=True)
        sampler.running = False
        sampler.join(2)
    finally:
        gateway.terminate()
        try:
            gateway.wait(15)
        except subprocess.TimeoutExpired:
            gateway.kill()

    telemetry = [json.loads(line) for line in log.read_text("utf-8").splitlines()
                 if line.strip()]
    inspection = [r["latency"]["inspection_ms"] for r in telemetry
                  if r.get("latency", {}).get("inspection_ms") is not None]
    own = [(r["latency"].get("inspection_ms") or 0) + (r["latency"].get("outbound_ms") or 0)
           for r in telemetry if r.get("latency")]
    d = [r["ms"] for r in rows if r["arm"] == "direct"]
    m = [r["ms"] for r in rows if r["arm"] == "mochi" and r["ok"]]
    # Per query, intercepted minus direct; queries MOCHI refused are left out,
    # since a refusal skips the model and would read as negative overhead.
    by_query: dict[int, dict] = {}
    for r in rows:
        by_query.setdefault(r["i"], {})[r["arm"]] = r
    paired = [p["mochi"]["ms"] - p["direct"]["ms"] for p in by_query.values()
              if p["mochi"]["ok"] and p["direct"]["ok"]]
    result = {
        "n_queries": len(qs), "model": MODEL, "max_tokens": MAX_TOKENS,
        "refused_by_mochi": sum(not r["ok"] for r in rows if r["arm"] == "mochi"),
        "direct_ms": summary(d), "intercepted_ms": summary(m),
        "end_to_end_difference_ms": summary(paired),
        "mochi_processing_ms": summary(own), "inspection_ms": summary(inspection),
        "gateway_cpu_percent_of_machine": summary(sampler.cpu),
        "gateway_rss_mb": summary(sampler.rss), "gateway_rss_idle_mb": idle,
        "gateway_committed_mb": summary(sampler.private),
        "machine_cores": sampler.cores,
        "machine_ram_gb": psutil.virtual_memory().total / 2**30,
    }
    (REPORTS / "latency_overhead.json").write_text(json.dumps(result, indent=2), "utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
