#!/usr/bin/env python3
"""Empirical VRAM, buffer-breakdown, and parameter-sweep profiler for llama-server."""

import argparse
import configparser
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

BOOL_FLAGS = {"kv-offload", "mmproj-offload", "reasoning-preserve", "jinja"}


FALLBACK_BOOL_FLAGS = {
    "metrics",
    "kv-offload",
    "mmproj-offload",
    "reasoning-preserve",
    "jinja",
    "cont-batching",
    "embedding",
    "reranking",
    "mlock",
    "warmup",
    "check-tensors",
}
FALLBACK_NEGATABLE = {
    "kv-offload",
    "mmproj-offload",
    "reasoning-preserve",
    "jinja",
    "cont-batching",
    "warmup",
}


def detect_cli_flags():
    """Inspect `llama-server --help` so 0-arg boolean flags are never passed a 'true'/'false' token."""
    bool_flags = set(FALLBACK_BOOL_FLAGS)
    negatable = set(FALLBACK_NEGATABLE)
    try:
        help_txt = subprocess.check_output(
            ["llama-server", "--help"], stderr=subprocess.STDOUT, text=True, timeout=10
        )
        all_opts = set(re.findall(r"(?<!\w)--([a-z0-9][a-z0-9-]*)", help_txt))
        for line in help_txt.splitlines():
            # Option lines look like: "       --metrics                        enable prometheus..."
            # Value-taking options have an uppercase/bracket arg right after the flag: "--ctx-size N" or "--fit [on|off]"
            m = re.match(
                r"^\s*(?:-[a-zA-Z0-9]+,\s*)?--([a-z0-9][a-z0-9-]*)(?:,\s*-[a-zA-Z0-9]+)?(?:\s{2,}|\s*$)",
                line,
            )
            if m:
                name = m.group(1)
                if name.startswith("no-"):
                    negatable.add(name[3:])
                else:
                    bool_flags.add(name)
        negatable |= {f for f in bool_flags if f"no-{f}" in all_opts}
    except Exception:
        pass
    return bool_flags, negatable


def load_profile_args(ini_path, profile, overrides):
    cfg = configparser.ConfigParser(interpolation=None)
    cfg.optionxform = str
    if not cfg.read(ini_path):
        sys.exit(f"Error: could not read {ini_path}")
    if profile not in cfg:
        avail = [s for s in cfg.sections() if s != "*"]
        sys.exit(f"Error: [{profile}] not in {ini_path}. Available: {avail}")

    merged = {}
    if "*" in cfg:
        merged.update(cfg["*"])
    merged.update(cfg[profile])

    for item in overrides:
        if "=" not in item:
            sys.exit(f"Invalid override '{item}', expected key=value")
        k, v = item.split("=", 1)
        k = k.strip()
        if v.strip() == "":
            merged.pop(k, None)
        else:
            merged[k] = v.strip()

    for path_key in ("model", "ple", "mmproj"):
        p = merged.get(path_key)
        if p and not os.path.exists(p.strip()):
            sys.exit(f"Error: [{profile}] {path_key} file not found: {p.strip()}")

    bool_flags, negatable = detect_cli_flags()
    args = []
    for k, v in merged.items():
        if k in bool_flags:
            is_true = v.strip().lower() in ("true", "1", "on", "yes")
            if is_true:
                args.append(f"--{k}")
            elif k in negatable:
                args.append(f"--no-{k}")
        else:
            args.extend([f"--{k}", v.strip()])
    return args, merged


class GpuMemMonitor:
    def __init__(self, gpu_index=0, interval=0.1):
        self.gpu_index = gpu_index
        self.interval = interval
        self.peak_used = 0
        self.min_free = 999999
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        cmd = [
            "nvidia-smi",
            "-i",
            str(self.gpu_index),
            "--query-gpu=memory.used,memory.free",
            "--format=csv,noheader,nounits",
        ]
        while not self._stop.is_set():
            try:
                out = subprocess.check_output(cmd, text=True, timeout=2).strip()
                used_s, free_s = [x.strip() for x in out.splitlines()[0].split(",")]
                used, free = int(float(used_s)), int(float(free_s))
                if used > self.peak_used:
                    self.peak_used = used
                if free < self.min_free:
                    self.min_free = free
            except Exception:
                pass
            self._stop.wait(self.interval)

    def start(self):
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=2)


def http_post(url, payload, timeout=300):
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def measure_cpt(base_url, sample):
    try:
        res = http_post(f"{base_url}/tokenize", {"content": sample}, timeout=15)
        n_tok = len(res.get("tokens", []))
        if n_tok > 0:
            return len(sample) / n_tok
    except Exception:
        pass
    return 2.34


def make_code(target_tokens, cpt):
    unit = "pub fn f(x: u64) -> u64 { x.wrapping_mul(31) ^ (x >> 3) }\n"
    target_chars = max(512, int(target_tokens * cpt))
    repeats = max(1, target_chars // len(unit))
    return unit * repeats


def probe_once(ini_path, profile, port, overrides, gpu_index=0, full_ctx=False):
    args, merged = load_profile_args(ini_path, profile, overrides)
    ctx_size = int(merged.get("ctx-size", "32768"))
    cmd = ["llama-server", "--host", "127.0.0.1", "--port", str(port), *args]
    base_url = f"http://127.0.0.1:{port}"

    mon = GpuMemMonitor(gpu_index=gpu_index, interval=0.1)
    mon.start()

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        start_new_session=True,
    )

    log_lines = []
    ready = threading.Event()
    exited = threading.Event()

    def reader():
        assert proc.stdout is not None
        for line in proc.stdout:
            log_lines.append(line.rstrip("\n"))
            if "listening on http://" in line:
                ready.set()
        exited.set()

    t_read = threading.Thread(target=reader, daemon=True)
    t_read.start()

    status = "OK"
    fail_reason = ""
    pp_tps = 0.0
    tg_tps = 0.0
    tested_ctx = 0

    try:
        deadline = time.time() + 120
        while time.time() < deadline:
            if ready.is_set():
                break
            if exited.is_set():
                status = "LOAD_FAIL"
                break
            time.sleep(0.1)

        if status == "OK" and not ready.is_set():
            status = "LOAD_TIMEOUT"

        # Phase 1: Short prompt + 16-token MTP decode (triggers ggml_cuda_pool_vmm::alloc)
        if status == "OK":
            cpt = measure_cpt(base_url, make_code(400, 2.34))
            target_tok = (
                int(ctx_size * 0.95) - 64 if full_ctx else min(2048, ctx_size - 128)
            )
            code_block = make_code(target_tok, cpt)
            try:
                body = http_post(
                    f"{base_url}/v1/chat/completions",
                    {
                        "max_tokens": 16,
                        "messages": [
                            {"role": "user", "content": f"Summarize:\n{code_block}"}
                        ],
                    },
                    timeout=600,
                )
                usage = body.get("usage", {})
                timings = body.get("timings", {})
                tested_ctx = usage.get("prompt_tokens", 0)
                pp_tps = round(timings.get("prompt_per_second", 0.0), 1)
                tg_tps = round(timings.get("predicted_per_second", 0.0), 1)
            except Exception as exc:
                status = "FULL_CTX_OOM" if full_ctx else "RUNTIME_OOM"
                fail_reason = str(exc)
    finally:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            proc.wait(timeout=5)
        except Exception:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:
                pass
        t_read.join(timeout=2)
        mon.stop()

    phase = "target"
    buffers = {"target_vram": {}, "mtp_vram": {}, "host_ram": {}, "warnings": []}
    vram_re = re.compile(
        r"(CUDA0 [^=\n]+buffer size|llama_moe_cache:[^\n]*?)\s*=?\s*([\d.]+)\s*MiB"
    )
    host_re = re.compile(
        r"((?:CUDA_Host|CPU_Mapped|CPU) [^=\n]+buffer size)\s*=\s*([\d.]+)\s*MiB"
    )

    for line in log_lines:
        if "creating MTP draft context" in line:
            phase = "mtp"
        if any(
            tag in line
            for tag in (
                "out of memory",
                "h_nextn_dev_alloc: failed",
                "failed to allocate",
                "Compute error",
                "exceeds the available context",
            )
        ):
            buffers["warnings"].append(line.split("] ", 1)[-1])

        mv = vram_re.search(line)
        if mv:
            key = f"{phase}_vram"
            lbl = mv.group(1).strip()
            buffers[key][lbl] = round(
                buffers[key].get(lbl, 0.0) + float(mv.group(2)), 1
            )

        mh = host_re.search(line)
        if mh:
            lbl = mh.group(1).strip()
            buffers["host_ram"][lbl] = round(
                buffers["host_ram"].get(lbl, 0.0) + float(mh.group(2)), 1
            )

    if status != "OK" and not fail_reason and buffers["warnings"]:
        fail_reason = buffers["warnings"][0]

    return {
        "profile": profile,
        "status": status,
        "tested_ctx": tested_ctx,
        "peak_vram_mib": mon.peak_used,
        "min_free_mib": mon.min_free if mon.min_free < 999999 else 0,
        "pp_tps": pp_tps,
        "tg_tps": tg_tps,
        "buffers": buffers,
        "fail_reason": fail_reason,
        "tail_logs": log_lines[-12:] if status != "OK" else [],
        "params": {
            "ctx-size": merged.get("ctx-size"),
            "cache-type-k": merged.get("cache-type-k"),
            "cache-type-v": merged.get("cache-type-v"),
            "ubatch-size": merged.get("ubatch-size"),
            "moe-cache-mib": merged.get("moe-cache-mib", "-"),
            "spec-draft-n-ubatch": merged.get("spec-draft-n-ubatch", "-"),
        },
    }


def main():
    p = argparse.ArgumentParser(
        description="Empirically measure llama.cpp CUDA VRAM & parameters."
    )
    p.add_argument("--ini", default="models.ini")
    p.add_argument("--profile", required=True)
    p.add_argument("--port", type=int, default=11549)
    p.add_argument("--gpu-index", type=int, default=0)
    p.add_argument("--overrides", default="", help="Space-separated key=val overrides")
    p.add_argument("--sweep-key", default=None)
    p.add_argument("--sweep-values", default=None)
    p.add_argument(
        "--no-full-ctx", action="store_true", help="Skip 95%% context stress check"
    )
    args = p.parse_args()

    base_overrides = shlex.split(args.overrides) if args.overrides.strip() else []
    runs = []

    if args.sweep_key and args.sweep_values:
        vals = [v.strip() for v in args.sweep_values.split(",") if v.strip()]
        for val in vals:
            ov = [*base_overrides, f"{args.sweep_key}={val}"]
            print(
                f"1/2 Screening [{args.profile}] {args.sweep_key}={val} (2K VMM check)...",
                flush=True,
            )
            res = probe_once(
                args.ini, args.profile, args.port, ov, args.gpu_index, full_ctx=False
            )
            runs.append((f"{val} (2K)", res))

        # Automatically stress-test the highest passing candidate at 95% of its ctx-size
        if not args.no_full_ctx:
            passing = [
                (val, r)
                for (lbl, r), val in zip(runs, vals)
                if r["status"] == "OK" and not r["buffers"]["warnings"]
            ]
            for val, _ in reversed(passing):
                ov = [*base_overrides, f"{args.sweep_key}={val}"]
                print(
                    f"2/2 Stress-testing winner [{args.profile}] {args.sweep_key}={val} at 95% ctx...",
                    flush=True,
                )
                res_full = probe_once(
                    args.ini, args.profile, args.port, ov, args.gpu_index, full_ctx=True
                )
                runs.append((f"{val} (95%ctx)", res_full))
                if res_full["status"] == "OK":
                    break
    else:
        do_full = not args.no_full_ctx
        print(
            f"Probing [{args.profile}] ({'95% ctx stress' if do_full else '2K check'})...",
            flush=True,
        )
        res = probe_once(
            args.ini,
            args.profile,
            args.port,
            base_overrides,
            args.gpu_index,
            full_ctx=do_full,
        )
        runs.append(("95%ctx" if do_full else "2K", res))

    print("\n=== Empirical CUDA0 Resource & Runtime Summary ===")
    print(
        f"{'Case':<18} | {'Status':<14} | {'PromptTok':>9} | {'Peak VRAM':>10} | "
        f"{'Min Free':>9} | {'pp t/s':>7} | {'tg t/s':>7}"
    )
    print("-" * 92)
    for label, r in runs:
        print(
            f"{label:<18} | {r['status']:<14} | {r['tested_ctx']:>9} | {r['peak_vram_mib']:>7} MiB | "
            f"{r['min_free_mib']:>6} MiB | {r['pp_tps']:>7.1f} | {r['tg_tps']:>7.1f}"
        )

    print("\n=== Detailed Buffer Breakdown & Warnings ===")
    for label, r in runs:
        print(f"\n[{r['profile']} :: {label}] params={r['params']}")
        print(f"  Target VRAM buffers: {r['buffers']['target_vram']}")
        print(f"  MTP    VRAM buffers: {r['buffers']['mtp_vram']}")
        if r["buffers"]["host_ram"]:
            print(f"  Host DDR5   buffers: {r['buffers']['host_ram']}")
        for w in r["buffers"]["warnings"]:
            print(f"  WARNING: {w}")
        if r["tail_logs"]:
            print("  Last server log lines:")
            for tl in r["tail_logs"]:
                print(f"    {tl}")


if __name__ == "__main__":
    main()
