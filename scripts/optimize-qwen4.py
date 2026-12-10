#!/usr/bin/env python3
"""Data-driven SDLC benchmark & config advisor for Qwen4-35B-A3B on llama-server."""

import argparse
import json
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

EUR_PER_KWH = 0.373
TOTAL_VRAM_MIB = 24564


def http_json(url, payload=None, timeout=600):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data else {}
    req = urllib.request.Request(url, data=data, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} from {url}: {body[:400]}") from exc


def wait_for_model(base_url, profile, timeout_s=180):
    try:
        http_json(f"{base_url}/models/load", {"model": profile}, timeout=30)
    except RuntimeError:
        pass  # Already loaded or loading

    deadline = time.time() + timeout_s
    last_status = "unknown"
    while time.time() < deadline:
        info = http_json(f"{base_url}/models", timeout=15)
        for item in info.get("data", []):
            if item.get("id") == profile:
                st = item.get("status", {})
                last_status = st.get("value", "unknown")
                if last_status == "loaded":
                    return
                if st.get("failed"):
                    raise RuntimeError(
                        f"Router failed to load [{profile}]. Check llama-server logs."
                    )
        time.sleep(1.0)
    raise RuntimeError(f"Timed out loading [{profile}] (last status: {last_status})")


def read_cpu_rapl_uj():
    path = "/sys/class/powercap/intel-rapl:0/energy_uj"
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return int(fh.read().strip())
    except OSError:
        return None


class GpuSampler:
    def __init__(self, interval=0.25):
        self.interval = interval
        self.samples = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        cmd = [
            "nvidia-smi",
            "--query-gpu=power.draw,memory.used,clocks.sm,temperature.gpu",
            "--format=csv,noheader,nounits",
        ]
        while not self._stop.is_set():
            try:
                out = subprocess.check_output(cmd, text=True, timeout=2).strip()
                parts = [p.strip() for p in out.splitlines()[0].split(",")]
                if len(parts) >= 4:
                    self.samples.append(
                        (
                            time.monotonic(),
                            float(parts[0]),
                            float(parts[1]),
                            float(parts[2]),
                            float(parts[3]),
                        )
                    )
            except Exception:
                pass
            self._stop.wait(self.interval)

    def start(self):
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=2)

    def summary(self, elapsed_s):
        if not self.samples:
            return {
                "avg_w": 0.0,
                "peak_w": 0.0,
                "peak_vram": 0.0,
                "joules": 0.0,
                "temp": 0.0,
            }
        pwrs = [s[1] for s in self.samples]
        vrams = [s[2] for s in self.samples]
        temps = [s[4] for s in self.samples]
        avg_w = sum(pwrs) / len(pwrs)
        return {
            "avg_w": avg_w,
            "peak_w": max(pwrs),
            "peak_vram": max(vrams),
            "joules": avg_w * elapsed_s,
            "temp": max(temps),
        }


def measure_chars_per_token(base_url, profile, sample_text):
    try:
        res = http_json(
            f"{base_url}/tokenize",
            {"model": profile, "content": sample_text},
            timeout=15,
        )
        n_tok = len(res.get("tokens", []))
        if n_tok > 0:
            return len(sample_text) / n_tok
    except Exception:
        pass
    return 2.34


def build_code_context(target_tokens, seed_tag, needle_code, chars_per_tok=2.34):
    """Generates deterministic Rust-like code sized accurately to target_tokens."""
    target_chars = max(800, int(target_tokens * chars_per_tok))
    chunks = [f"// Benchmark Seed: {seed_tag}\n"]
    cur_len = len(chunks[0])
    i = 0
    needle_inserted = False
    while cur_len < target_chars:
        if not needle_inserted and cur_len >= target_chars // 2:
            block = (
                f"// CRITICAL_AUDIT_TOKEN: {needle_code}\n"
                f'pub const AUDIT_SHARD_KEY: &str = "{needle_code}";\n'
            )
            chunks.append(block)
            cur_len += len(block)
            needle_inserted = True
        block = (
            f"pub fn process_shard_{i}(buf: &[u64], offset: usize) -> u64 {{\n"
            f"    let mut acc: u64 = {i * 37 + 13};\n"
            f"    for (idx, val) in buf.iter().enumerate() {{\n"
            f"        acc = acc.wrapping_add(val.rotate_left(((idx + offset + {i}) % 63) as u32));\n"
            f"    }}\n"
            f"    acc ^ 0x{(i * 2654435761) & 0xFFFFFFFF:08x}\n"
            f"}}\n\n"
        )
        chunks.append(block)
        cur_len += len(block)
        i += 1
    return "".join(chunks)


def run_chat(base_url, profile, messages, max_tokens):
    sampler = GpuSampler(interval=0.25)
    rapl_start = read_cpu_rapl_uj()
    t0 = time.monotonic()
    sampler.start()
    try:
        resp = http_json(
            f"{base_url}/v1/chat/completions",
            {
                "model": profile,
                "max_tokens": max_tokens,
                "cache_prompt": True,
                "messages": messages,
            },
            timeout=900,
        )
    finally:
        elapsed = time.monotonic() - t0
        sampler.stop()
        rapl_end = read_cpu_rapl_uj()

    gpu = sampler.summary(elapsed)
    cpu_j = None
    if rapl_start is not None and rapl_end is not None and rapl_end >= rapl_start:
        cpu_j = (rapl_end - rapl_start) / 1e6

    usage = resp.get("usage", {})
    timings = resp.get("timings", {})
    choice = resp.get("choices", [{}])[0].get("message", {})
    text = (
        (choice.get("content") or "") + "\n" + (choice.get("reasoning_content") or "")
    )

    gen_tok = max(1, usage.get("completion_tokens", 1))
    draft_n = timings.get("draft_n") or 0
    draft_acc = timings.get("draft_n_accepted") or 0
    j_per_tok = gpu["joules"] / gen_tok
    eur_1k = (gpu["joules"] / 3600.0) * EUR_PER_KWH

    return {
        "prompt_tok": usage.get("prompt_tokens", 0),
        "cached_tok": timings.get("cache_n", 0),
        "ttft_ms": round(timings.get("prompt_ms", 0.0)),
        "pp_tps": round(timings.get("prompt_per_second", 0.0), 1),
        "tg_tps": round(timings.get("predicted_per_second", 0.0), 1),
        "gen_tok": gen_tok,
        "mtp_pct": round((draft_acc / draft_n) * 100.0, 1) if draft_n > 0 else 0.0,
        "avg_w": round(gpu["avg_w"], 1),
        "peak_w": round(gpu["peak_w"], 1),
        "vram_mib": round(gpu["peak_vram"]),
        "j_per_tok": round(j_per_tok, 2),
        "cpu_j": round(cpu_j, 1) if cpu_j is not None else None,
        "eur_1k": round(eur_1k, 3),
        "text": text,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Optimize Qwen4-35B-A3B llama-server profiles."
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=11545)
    parser.add_argument("--profiles", default="qwen4-fast,qwen4-deep")
    parser.add_argument("--contexts", default="4000,32000,96000")
    parser.add_argument("--max-tokens", type=int, default=384)
    parser.add_argument("--out", default=".tune-cache/sdlc-audit.json")
    args = parser.parse_args()

    base_url = f"http://{args.host}:{args.port}"
    profiles = [p.strip() for p in args.profiles.split(",") if p.strip()]
    contexts = [int(c.strip()) for c in args.contexts.split(",") if c.strip()]
    results = []

    print(
        f"Target server: {base_url} | Profiles: {profiles} | Context sweep: {contexts}\n"
    )
    for profile in profiles:
        print(f"=== Loading [{profile}] ===")
        wait_for_model(base_url, profile)
        sample = build_code_context(500, "calib", "CALIB-0000", 2.34)
        cpt = measure_chars_per_token(base_url, profile, sample)

        for ctx in contexts:
            safe_ctx = min(ctx, 258000 - args.max_tokens)
            seed = f"{profile}-{safe_ctx}-{int(time.time())}"
            needle = f"NIX-AUDIT-{safe_ctx}-9472"
            code = build_code_context(safe_ctx, seed, needle, chars_per_tok=cpt)

            sys_msg = {
                "role": "system",
                "content": "You are a concise senior Rust and NixOS engineer.",
            }
            user_msg_1 = {
                "role": "user",
                "content": (
                    f"{code}\n\n"
                    "1) State the exact value of AUDIT_SHARD_KEY from the code above.\n"
                    "2) Write a concise 15-line Rust unit test verifying process_shard_0."
                ),
            }

            # Pass A: Cold Prefill + Needle Recall
            r_cold = run_chat(base_url, profile, [sys_msg, user_msg_1], args.max_tokens)
            r_cold["profile"] = profile
            r_cold["phase"] = f"cold-{ctx // 1000}k"
            r_cold["needle_ok"] = needle in r_cold["text"]
            results.append(r_cold)

            # Pass B: Multi-turn append (simulates coding agent adding a 2nd turn)
            messages_turn2 = [
                sys_msg,
                user_msg_1,
                {
                    "role": "assistant",
                    "content": f"AUDIT_SHARD_KEY is {needle}. Here is the test.",
                },
                {
                    "role": "user",
                    "content": "Now add a second test checking overflow wrapping on u64::MAX.",
                },
            ]
            r_warm = run_chat(base_url, profile, messages_turn2, args.max_tokens)
            r_warm["profile"] = profile
            r_warm["phase"] = f"warm-turn2-{ctx // 1000}k"
            r_warm["needle_ok"] = None
            results.append(r_warm)

            print(
                f"  [{profile}] {r_cold['phase']:<12} | tok={r_cold['prompt_tok']:>6} | "
                f"pp={r_cold['pp_tps']:>6.1f} t/s | tg={r_cold['tg_tps']:>5.1f} t/s | "
                f"TTFT={r_cold['ttft_ms']:>6} ms | VRAM={r_cold['vram_mib']:>5} MiB | "
                f"needle={'PASS' if r_cold['needle_ok'] else 'FAIL'}"
            )
            hit_pct = (r_warm["cached_tok"] / max(1, r_warm["prompt_tok"])) * 100.0
            print(
                f"  [{profile}] {r_warm['phase']:<12} | hit={hit_pct:>5.1f}% ({r_warm['cached_tok']:>6}/{r_warm['prompt_tok']:<6}) | "
                f"TTFT={r_warm['ttft_ms']:>6} ms | tg={r_warm['tg_tps']:>5.1f} t/s | "
                f"J/tok={r_warm['j_per_tok']:>4.2f} | MTP={r_warm['mtp_pct']:>4.1f}%"
            )

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    clean_dump = [{k: v for k, v in r.items() if k != "text"} for r in results]
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(clean_dump, fh, indent=2)

    print("\n=== Automated Data-Driven Recommendations ===")
    for profile in profiles:
        pr = [r for r in results if r["profile"] == profile]
        max_vram = max(r["vram_mib"] for r in pr)
        free_vram = TOTAL_VRAM_MIB - max_vram
        cold_runs = [r for r in pr if r["phase"].startswith("cold-")]
        warm_runs = [r for r in pr if r["phase"].startswith("warm-")]
        avg_hit = sum(
            (r["cached_tok"] / max(1, r["prompt_tok"])) * 100 for r in warm_runs
        ) / max(1, len(warm_runs))
        tg_drop = (
            cold_runs[0]["tg_tps"] - cold_runs[-1]["tg_tps"]
            if len(cold_runs) > 1
            else 0.0
        )
        needle_pass = sum(1 for r in cold_runs if r["needle_ok"])

        print(
            f"- [{profile}]: Peak VRAM = {max_vram} MiB ({free_vram} MiB free) | "
            f"Avg Turn-2 Cache Hit = {avg_hit:.1f}% | Needle Recall = {needle_pass}/{len(cold_runs)} | "
            f"Decode Drop ({contexts[0]//1000}k->{contexts[-1]//1000}k) = {tg_drop:+.1f} t/s"
        )
        if free_vram < 350:
            print(
                "    -> WARNING: Very tight VRAM (<350 MiB free). Lower `moe-cache-mib` by 512 MiB or lower `ubatch-size`."
            )
        elif free_vram > 1100 and "deep" in profile:
            print(
                f"    -> OPPORTUNITY: {free_vram} MiB free VRAM. You can raise `moe-cache-mib` by ~{free_vram - 650} MiB."
            )
        if avg_hit < 75.0:
            print(
                "    -> CACHE TUNING: Turn-2 hit rate <75%. Lower `ubatch-size` (e.g. 2048 -> 1024) or raise `ctx-checkpoints` (16 -> 32)."
            )
        if (
            len(cold_runs) > 1
            and cold_runs[-1]["tg_tps"] < 0.70 * cold_runs[0]["tg_tps"]
        ):
            print(
                "    -> LONG-CTX CHECK: >30% decode drop at long context. Verify `llama-server --version` is >= b13045 (PR #33682)."
            )

    print(f"\nFull raw JSON saved to {args.out}")


if __name__ == "__main__":
    main()
