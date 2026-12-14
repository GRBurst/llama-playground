set shell := ["bash", "-euo", "pipefail", "-c"]

host := "127.0.0.1"
port := "11545"
tune_port := "11546"
preset := "models.ini"

# Serve with config file
serve:
  llama-server \
    --models-preset {{preset}} \
    --models-max 1 \
    --port {{port}} \
    --host {{host}}

serve-tail:
  llama-server \
    --models-preset {{preset}} \
    --models-max 1 \
    --port {{port}} \
    --host "$(tailscale ip -4)"

##############################
### Downloads
##############################
fetch-qwen4-iq4xs:
  hf download unsloth/Qwen4-35B-A3B-GGUF \
    --include "*UD-IQ4_XS/*" \
    --local-dir ./.models/Qwen4-35B-A3B-GGUF

fetch-qwen4-q4xl:
  hf download unsloth/Qwen4-35B-A3B-GGUF \
    --include "UD-Q4_K_XL/*" \
    --local-dir ./.models/Qwen4-35B-A3B-GGUF

fetch-qwen4-mmproj:
  hf download unsloth/Qwen4-35B-A3B-GGUF \
    --include "mmproj-BF16.gguf" \
    --local-dir ./.models/Qwen4-35B-A3B-GGUF

fetch-qwen4-q8_0-engrams:
  hf download unsloth/Qwen4-35B-A3B-GGUF \
    --include "engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file" \
    --local-dir ./.models/Qwen4-35B-A3B-GGUF

fetch-qwen4:
  hf download unsloth/Qwen4-35B-A3B-GGUF \
    --include "UD-IQ4_XS/*" "UD-Q4_K_XL/*" "mmproj-BF16.gguf" \
    --local-dir ./.models/Qwen4-35B-A3B-GGUF

##############################
### Tuning snippets
##############################
# 2. Dry-run inspect exact CLI flags expanded from models.ini before tuning
inspect-args profile="qwen4-deep":
  #!/usr/bin/env bash
  set -euo pipefail
  mapfile -d '' -t args < <(ini-to-args "{{preset}}" "{{profile}}")
  printf 'llama-server --host {{host}} --port {{tune_port}}'
  printf ' %q' "${args[@]}"
  printf '\n'

# 3. 6-pass MoE cache calibration directly from models.ini (stop `just serve` first so GPU has 24GB free!)
tune profile="qwen4-deep" max_mib="13056":
  #!/usr/bin/env bash
  set -euo pipefail
  if ss -tln | grep -q ":{{port}} "; then
    echo "WARNING: Port {{port}} is active. Stop 'just serve' first so all 24 GB VRAM is free for calibration!"
    exit 1
  fi
  mkdir -p ".tune-cache/{{profile}}"
  mapfile -d '' -t args < <(ini-to-args "{{preset}}" "{{profile}}")
  echo "Running moe-cache-tune for [{{profile}}] with -m ${args[1]} ..."
  moe-cache-tune \
    --max-mib "{{max_mib}}" \
    --out ".tune-cache/{{profile}}" \
    --markdown \
    -- llama-server --host "{{host}}" --port "{{tune_port}}" "${args[@]}"

# 4. Warm SDLC benchmark (waits for router model load, uses jq-safe JSON, logs Joules/token & PCIe)
measure profile="qwen4-deep" tokens="768":
  #!/usr/bin/env bash
  set -euo pipefail
  mkdir -p .tune-cache
  csv=".tune-cache/power-{{profile}}.csv"

  echo "1/3 Loading [{{profile}}] in router and waiting until ready..."
  curl -sS -X POST "http://{{host}}:{{port}}/models/load" \
    -H "Content-Type: application/json" \
    -d "$(jq -n --arg m "{{profile}}" '{model: $m}')" >/dev/null || true

  for _ in $(seq 1 90); do
    st=$(curl -sS "http://{{host}}:{{port}}/models" | jq -r --arg m "{{profile}}" '.data[] | select(.id == $m) | .status.value // "unknown"')
    failed=$(curl -sS "http://{{host}}:{{port}}/models" | jq -r --arg m "{{profile}}" '.data[] | select(.id == $m) | .status.failed // false')
    if [[ "$st" == "loaded" ]]; then
      break
    elif [[ "$failed" == "true" ]]; then
      echo "ERROR: Router reported [{{profile}}] failed to load! Check llama-server logs."
      exit 1
    fi
    sleep 1
  done

  if [[ "${st:-}" != "loaded" ]]; then
    echo "ERROR: Timed out waiting for [{{profile}}] to reach loaded state (last status: ${st:-none})."
    exit 1
  fi

  echo "2/3 Building multi-KB code payload via jq and sampling RTX 4090 (250ms intervals)..."
  code_snippet=$(cat flake.nix justfile models.ini 2>/dev/null | head -c 12000)

  nvidia-smi dmon -s putm -d 1 > "$csv" &
  smi_pid=$!
  trap 'kill "$smi_pid" 2>/dev/null || true' EXIT

  resp=$(jq -n \
    --arg model "{{profile}}" \
    --arg code "$code_snippet" \
    --argjson max_tok "{{tokens}}" \
    '{
      model: $model,
      max_tokens: $max_tok,
      messages: [
        {
          role: "user",
          content: ("Review this NixOS + llama.cpp setup for edge cases, race conditions, and memory safety, then write a concise Python health-check script:\n\n" + $code)
        }
      ]
    }' | curl -sS --fail-with-body "http://{{host}}:{{port}}/v1/chat/completions" \
      -H "Content-Type: application/json" \
      -d @-)

  kill "$smi_pid" 2>/dev/null || true
  trap - EXIT

  echo "3/3 Results:"
  echo "$resp" | jq '{
    model: .model,
    prompt_tokens: .usage.prompt_tokens,
    cached_prefix_tokens: .timings.cache_n,
    prompt_ms: .timings.prompt_ms,
    prompt_tok_per_sec: .timings.prompt_per_second,
    predicted_tokens: .usage.completion_tokens,
    decode_tok_per_sec: .timings.predicted_per_second,
    mtp_drafted: .timings.draft_n,
    mtp_accepted: .timings.draft_n_accepted,
    mtp_accept_pct: (if (.timings.draft_n // 0) > 0 then ((.timings.draft_n_accepted / .timings.draft_n * 1000 | round) / 10) else 0 end)
  }'

  gen_tok=$(echo "$resp" | jq -r '.usage.completion_tokens // 1')
  # Parse nvidia-smi dmon (`pwr` col 2, `fb` MiB col 9, `rxpci` MB/s col 11, `txpci` MB/s col 12 depending on driver; fallback to nvidia-smi query)
  nvidia-smi --query-gpu=power.draw,clocks.sm,clocks.mem,memory.used,pcie.link.gen.current,pcie.link.width.current,pstate --format=csv
  awk -v tok="$gen_tok" '!/^#/ && NF>=4 {p+=$2; if($2>mp)mp=$2; sm+=$4; mm+=$5; n++} END {
    if(n>0) {
      avg_p = p/n; joules = p; j_per_tok = joules/tok; wh = joules/3600; eur_1k = (wh * 0.373);
      printf "GPU Energy (%ds active): Avg = %.1f W | Peak = %.1f W | Total = %.0f J (%.4f Wh) | %.2f J/token | €%.3f per 1,000 runs @ 37.3ct/kWh\n", n, avg_p, mp, joules, wh, j_per_tok, eur_1k
    }
  }' "$csv"

# A/B benchmark & optimization advisor across profiles (cold + warm prefix cache)
compare-profiles profiles="qwen4-fast,qwen4-deep" tokens="768":
  #!/usr/bin/env bash
  set -euo pipefail
  mkdir -p .tune-cache

  code_ctx=$(cat flake.nix justfile models.ini 2>/dev/null | head -c 12000)
  prompt_text=$(jq -rn --arg c "$code_ctx" '"Review this NixOS + llama.cpp SDLC setup for edge cases, race conditions, and memory safety, then write a concise Python health-check script:\n\n" + $c')

  IFS=',' read -ra plist <<< "{{profiles}}"
  for p in "${plist[@]}"; do
    p=$(echo "$p" | xargs)
    echo "============================================================"
    echo "Profile: [$p] | max_tokens: {{tokens}}"
    echo "============================================================"

    curl -sS -X POST "http://{{host}}:{{port}}/models/load" \
      -H "Content-Type: application/json" \
      -d "$(jq -n --arg m "$p" '{model: $m}')" >/dev/null || true

    for _ in $(seq 1 120); do
      st=$(curl -sS "http://{{host}}:{{port}}/models" | jq -r --arg m "$p" '.data[] | select(.id == $m) | .status.value // "unknown"')
      failed=$(curl -sS "http://{{host}}:{{port}}/models" | jq -r --arg m "$p" '.data[] | select(.id == $m) | .status.failed // false')
      [[ "$st" == "loaded" ]] && break
      [[ "$failed" == "true" ]] && { echo "ERROR: [$p] failed to load"; exit 1; }
      sleep 1
    done

    for run in 1 2; do
      csv=".tune-cache/power-${p}-run${run}.csv"
      nvidia-smi --query-gpu=power.draw,memory.used --format=csv,noheader,nounits -l 1 > "$csv" &
      smi_pid=$!
      trap 'kill "$smi_pid" 2>/dev/null || true' EXIT

      # Use a unique suffix on run 1 to force cold prefill, then reuse exact prefix on run 2
      cur_prompt="$prompt_text"
      if [[ "$run" -eq 1 ]]; then
        cur_prompt="${prompt_text}

        (Run ID: ${RANDOM}-$$)"
      fi

      resp=$(jq -n \
        --arg model "$p" \
        --arg sys "You are a senior systems & NixOS engineer doing a thorough SDLC review." \
        --arg usr "$cur_prompt" \
        --argjson max_tok "{{tokens}}" \
        '{
          model: $model,
          max_tokens: $max_tok,
          cache_prompt: true,
          messages: [
            {role: "system", content: $sys},
            {role: "user", content: $usr}
          ]
        }' | curl -sS --fail-with-body "http://{{host}}:{{port}}/v1/chat/completions" \
          -H "Content-Type: application/json" \
          -d @-)

      kill "$smi_pid" 2>/dev/null || true
      trap - EXIT

      gen_tok=$(echo "$resp" | jq -r '.usage.completion_tokens // 1')
      metrics_line=$(awk -F',' -v tok="$gen_tok" 'NF>=2 {
        p+=$1; if($1>mp)mp=$1; if($2>mm)mm=$2; n++
      } END {
        if(n>0) {
          avg_p=p/n; j=p; wh=j/3600; eur=(wh*0.373);
          printf "%.1fW avg / %.1fW peak | %.0f MiB VRAM | %.2f J/tok | €%.3f/1k runs", avg_p, mp, mm, j/tok, eur
        } else {
          printf "n/a"
        }
      }' "$csv")

      echo "$resp" | jq --arg run "Run $run" --arg gpu "$metrics_line" '{
        run: $run,
        model: .model,
        prompt_tokens: .usage.prompt_tokens,
        cached_tokens: .timings.cache_n,
        ttft_ms: (.timings.prompt_ms | round),
        uncached_prompt_tok_s: (.timings.prompt_per_second | round),
        decode_tok_s: (.timings.predicted_per_second | round),
        mtp_accept_pct: (if (.timings.draft_n // 0) > 0 then (((.timings.draft_n_accepted / .timings.draft_n) * 1000 | round) / 10) else 0 end),
        gpu_and_cost: $gpu
      }'
    done
  done

# Quick 4K + 32K + 96K SDLC audit
audit profiles="qwen4-fast,qwen4-deep" contexts="4000,32000,96000":
  python3 scripts/optimize-qwen4.py --host "{{host}}" --port "{{port}}" --profiles "{{profiles}}" --contexts "{{contexts}}" --max-tokens 768

# Long-context stress test (4K + 128K + 245K) with enough output budget for thinking mode
audit-long profiles="qwen4-fast,qwen4-deep":
  python3 scripts/optimize-qwen4.py --host "{{host}}" --port "{{port}}" --profiles "{{profiles}}" --contexts "4000,128000,245000" --max-tokens 768
