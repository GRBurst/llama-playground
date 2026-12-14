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
# 2. Dry-run inspect exact CLI flags expanded from models.ini
inspect-args profile="qwen4-deep":
  #!/usr/bin/env bash
  set -euo pipefail
  mapfile -d '' -t args < <(ini-to-args "{{preset}}" "{{profile}}")
  printf 'llama-server --host {{host}} --port {{tune_port}}'
  printf ' %q' "${args[@]}"
  printf '\n'

# 3. 6-pass MoE cache calibration directly from models.ini (stop `just serve` first!)
tune profile="qwen4-deep" max_mib="14592":
  #!/usr/bin/env bash
  set -euo pipefail
  if ss -tln | grep -q ":{{port}} "; then
    echo "Stop 'just serve' on port {{port}} first so all 24 GB VRAM is free for calibration."
    exit 1
  fi
  mkdir -p ".tune-cache/{{profile}}"
  mapfile -d '' -t args < <(ini-to-args "{{preset}}" "{{profile}}")
  moe-cache-tune \
    --max-mib "{{max_mib}}" \
    --out ".tune-cache/{{profile}}" \
    --markdown \
    -- llama-server --host "{{host}}" --port "{{tune_port}}" "${args[@]}"

# 4. Empirically probe CUDA0 buffers (Target + MTP) and 95%-context VMM peak VRAM (stop `just serve` first!)
probe profile="qwen4-fast" overrides="":
  #!/usr/bin/env bash
  set -euo pipefail
  if ss -tln | grep -q ":{{port}} "; then
    echo "Stop 'just serve' on port {{port}} first so all 24 GB VRAM is free for probing."
    exit 1
  fi
  python3 scripts/probe-vram.py --ini "{{preset}}" --profile "{{profile}}" --overrides '{{overrides}}'

# 5. Sweep any parameter across values and automatically 95%-context stress-test the winner (stop `just serve` first!)
sweep profile key values overrides="":
  #!/usr/bin/env bash
  set -euo pipefail
  if ss -tln | grep -q ":{{port}} "; then
    echo "Stop 'just serve' on port {{port}} first so all 24 GB VRAM is free for sweeping."
    exit 1
  fi
  python3 scripts/probe-vram.py \
    --ini "{{preset}}" \
    --profile "{{profile}}" \
    --sweep-key "{{key}}" \
    --sweep-values "{{values}}" \
    --overrides '{{overrides}}'

# 6. Warm single-profile quick benchmark against running `just serve`
measure profile="qwen4-fast" tokens="768":
  #!/usr/bin/env bash
  set -euo pipefail
  mkdir -p .tune-cache
  csv=".tune-cache/power-{{profile}}.csv"

  curl -sS -X POST "http://{{host}}:{{port}}/models/load" \
    -H "Content-Type: application/json" \
    -d "$(jq -n --arg m "{{profile}}" '{model: $m}')" >/dev/null || true

  for _ in $(seq 1 120); do
    st=$(curl -sS "http://{{host}}:{{port}}/models" | jq -r --arg m "{{profile}}" '.data[] | select(.id == $m) | .status.value // "unknown"')
    failed=$(curl -sS "http://{{host}}:{{port}}/models" | jq -r --arg m "{{profile}}" '.data[] | select(.id == $m) | .status.failed // false')
    [[ "$st" == "loaded" ]] && break
    [[ "$failed" == "true" ]] && { echo "ERROR: [{{profile}}] failed to load."; exit 1; }
    sleep 1
  done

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
        {role: "user", content: ("Review this NixOS + llama.cpp setup for edge cases and write a concise Python health-check script:\n\n" + $code)}
      ]
    }' | curl -sS --fail-with-body "http://{{host}}:{{port}}/v1/chat/completions" \
      -H "Content-Type: application/json" \
      -d @-)

  kill "$smi_pid" 2>/dev/null || true
  trap - EXIT

  echo "$resp" | jq '{
    model: .model,
    prompt_tokens: .usage.prompt_tokens,
    cached_prefix_tokens: .timings.cache_n,
    prompt_ms: .timings.prompt_ms,
    prompt_tok_per_sec: .timings.prompt_per_second,
    predicted_tokens: .usage.completion_tokens,
    decode_tok_per_sec: .timings.predicted_per_second,
    mtp_drafted: .timings.draft_n,
    mtp_accepted: .timings.draft_n_accepted
  }'

  gen_tok=$(echo "$resp" | jq -r '.usage.completion_tokens // 1')
  awk -v tok="$gen_tok" '!/^#/ && NF>=4 {p+=$2; if($2>mp)mp=$2; n++} END {
    if(n>0) {
      avg_p=p/n; wh=p/3600;
      printf "GPU Energy (%ds): Avg = %.1f W | Peak = %.1f W | %.2f J/tok | €%.3f/1k runs\n", n, avg_p, mp, p/tok, wh*0.373
    }
  }' "$csv"

# 7. Multi-context SDLC audit (4K + 32K + 96K)
audit profiles="qwen4,qwen4-fast,qwen4-deep" contexts="4000,32000,96000":
  python3 scripts/optimize-qwen4.py --host "{{host}}" --port "{{port}}" --profiles "{{profiles}}" --contexts "{{contexts}}" --max-tokens 768

# 8. Long-context SDLC audit (4K + 128K + 200K)
audit-long profiles="qwen4,qwen4-fast,qwen4-deep":
  python3 scripts/optimize-qwen4.py --host "{{host}}" --port "{{port}}" --profiles "{{profiles}}" --contexts "4000,128000,200000" --max-tokens 768

# 9. 512K frontier handoff stress test on qwen4-large
audit-large:
  python3 scripts/optimize-qwen4.py --host "{{host}}" --port "{{port}}" --profiles "qwen4-large" --contexts "4000,480000" --max-tokens 512
