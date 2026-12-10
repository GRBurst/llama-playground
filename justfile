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
    --local-dir .models

fetch-qwen4-q4xl:
  hf download unsloth/Qwen4-35B-A3B-GGUF \
    --include "UD-Q4_K_XL/*" \
    --local-dir .models

fetch-qwen4-mmproj:
  hf download unsloth/Qwen4-35B-A3B-GGUF \
    --include "mmproj-BF16.gguf" \
    --local-dir .models

fetch-qwen4:
  hf download unsloth/Qwen4-35B-A3B-GGUF \
    --include "UD-IQ4_XS/*" "UD-Q4_K_XL/*" "mmproj-BF16.gguf" \
    --local-dir .models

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

# 4. End-to-end SDLC coding benchmark + RTX 4090 power/VRAM sampler against running `just serve`
measure profile="qwen4-fast" tokens="768":
  #!/usr/bin/env bash
  set -euo pipefail
  mkdir -p .tune-cache
  csv=".tune-cache/power-{{profile}}.csv"
  echo "Benchmarking [{{profile}}] on http://{{host}}:{{port}} ..."
  nvidia-smi --query-gpu=timestamp,power.draw,clocks.sm,memory.used --format=csv,noheader,nounits -l 1 > "$csv" &
  smi_pid=$!
  trap 'kill "$smi_pid" 2>/dev/null || true' EXIT

  curl -sS "http://{{host}}:{{port}}/v1/chat/completions" \
    -H "Content-Type: application/json" \
    -d '{
      "model": "{{profile}}",
      "max_tokens": {{tokens}},
      "messages": [
        {"role": "user", "content": "Design and implement a minimal async bounded work-stealing queue in Rust with graceful shutdown and unit tests."}
      ]
    }' | jq '{
      model: .model,
      prompt_tok_per_sec: .timings.prompt_per_second,
      decode_tok_per_sec: .timings.predicted_per_second,
      draft_n: .timings.draft_n,
      draft_accepted: .timings.draft_n_accepted
    }'

  awk -F', ' 'NF>=4 {p+=$2; if($2>mp)mp=$2; if($4>mm)mm=$4; n++} END {if(n>0) printf "GPU Telemetry (%ds): Avg Power = %.1f W | Peak Power = %.1f W | Peak VRAM = %.0f MiB\n", n, p/n, mp, mm}' "$csv"
