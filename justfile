# Serve with config file
serve:
  llama-server \
    --models-preset models.ini \
    --port 11545 \
    --host 127.0.0.1

serve-tail:
  llama-server \
    --models-preset models.ini \
    --port 11545 \
    --host "$(tailscale ip -4)"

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
