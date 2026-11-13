# Serve with flags
# serve:
#   llama-server \
#     -m ./Qwen3.5-35B-A3B-Q4_K_M.gguf \
#     -ngl 99 \
#     -c 65536 \
#     --api-key dummy \
#     --port 8080 \
#     --host 127.0.0.1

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

# Fetch model
fetch-gemma:
  hf download unsloth/gemma-4-E2B-it-qat-GGUF \
    --include "*Q4_K_XL*" \
    --local-dir .models

fetch-qwen38-q4s:
  hf download unsloth/Qwen3.8-27B-GGUF \
    --include "*UD-Q4_K_S*" \
    --local-dir .models

fetch-qwen38-q4xl:
  hf download unsloth/Qwen3.8-27B-GGUF \
    --include "*UD-Q4_K_XL*" \
    --local-dir .models

fetch-qwen38-q5m:
  hf download unsloth/Qwen3.8-27B-GGUF \
    --include "*UD-Q5_K_M*" \
    --local-dir .models
