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

# Fetch model
fetch-gemma:
  hf download unsloth/gemma-4-E2B-it-qat-GGUF \
    --include "*Q4_K_XL*" \
    --local-dir .models

fetch-qwen38:
  hf download unsloth/Qwen3.8-27B-GGUF \
    --include "*UD-Q4_K_XL*" \
    --local-dir .models
