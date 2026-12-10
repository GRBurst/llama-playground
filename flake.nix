{
  description = "llama-cpp playground for Laptops";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
  };

  outputs = {nixpkgs, ...}: let
    system = "x86_64-linux";
    pkgs = import nixpkgs {
      inherit system;
      config.allowUnfree = true;
    };
    moe-cache-tune =
      pkgs.writers.writePython3Bin "moe-cache-tune" {
        flakeIgnore = ["E501" "E265"];
      } (
        builtins.readFile "${pkgs.llama-cpp-cuda.src}/scripts/moe-cache-tune.py"
      );

    # 3. Tiny helper that expands any [profile] from models.ini into CLI flags for moe-cache-tune
    ini-to-args =
      pkgs.writers.writePython3Bin "ini-to-args" {
        flakeIgnore = ["E501" "W503"];
      } ''
        import configparser
        import sys

        if len(sys.argv) != 3:
            sys.exit("Usage: ini-to-args <models.ini> <profile>")

        ini_path, profile = sys.argv[1], sys.argv[2]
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

        if "model" not in merged:
            sys.exit(f"Error: [{profile}] has no 'model =' key")

        # Verify profile actually offloads MoE experts before running 6-pass tuner
        ot = merged.get("override-tensor", "")
        has_moe_offload = (
            "ffn_" in ot
            or "cpu-moe" in merged
            or "n-cpu-moe" in merged
        )
        if not has_moe_offload:
            sys.exit(
                f"Error: [{profile}] keeps 100% of MoE experts in VRAM. "
                "Only run `just tune` on an expert-offloaded profile like 'qwen4-sdlc-deep'."
            )

        # Strip keys controlled by moe-cache-tune or hitting draft VRAM accounting bug (#31911)
        strip_keys = {
            "moe-cache-mib",
            "moe-cache-cpu-share",
            "spec-type",
            "spec-draft-n-max",
            "chat-template-kwargs",
        }
        for k in strip_keys:
            merged.pop(k, None)

        # Put `-m <path>` FIRST so moe-cache-tune.py line 554 (`-m` / `--model` check) always succeeds
        model_path = merged.pop("model")
        args = ["-m", model_path]

        bool_flags = {
            "kv-offload",
            "mmproj-offload",
            "reasoning-preserve",
            "jinja",
        }
        for k, v in merged.items():
            if k in bool_flags:
                is_true = v.strip().lower() in ("true", "1", "on", "yes")
                args.append(f"--{k}" if is_true else f"--no-{k}")
            else:
                args.extend([f"--{k}", v.strip()])

        sys.stdout.buffer.write(b"\0".join(a.encode("utf-8") for a in args) + b"\0")
      '';
  in {
    devShells.${system}.default = pkgs.mkShell {
      packages = with pkgs; [
        just
        # huggingface-cli
        python314Packages.huggingface-hub
        llama-cpp-cuda
        moe-cache-tune
        ini-to-args
        # llama-cpp-vulkan
        vulkan-tools
        clinfo
      ];

      shellHook = ''
        echo "Llama-cpp dev environment loaded."
        echo "Verify Vulkan GPU acceleration with: vulkaninfo --summary"
      '';
    };
  };
}
