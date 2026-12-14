{
  description = "llama-cpp CUDA SDLC playground";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    llama-cpp-src = {
      url = "github:ggml-org/llama.cpp";
      flake = false;
    };
  };

  outputs = {
    nixpkgs,
    llama-cpp-src,
    ...
  }: let
    system = "x86_64-linux";
    pkgs = import nixpkgs {
      inherit system;
      config.allowUnfree = true;
      config.cudaSupport = true;
    };
    llama-cpp-cuda =
      (pkgs.llama-cpp.override {
        cudaSupport = true;
      }).overrideAttrs (old: let
        revShort = builtins.substring 0 7 (llama-cpp-src.rev or "unknown");
        buildNum = builtins.substring 0 8 (llama-cpp-src.lastModifiedDate or "0");
        baseFlags = builtins.filter (
          f:
            !(pkgs.lib.hasPrefix "-DLLAMA_BUILD_NUMBER" f
              || pkgs.lib.hasPrefix "-DLLAMA_BUILD_COMMIT" f)
        ) (old.cmakeFlags or []);
      in {
        version = "1.1.1-${revShort}";
        src = llama-cpp-src;
        npmDepsHash = "sha256-DTRhawes52okfj8z8F5fhrU7KeAOUoxyAcb1xaaRyiw=";
        # npmDeps = old.npmDeps.overrideAttrs {
        #   outputHash = "sha256-DTRhawes52okfj8z8F5fhrU7KeAOUoxyAcb1xaaRyiw=";
        # };
        cmakeFlags =
          baseFlags
          ++ [
            (pkgs.lib.cmakeFeature "LLAMA_BUILD_NUMBER" buildNum)
            (pkgs.lib.cmakeFeature "LLAMA_BUILD_COMMIT" revShort)
          ];
      });
    moe-cache-tune =
      pkgs.writers.writePython3Bin "moe-cache-tune" {
        flakeIgnore = ["E501" "E265"];
      } (
        builtins.readFile "${llama-cpp-cuda.src}/scripts/moe-cache-tune.py"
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

        ot = merged.get("override-tensor", "")
        if not ("ffn_" in ot or "cpu-moe" in merged or "n-cpu-moe" in merged):
            sys.exit(
                f"Error: [{profile}] keeps 100% of MoE experts in VRAM. "
                "Only run `just tune` on an expert-offloaded profile like 'qwen4-deep'."
            )

        for k in (
            "moe-cache-mib",
            "moe-cache-cpu-share",
            "spec-type",
            "spec-draft-n-max",
            "spec-draft-n-ubatch",
            "chat-template-kwargs",
        ):
            merged.pop(k, None)

        model_path = merged.pop("model")
        args = ["-m", model_path]

        bool_flags = {"kv-offload", "mmproj-offload", "reasoning-preserve", "jinja"}
        for k, v in merged.items():
            if k in bool_flags:
                is_true = v.strip().lower() in ("true", "1", "on", "yes")
                args.append(f"--{k}" if is_true else f"--no-{k}")
            else:
                args.extend([f"--{k}", v.strip()])

        sys.stdout.buffer.write(b"\0".join(a.encode("utf-8") for a in args) + b"\0")
      '';

    # 4. Data-driven SDLC benchmark & config advisor (reads ./scripts/optimize-qwen4.py)
    optimize-qwen4 = pkgs.writeScriptBin "optimize-qwen4" ''
      #!${pkgs.python3}/bin/python3
      ${builtins.readFile ./scripts/optimize-qwen4.py}
    '';
  in {
    packages.${system} = {
      default = llama-cpp-cuda;
      inherit moe-cache-tune ini-to-args optimize-qwen4;
    };
    devShells.${system}.default = pkgs.mkShell {
      packages =
        [
          llama-cpp-cuda
          moe-cache-tune
          ini-to-args
          optimize-qwen4
        ]
        ++ (with pkgs; [
          python3
          just
          jq
          curl
          nvtop
          # huggingface-cli
          python314Packages.huggingface-hub
          # llama-cpp-vulkan
          vulkan-tools
          clinfo
        ]);

      shellHook = ''
        echo "Llama-cpp CUDA SDLC dev environment loaded."
        llama-server --version 2>/dev/null | head -n 2 || true
      '';
    };
  };
}
