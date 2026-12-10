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
    # Declarative wrapper for upstream scripts/moe-cache-tune.py using exact matching source
    llamaMoeTune = pkgs.writeShellScriptBin "llama-moe-tune" ''
      exec ${pkgs.python3}/bin/python3 "${pkgs.llama-cpp-cuda.src}/scripts/moe-cache-tune.py" "$@" \
      -- ${pkgs.llama-cpp-cuda}/bin/llama-server
    '';
    # Override llama-cpp to compile with Vulkan GPU offloading
  in {
    devShells.${system}.default = pkgs.mkShell {
      packages = with pkgs; [
        just
        # huggingface-cli
        python314Packages.huggingface-hub
        llama-cpp-cuda
        llamaMoeTune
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
