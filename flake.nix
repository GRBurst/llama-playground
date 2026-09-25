{
  description = "llama-cpp playground for Laptops";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
  };

  outputs = {nixpkgs, ...}: let
    system = "x86_64-linux";
    pkgs = import nixpkgs {inherit system;};

    # Override llama-cpp to compile with Vulkan GPU offloading
    llama-cpp-vulkan = pkgs.llama-cpp.override {vulkanSupport = true;};
  in {
    devShells.${system}.default = pkgs.mkShell {
      packages = with pkgs; [
        just
        # huggingface-cli
        python314Packages.huggingface-hub
        llama-cpp-vulkan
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
