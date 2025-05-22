with import <nixpkgs> {};
gccStdenv.mkDerivation {
  name = "gcc-nix-shell";
  buildInputs = [
    gnumake
    python312
    python312Packages.matplotlib
    python312Packages.numpy
    python312Packages.psutil
  ];
}