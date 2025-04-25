with import <nixpkgs> {};
gccStdenv.mkDerivation {
  name = "gcc-nix-shell";
  buildInputs = [ gnumake criterion python314 ];
}