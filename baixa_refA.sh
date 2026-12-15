#!/bin/bash
# Downloads RT's D = 4 reference field RefA.dat from the ancillary files of Reiterer & Trubowitz,
# arXiv:1203.3766v1 ("Choptuik's critical spacetime exists", Comm. Math. Phys. 368 (2019)), and checks its sha256.
# The file is not redistributed here. Usage: bash baixa_refA.sh   (writes ref/dados/RefA.dat)
set -euo pipefail
cd "$(dirname "$0")"
F=ref/dados/RefA.dat
SHA=5776e6038f994e06b4b82fc638d797154f630aeee37b251058512d3cb4cd450b
mkdir -p ref/dados
if [ ! -f "$F" ]; then
  curl -sSfL -o "$F.part" "https://arxiv.org/src/1203.3766v1/anc/sourcecode/RefA.dat"
  mv "$F.part" "$F"
fi
echo "$SHA  $F" | sha256sum -c -
