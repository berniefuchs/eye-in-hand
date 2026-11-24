#!/usr/bin/env bash
# Build paper.pdf. In WSL this uses the Windows MiKTeX (no LaTeX in WSL); elsewhere pdflatex/latexmk on PATH.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
MIKTEX="/mnt/c/Users/bernh/AppData/Local/Programs/MiKTeX/miktex/bin/x64/pdflatex.exe"
if [ -x "$MIKTEX" ]; then
    W=$(wslpath -w "$PWD")
    for i in 1 2; do "$MIKTEX" -interaction=nonstopmode -halt-on-error --enable-installer -output-directory="$W" paper.tex > build.log 2>&1 || { grep -E "^!" -A3 build.log | head -12; exit 1; }; done
else
    pdflatex -interaction=nonstopmode -halt-on-error paper.tex > build.log 2>&1 && pdflatex -interaction=nonstopmode -halt-on-error paper.tex > build.log 2>&1 || { grep -E "^!" -A3 build.log | head -12; exit 1; }
fi
grep -E "Output written" build.log | tail -1
