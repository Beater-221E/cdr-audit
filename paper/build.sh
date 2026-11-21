#!/usr/bin/env bash
set -euo pipefail
paper_repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$paper_repo_dir"
mkdir -p build
if command -v latexmk >/dev/null 2>&1; then
  latexmk -pdf -interaction=nonstopmode -halt-on-error -file-line-error -outdir=build main.tex supplementary.tex
else
  for paper_program in pdflatex bibtex; do
    if ! command -v "$paper_program" >/dev/null 2>&1; then
      printf 'Missing %s. Install a TeX distribution, or add its bin directory to PATH.\n' "$paper_program" >&2
      exit 1
    fi
  done
  for paper_document in main supplementary; do
    pdflatex -interaction=nonstopmode -halt-on-error -file-line-error -output-directory=build "$paper_document.tex"
    if [[ "$paper_document" == main ]]; then
      BIBINPUTS="$paper_repo_dir:" BSTINPUTS="$paper_repo_dir:" bibtex "build/$paper_document"
    fi
    pdflatex -interaction=nonstopmode -halt-on-error -file-line-error -output-directory=build "$paper_document.tex"
    pdflatex -interaction=nonstopmode -halt-on-error -file-line-error -output-directory=build "$paper_document.tex"
  done
fi
printf '\nBuilt build/main.pdf and build/supplementary.pdf\n'

