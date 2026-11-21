# Manuscript source

Build the manuscript with the AAAI-27 author kit:

```sh
bash build.sh      # build/main.pdf and build/supplementary.pdf
make check         # offline dependency, citation, hash, and aggregate checks
make package       # dist/cdr-manuscript.zip for Overleaf
make tidy          # remove build intermediates
```

`main.tex` is the manuscript entry point; `supplementary.tex` is the separate
supplement. Both compile with pdfLaTeX and BibTeX.

The main text is 7 pages, 8 pages including references; the supplement is 5
pages. Target: Second Workshop on New Frontiers in Information Retrieval
(FrontierIR), AAAI 2027, which allows 4–7 main-text pages excluding references
and appendices. See `docs/SUBMISSION.md` for the pagination check.
