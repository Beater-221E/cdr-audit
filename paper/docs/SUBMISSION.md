# FrontierIR submission format

Target: Second Workshop on New Frontiers in Information Retrieval (FrontierIR),
AAAI 2027. Requirements checked on 2026-11-21 against the
[official workshop CFP](https://frontier-ir-workshop.github.io/).

- Full papers: 4–7 main-text pages; references and appendices are excluded.
- Format: PDF using the AAAI-27 author kit.
- Review: double-blind. The manuscript and supplement retain anonymous authors.

## Verified pagination

The local pdfLaTeX/BibTeX build on 2026-11-21 gives:

| Document | Pages | Main-text boundary |
| --- | ---: | --- |
| `main.tex` | 8 including references | Conclusion ends on page 7; references begin below it |
| `supplementary.tex` | 5 | Separate supplementary material |

The preceding version had 9 total pages with main text extending to page 8.
The revised main text therefore meets the seven-page maximum. A total PDF
length of eight pages is compatible with this limit because references are
excluded. Recheck pagination after subsequent edits or a change of TeX engine.

The revision preserves all three main figures, the main contrast and absolute
performance tables, the input-length table, frozen estimates, confidence
intervals, and the author-confirmed repeat explanation. The interpretation
summary table, detailed execution reconstruction, and bootstrap implementation
details reside in the supplement. The style files, margins, and font sizes are
unchanged. No experiments, model calls, or statistical re-estimation were added.

Both documents compile without overfull-box or undefined-reference/citation
warnings. The primary-result page and final main-text page were visually checked.
Source hashes and the layout check are recorded in
`provenance/current_manuscript.json`. The main document and supplement remain
separate Overleaf entry points.
