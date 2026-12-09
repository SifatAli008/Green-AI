# ACL DocInsights 2026 short paper (4 pages content + unlimited refs)

Theme focus: corpus alignment and evidence retrieval for medical document QA  
(`Beyond Plain Text: Bridging NLP and Document AI`).

Review version is anonymized (`\usepackage[review]{acl}`). For camera-ready, switch to `final` and restore author blocks.

## Compile (use this)

**Main file:** `acl_latex.tex`  
**Engine:** pdfLaTeX (not LuaLaTeX)

```text
pdflatex acl_latex
bibtex acl_latex
pdflatex acl_latex
pdflatex acl_latex
```

In Overleaf: Menu → Main document → `acl_latex.tex` → Compiler → pdfLaTeX → Recompile.

`acl_lualatex.tex` is kept in sync with the same paper body and is also pdfLaTeX-safe (the old Hindi/Arabic demo was removed).

## Do not

- Set the main document to a multilingual LuaLaTeX template demo
- Mix stale `output.bbl` from another root name; delete aux/bbl and rebuild if citations break
