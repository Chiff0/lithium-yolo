#!/usr/bin/env python3
"""Pack thesis/ for Overleaf: python3 thesis/gradivo/overleaf_zip.py  ->  thesis-overleaf.zip in the repo root.
Leaves out build files, the fact sheets (gradivo/), the figure sources (slike/izvori/) and the compiled PDF."""
import os
import zipfile

repo = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
skip_ext = {".aux", ".bbl", ".bcf", ".blg", ".log", ".out", ".toc", ".md", ".fls", ".fdb_latexmk", ".gz"}
skip_dirs = {"gradivo", "izvori", "_minted"}
with zipfile.ZipFile(os.path.join(repo, "thesis-overleaf.zip"), "w", zipfile.ZIP_DEFLATED) as z:
    for root, dirs, files in os.walk(os.path.join(repo, "thesis")):
        dirs[:] = [d for d in dirs if not d.startswith("_minted") and d not in skip_dirs]
        for f in files:
            if os.path.splitext(f)[1] in skip_ext or f in ("latexmkrc", "diploma.pdf") or f.endswith(".run.xml"):
                continue
            p = os.path.join(root, f)
            z.write(p, os.path.relpath(p, os.path.join(repo, "thesis")))
print(sorted(zipfile.ZipFile(os.path.join(repo, "thesis-overleaf.zip")).namelist()))
