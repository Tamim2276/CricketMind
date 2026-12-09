#!/usr/bin/env bash
# Zip paper/cricshot for Overleaf (New Project -> Upload Project).
# Run from the repo root:  bash paper/make_overleaf_zip.sh

set -e

PAPER=paper/cricshot
OUT=paper/cricshot_overleaf.zip
PY=.venv/Scripts/python.exe

if [ ! -d "$PAPER" ]; then
    echo "run this from the repo root, where paper/cricshot is"
    exit 1
fi

"$PY" - "$PAPER" "$OUT" <<'EOF'
import os
import sys
import zipfile

root = sys.argv[1]
out = sys.argv[2]

# build leftovers and files Overleaf makes itself
skip_ext = (".aux", ".log", ".out", ".bbl", ".blg", ".fls",
            ".fdb_latexmk", ".synctex.gz")
skip_names = ("main.pdf", "supplementary.pdf", "submit.tex")

count = 0
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for folder, _, files in os.walk(root):
        for name in files:
            if name.endswith(skip_ext) or name in skip_names:
                continue
            path = os.path.join(folder, name)
            inside = os.path.relpath(path, root).replace(os.sep, "/")
            z.write(path, inside)
            count += 1

size = os.path.getsize(out) / 1e6
print(f"{out}: {count} files, {size:.1f} MB")
EOF
