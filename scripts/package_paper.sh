#!/usr/bin/env bash
# Build from local Tectonic caches. Compile the minimal source bundle in a new directory
# and require an exact PDF text match before installing the ZIP beside the paper.
set -euo pipefail
umask 077
source "$(cd "$(dirname "$0")" && pwd)/env.sh"
export CUDA_VISIBLE_DEVICES=""
cd "$OCD_REPO/docs/paper"
if [[ $# == 1 ]]; then
    staged="$(readlink -f "$1")"
    [[ "$staged" == "$OCD_RAID"/tmp/* && -d "$staged" ]] || exit 2
    cd "$staged"
elif [[ $# != 0 ]]; then
    exit 2
fi
# Use the root manuscript filename for every artifact, including staged builds.
shopt -s nullglob
manuscripts=(*.tex)
if (( ${#manuscripts[@]} != 1 )); then
    echo "Expected one root manuscript in $PWD" >&2
    exit 2
fi
paper="${manuscripts[0]%.tex}"
temp="$(mktemp -d "$OCD_RAID/tmp/paper-check.XXXXXXXX")"
export PAPER_CHECK="$temp" PAPER_STEM="$paper"
tectonic -X compile -C --outdir "$temp" --keep-logs "$paper.tex" > "$temp/build.log" 2>&1 ||
    { tail -30 "$temp/build.log"; exit 1; }
"$OCD_PY" - <<'PY'
import os
import re
import zipfile
from pathlib import Path

root = Path(os.environ["PAPER_CHECK"])
stem = os.environ["PAPER_STEM"]
archive_path = root / f"{stem}-source.zip"
files = {}
def include(path):
    if path in files:
        return
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(path)
    files[path] = path.read_bytes()
    if path.suffix != ".tex":
        return
    src = re.sub(r"(?<!\\)%.*", "", files[path].decode())
    for name in re.findall(r"\\input\{([^}]+)\}", src):
        include(Path(name).with_suffix(".tex"))
    for name in re.findall(r"\\InputIfFileExists\{([^}]+)\}", src):
        if Path(name).is_file():
            include(Path(name))
    for name in re.findall(r"\\includegraphics(?:\[[^]]+\])?\{([^}]+)\}", src):
        include(Path(name))
for item in (f"{stem}.tex","acl.sty","acl_natbib.bst","acl_bibtex.bib"):
    include(Path(item))
with zipfile.ZipFile(archive_path,"x",zipfile.ZIP_DEFLATED) as archive:
    for path,data in files.items():
        archive.writestr(str(path), data)
with zipfile.ZipFile(archive_path) as archive:
    assert archive.testzip() is None
    archive.extractall(root/"source")
print(len(files), "source files")
PY
(cd "$temp/source" && tectonic -X compile -C --keep-logs "$paper.tex" > "$temp/roundtrip.log" 2>&1) ||
    { tail -30 "$temp/roundtrip.log"; exit 1; }
for log in "$temp"/{,source/}"$paper".{log,blg}; do
    test -s "$log"
    if grep -Ei 'Overfull|Missing character|undefined|multiply defined|LaTeX Error|I couldn.t open|Warning--' "$log"; then exit 1; fi
done
pdftotext -layout "$temp/$paper.pdf" "$temp/current.txt"
pdftotext -layout "$temp/source/$paper.pdf" "$temp/extracted.txt"
cmp "$temp/current.txt" "$temp/extracted.txt"
title="$(sed -n 's/^\\title{\(.*\)}$/\1/p' "$paper.tex")"
test -n "$title"
test "$(pdfinfo "$temp/$paper.pdf" | sed -n 's/^Title: *//p')" = "$title"
pdftotext -f 1 -l 1 "$temp/$paper.pdf" "$temp/first.txt"
# The title may wrap onto a second line.
tr -s '[:space:]' ' ' < "$temp/first.txt" | grep -Fq "$title"
pending="$(grep -c 'PLACEHOLDER' "$temp/current.txt" || true)"
(( pending == 0 )) || echo "Draft: $pending lines still hold a placeholder"
# ACL long papers allow up to eight pages of content.
"$OCD_PY" - <<'PYCODE'
import os
import re
from pathlib import Path

pages = (Path(os.environ["PAPER_CHECK"]) / "current.txt").read_text().split("\f")
def section(name):
    return next(i for i, page in enumerate(pages, start=1) if re.search(r"\b" + name + r"\b", page))
conclusion = section("Conclusion")
limitations = section("Limitations")
assert conclusion <= 8 and conclusion <= limitations <= 9, (conclusion, limitations)
if limitations == 9:
    # The heading alone does not show that the text ends on page eight. Nothing may stand above Limitations on page nine.
    first = next(line for line in pages[8].splitlines() if re.search(r"[A-Za-z]", line))
    assert re.match(r"\s*\d*\s*Limitations\b", first), f"The conclusion runs onto page nine: {first.strip()}"
# A deferred float can otherwise land after the content pages. The appendix numbers its floats after those of the text.
appendix = section("This appendix describes")
for kind in ("Table", "Figure"):
    for i, text in enumerate(pages[8:appendix - 1], 9):
        assert not re.search(rf"^\s*(\d+\s+)?{kind}\s+\d+:", text, re.M), f"A {kind.lower()} on page {i} is after the text"
if limitations == 9:
    # Any scientific content before Limitations would count as a ninth content page.
    text = pages[8].split("Limitations", 1)[0]
    assert not re.search("[A-Za-z]", text), text[:200]
assert "??" not in "\n".join(pages)
print("Conclusion on page", conclusion, "and limitations on page", limitations)
PYCODE
cp "$temp/$paper.pdf" "$temp/$paper-source.zip" .
pdfinfo "$paper.pdf" | grep Pages
sha256sum "$paper.pdf" "$paper-source.zip"
echo "Verified source rebuild under $temp"
