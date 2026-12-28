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
# The manuscript holds two titles behind its switch: the negative framing first, then the default.
framing=default
if grep -q '^\\negativetrue' "$paper.tex"; then framing=negative; fi
title="$(sed -n 's/^\\title{\(.*\)}$/\1/p' "$paper.tex" | sed -n "$([[ "$framing" == negative ]] && echo 1 || echo 2)p")"
echo "Framing: $framing"
test -n "$title"
test "$(pdfinfo "$temp/$paper.pdf" | sed -n 's/^Title: *//p')" = "$title"
pdftotext -f 1 -l 1 "$temp/$paper.pdf" "$temp/first.txt"
# The title may wrap onto a second line.
tr -s '[:space:]' ' ' < "$temp/first.txt" | grep -Fq "$title"
pending="$(grep -cE '\[Pending:' "$temp/current.txt" || true)"
(( pending == 0 )) || echo "Draft: $pending lines still open a pending note"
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
# A deferred two-column float can otherwise land on page nine after Limitations.
for kind, count in (("Table", 3), ("Figure", 4)):
    for idx in range(1, count + 1):
        found = [i for i, text in enumerate(pages, 1) if re.search(rf"\b{kind}\s+{idx}:", text)]
        assert len(found) == 1 and found[0] <= 8, (kind, idx, found)
if limitations == 9:
    # Any scientific content before Limitations would count as a ninth content page.
    text = pages[8].split("Limitations", 1)[0]
    assert not re.search("[A-Za-z]", text), text[:200]
assert all(term in "\n".join(pages) for term in ("Vanilla GRPO", "20261209", "Limitations", "Ethical Considerations"))
assert not any(term in "\n".join(pages) for term in ("Iterative SFT", "OCD-Bench v5", "interim coverage", "??"))
case_page = pages[section("Two Test Cases") - 1]
assert all(s in case_page for s in ("Gain (R5", "Failure (R5", "A tie on the same branch"))
assert any(all(s in page for s in ("Behavior by clinician line", "Test means by clinician line", "Share of 240 test cases")) for page in pages)
print("Conclusion on page", conclusion, "and limitations on page", limitations)
PYCODE
cp "$temp/$paper.pdf" "$temp/$paper-source.zip" .
pdfinfo "$paper.pdf" | grep Pages
sha256sum "$paper.pdf" "$paper-source.zip"
echo "Verified source rebuild under $temp"
