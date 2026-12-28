"""Compile a shorter appendix against the unchanged article and audit the package.

The full paper is the source of the article, styles, references and shared
tables. The compact version has its own appendix and only the cited entries.
All intermediate files and source archives remain on the project volume.
"""

import argparse
import json
import os
import re
import tempfile
from pathlib import Path

from . import manuscript as quality

FOLDER = Path("docs/paper") / Path(__file__).parent.name
ENTRY = "review-appendix"
STAMP = "1798377600"


def entries(bib):
    starts = list(quality.ENTRY.finditer(bib))
    offsets = []
    for m in starts:
        p = bib.rfind("\n", 0, m.start()) + 1
        while p:
            prev = bib.rfind("\n", 0, p - 1) + 1
            if not bib[prev:p].startswith("%"):
                break
            p = prev
        assert "% Paper source: " in bib[p : m.start()] and "% BibTeX source: " in bib[p : m.start()]
        offsets.append(p)
    assert starts and len(starts) == bib.count("% Paper source: ")
    offsets.append(len(bib))
    parts = {m[1]: bib[offsets[k] : offsets[k + 1]].strip() for k, m in enumerate(starts)}
    assert len(parts) == len(starts)
    return parts


def copy_project(base):
    dest = base / FOLDER
    dest.mkdir(parents=True)
    raw = (FOLDER / "paper.tex").read_text()
    assert raw.count(r"\appendix") == 1
    main, _, _ = raw.partition(r"\appendix")
    trunk = main + "\\appendix\n\\input{" + ENTRY + "}\n\\end{document}\n"
    seen = set()
    needed = set()
    refs, labels = set(), set()

    def materialize(name, body=None):
        path = FOLDER / name
        assert path.parent == FOLDER and not path.is_symlink()
        assert re.fullmatch(r"[a-zA-Z0-9_-]+\.tex", name) and name not in seen
        seen.add(name)
        if body is None:
            body = path.read_text()
        content = "\n".join(re.split(r"(?<!\\)%", line)[0] for line in body.splitlines())
        needed.update(k.strip() for match in quality.CITATION.findall(content) for k in match.split(","))
        refs.update(re.findall(r"\\(?:ref|eqref|pageref){([^}]+)}", content))
        labels.update(re.findall(r"\\label{([^}]+)}", content))
        (dest / name).write_text(body)
        for sub in quality.FILE.findall(content):
            materialize(sub + ".tex")

    materialize("paper.tex", trunk)
    for style in quality.STYLES:
        (dest / style).write_bytes((FOLDER / style).read_bytes())
    bib = entries((FOLDER / "refs.bib").read_text())
    assert needed <= bib.keys(), sorted(needed - bib.keys())
    subset = "\n\n".join(v for k, v in bib.items() if k in needed) + "\n"
    (dest / "refs.bib").write_text(subset)
    assert all(bib[k] == v for k, v in entries(subset).items())
    assert not (refs - labels), sorted(refs - labels)
    assert (dest / "paper.tex").read_text().partition(r"\appendix")[0] == main
    bundle, summary = quality.collect(dest)
    return dest, bundle, summary


def compile_review(stem, check):
    assert re.fullmatch(r"[A-Z][A-Za-z0-9]+", stem)
    assert (FOLDER / (stem + ".pdf")).exists()
    folder = FOLDER.resolve()
    root = Path(os.environ["OUT"]).resolve(strict=True)
    assert str(root).startswith("/raid/") and Path(os.environ["R"]).resolve() in root.parents
    tmp = root / "typeset" / "reviews"
    tmp.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=tmp) as stage:
        dest, bundle, report = copy_project(Path(stage))
        digest = quality.digest(quality.package(bundle))
        print("Article preserved", report["citations"], report["figures"], report["tables"], digest, flush=True)
        if check:
            return
        cache = tmp / digest
        cache.mkdir(exist_ok=True)
        quality.run(
            "tectonic",
            "-X",
            "compile",
            "--only-cached",
            "--keep-logs",
            "--keep-intermediates",
            "paper.tex",
            cwd=dest,
            environment={**os.environ, "SOURCE_DATE_EPOCH": STAMP},
        )
        for stem_ext in ("log", "blg", "pdf"):
            name = "paper." + stem_ext
            (cache / name).write_bytes((dest / name).read_bytes())
        log = (cache / "paper.log").read_text()
        bad = quality.WARNINGS.findall(log)
        assert not bad, (bad[:4], cache)
        pdf = stem + "-review.pdf"
        (dest / "paper.pdf").rename(dest / pdf)
        # Use the same clean-room tests as the extended article. No prior
        # manuscript is bundled. The extended article is checked separately.
        cwd = Path.cwd()
        try:
            os.chdir(stage)
            quality.clean(FOLDER, FOLDER / pdf, [], root)
        finally:
            os.chdir(cwd)
        checked = quality.inspect_pdf(dest / pdf)
        out = folder / pdf
        archive = root / "typeset" / "audit" / digest / (Path(pdf).stem + "-source.zip")
        assert quality.digest(archive.read_bytes()) == digest
        (cache / "manifest.json").write_text(json.dumps(dict(source=digest, **checked), indent=2) + "\n")
        out.write_bytes((dest / pdf).read_bytes())
        print("Clean review", pdf, checked["pages"], "pages", checked["pdf_sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stem")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    compile_review(args.stem, args.check)
