"""Build an anonymous, reproducible ACL source archive and check a clean build.

Run within the approved project environment, with OUT set to a RAID run.
No shell scripts, private paths, data files or additional papers enter the zip.
"""

import argparse
import hashlib
import io
import json
import os
import re
import subprocess
import tempfile
import unicodedata
import zipfile
from pathlib import Path

STYLES = {
    "acl.sty": "19dfeddc2c0e448f3926a0bef048a9db3f3611b46265b760caabd7ada4f361de",
    "acl_natbib.bst": "6fbb306202290f4b68e74ac1460a8b27398500cb6dfeb4492e74c457eae7cd1e",
}
PRIVATE = re.compile(
    r"(/raid/|/home/|/tmp/|/Users/|file://|@(?:gmail|outlook)\.|[.](?:env|pem)\b|PARTNERS/)", re.I
)
PLACEHOLDER = re.compile(r"\b(TODO|FIXME|INSERT|TBD|PLACEHOLDER|TKRESULTS)\b")
CITATION = re.compile(r"\\(?:no)?cite\w*(?:\[[^]]*\])*\{([^}]*)\}")
ENTRY = re.compile(r"^@\w+\s*{\s*([^,]+),", re.M)
FILE = re.compile(r"\\input\s*{([^}]+)}")
WARNINGS = re.compile(
    r"^!|^Overfull|Undefined control sequence|LaTeX (?:Font )?Warning:|"
    r"Package (?:natbib|hyperref) Warning|Missing character:|undefined references|"
    r"^.*(?i:unresolved citation|multiply defined|label\(s\) may have changed|duplicate destination)",
    re.M,
)


def digest(s):
    return hashlib.sha256(s).hexdigest()


def run(*cmd, cwd=None, environment=None):
    proc = subprocess.run(cmd, capture_output=True, cwd=cwd, env=environment, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(proc.stdout[-1200:] + "\n" + proc.stderr[-1000:])
    return proc.stdout


def collect(folder):
    members = {}
    articles = []
    labels, cites, links = [], set(), set()

    def ingest(name):
        assert re.fullmatch(r"[a-zA-Z0-9_-]+\.(?:tex|bib|bst|sty)", name), name
        path = folder / name
        assert path.resolve().parent == folder.resolve() and not path.is_symlink() and name not in members
        raw = path.read_bytes()
        members[name] = raw
        if name in STYLES:
            assert digest(raw) == STYLES[name]
        else:
            assert not PRIVATE.search(raw.decode()), name
        return raw.decode()

    def expand(name):
        body = ingest(name)
        assert not PLACEHOLDER.search(body), name
        lines = "\n".join(re.split(r"(?<!\\)%", s)[0] for s in body.splitlines())
        assert not re.search(r"\\(?:include|write18|openin|openout|readline|directlua)\b", lines)
        labels.extend(re.findall(r"\\label{([^}]+)}", lines))
        links.update(re.findall(r"\\(?:ref|eqref|pageref){([^}]+)}", lines))
        cites.update(k.strip() for block in CITATION.findall(lines) for k in block.split(","))
        return FILE.sub(lambda m: expand(m[1] + ".tex"), lines)

    for path in STYLES:
        ingest(path)
    tex = expand("paper.tex")
    for token in (
        r"\usepackage[review]{acl}",
        r"\documentclass[11pt]{article}",
        r"\author{Anonymous ACL submission}",
        r"\section*{Limitations}",
        r"\section*{Ethical considerations}",
        r"\section*{Acknowledgments}",
        "OpenAI Codex",
        r"\bibliography{refs}",
        r"\appendix",
    ):
        assert tex.count(token) == 1, token
    assert len(set(labels)) == len(labels) and not (links - set(labels)), links - set(labels)
    bib = ingest("refs.bib")
    entries = list(ENTRY.finditer(bib))
    keys = [m[1] for m in entries]
    assert len(set(keys)) == len(keys) and not (set(keys) ^ cites), set(keys) ^ cites
    assert all(re.fullmatch("[a-z0-9]+", k) for k in keys)
    for n, item in enumerate(entries):
        header = bib[: item.start()].splitlines()[-2:]
        assert len(header) == 2 and re.fullmatch(r"% Paper source: https?://\S+", header[0]), (item[1], header)
        assert re.match(r"% BibTeX source: https?://\S+", header[1]), (item[1], header)
        link = header[0].split()[-1].rstrip("/")
        assert link not in articles, (item[1], link)
        articles.append(link)
        tail = bib[item.end() : (entries[n + 1].start() if n + 1 < len(entries) else len(bib))]
        year = re.search(r"\byear\s*=\s*[\{\"]?(\d{4})", tail, re.I)
        assert year and year[1] in item[1], (item[1], year)
    assert len(keys) == bib.count("% Paper source: ") == bib.count("% BibTeX source: ")
    abstract = tex.partition(r"\begin{abstract}")[2].partition(r"\end{abstract}")[0]
    stats = dict(
        citations=len(keys),
        files=len(members),
        labels=len(labels),
        unused_labels=sorted(set(labels) - links),
        abstract_words=len(abstract.split()),
        figures=tex.count(r"\begin{figure"),
        tables=tex.count(r"\begin{table"),
    )
    return members, stats


def package(members):
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as handle:
        for k in sorted(members):
            info = zipfile.ZipInfo(k, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            handle.writestr(info, members[k])
    return out.getvalue()


def inspect_pdf(path):
    meta = run("pdfinfo", path)
    assert not re.search(r"^Author:\s*\S+", meta, re.M)
    assert not PRIVATE.search(meta)
    assert "(A4)" in meta and re.search(r"JavaScript:\s*no", meta)
    images = run("pdfimages", "-list", path).splitlines()[2:]
    assert not images, images[:3]
    fonts = run("pdffonts", path).splitlines()[2:]
    assert fonts and all(row.split()[-5] == "yes" and "Type 3" not in row for row in fonts)
    raw = run("pdftotext", "-layout", path, "-")
    assert not PRIVATE.search(raw) and "??" not in raw and not PLACEHOLDER.search(raw)
    pages = [v for v in raw.split("\f") if v.strip()]
    assert len(pages) == int(re.search(r"^Pages:\s*([0-9]+)", meta, re.M)[1])
    assert "Anonymous ACL submission" in pages[0] and "Abstract" in pages[0]
    last = next(k + 1 for k, v in enumerate(pages) if re.search(r"\bLimitations\b", v))
    refs = next(k + 1 for k, v in enumerate(pages) if re.search(r"\bReferences\b", v))
    assert 1 <= last <= 9 and refs >= last
    # ACL excludes limitations and end matter. A limitations heading on
    # page nine requires a separate inspection of material preceding it.
    if last == 9:
        top = pages[8].partition("Limitations")[0]
        assert not re.search("[a-zA-Z]{3,}", top), top[:200]
    return dict(
        pages=len(pages),
        limitations=last,
        references=refs,
        embedded_fonts=len(fonts),
        image_objects=len(images),
        layout_sha256=digest(raw.encode()),
        pdf_sha256=digest(path.read_bytes()),
    )


def tokens(pdf):
    raw = run("pdftotext", pdf, "-")
    s = unicodedata.normalize("NFKC", raw).partition("\nReferences\n")[0]
    s = re.sub(r"-\s*\n\s*", "", s)
    return re.findall(r"[a-z]+", s.lower())


def similarity(a, b, k=12):
    def windows(words):
        return {tuple(words[i : i + k]) for i in range(len(words) - k + 1)}

    left, right = windows(tokens(a)), windows(tokens(b))
    return dict(
        previous=b.name, width=k, current=len(left), previous_count=len(right), common=len(left & right)
    )


def clean(folder, pdf, prior, run_root):
    assert folder == Path("docs/paper") / Path(__file__).parent.name
    assert run_root.is_dir() and str(run_root.resolve()).startswith("/raid/")
    assert pdf.is_file() and pdf.parent == folder and pdf.suffix == ".pdf"
    members, stats = collect(folder)
    source = package(members)
    assert source == package(dict(reversed(list(members.items()))))
    audit = run_root / "typeset" / "audit" / digest(source)
    audit.mkdir(parents=True, exist_ok=True)
    file = audit / (pdf.stem + "-source.zip")
    if not file.exists():
        file.write_bytes(source)
    assert file.read_bytes() == source
    bundle = inspect_pdf(pdf)
    with tempfile.TemporaryDirectory(dir=audit, prefix="clean-") as t:
        tmp = Path(t)
        with zipfile.ZipFile(file) as archive:
            assert archive.testzip() is None and sorted(archive.namelist()) == sorted(members)
            for name in archive.namelist():
                assert archive.read(name) == members[name]
                (tmp / name).write_bytes(archive.read(name))
        run(
            "tectonic",
            "-X",
            "compile",
            "--only-cached",
            "--keep-logs",
            "--keep-intermediates",
            "paper.tex",
            cwd=tmp,
            environment={**os.environ, "SOURCE_DATE_EPOCH": "1798377600"},
        )
        log = (tmp / "paper.log").read_text()
        blg = (tmp / "paper.blg").read_text()
        bad = WARNINGS.findall(log)
        assert not bad, bad[:5]
        assert not re.search(r"(?i)error|warning|illegal", blg), blg
        assert len(re.findall(r"\\bibitem\b", (tmp / "paper.bbl").read_text())) == stats["citations"]
        rebuilt = inspect_pdf(tmp / "paper.pdf")
        for k in set(bundle) - {"pdf_sha256"}:
            assert bundle[k] == rebuilt[k], (k, bundle[k], rebuilt[k])
        stats["underfull"] = log.count("Underfull")
        stats["clean_pdf"] = rebuilt["pdf_sha256"]
    stats.update(bundle)
    stats["archive_sha256"] = digest(source)
    stats["comparison"] = []
    for previous in prior:
        assert previous.resolve().is_relative_to(Path("docs/paper").resolve())
        stats["comparison"].append(similarity(pdf, previous))
    report = audit / ("checks-" + bundle["pdf_sha256"][:12] + ".json")
    stats["inputs"] = {k: digest(v) for k, v in sorted(members.items())}
    report.write_text(json.dumps(stats, ensure_ascii=False, sort_keys=True, indent=2) + "\n")
    print(json.dumps({k: v for k, v in stats.items() if k != "inputs"}, ensure_ascii=False, indent=2))
    print(file)
    print(report)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("pdf", type=Path)
    p.add_argument("prior", nargs="*", type=Path)
    opt = p.parse_args()
    clean(opt.pdf.parent, opt.pdf, opt.prior, Path(os.environ["OUT"]))
