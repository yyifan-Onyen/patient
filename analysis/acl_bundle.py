"""Collect a checked manuscript and anonymous numerical evidence in one local archive."""

import hashlib
import io
import os
import re
from zipfile import ZIP_DEFLATED, ZipFile

from patientrsi.protocol import ROOT

from .acl_tables import PAPER

CONTENTS = """# {title}

The PDF contains the anonymized manuscript, followed by limitations, ethics, references
and appendices. The source archive contains LaTeX, BibTeX, the style files and figures.
The main file is {stem}.tex. Compile with a Unicode-capable LaTeX installation and BibTeX.

To check the three main tables and the appendix results on behavior by clinician line
and speaking style, extract the evidence archive and run reproduce.py with Python 3.11
and NumPy. The four CSV files contain numbers, method labels and case
indices. The included README describes the units, sampling design and intervals.
The scores are conditional on recorded model judgments. This archive does not supply
human ratings or evidence of clinical validity.

SHA256SUMS lists the digest of the PDF and both archives.
"""


def build():
    (manuscript,) = PAPER.glob("*.tex")
    stem = manuscript.stem
    (title,) = re.findall(r"^\\title\{([^{}]+)\}", manuscript.read_text(), re.MULTILINE)
    if stem != title.replace(" ", "-"):
        raise ValueError("Expected the manuscript filename to match its title")
    paths = [PAPER / f"{stem}.pdf", PAPER / f"{stem}-source.zip", ROOT / f"{stem}-evidence.zip"]
    files = {p.name: p.read_bytes() for p in paths}
    evidence = {"readings.csv", "ablations.csv", "wording.csv", "style.csv", "reproduce.py", "README.md"}
    for path in paths[1:]:
        with ZipFile(io.BytesIO(files[path.name])) as z:
            assert z.testzip() is None and len(z.namelist()) == len(set(z.namelist()))
            if path == paths[1]:
                assert manuscript.name in z.namelist()
                assert not any(b"preview" in z.read(f).lower() for f in ("tables/ablations.tex", "tables/signal.tex"))
                for name in z.namelist():
                    path_in_paper = (PAPER / name).resolve()
                    assert path_in_paper.is_relative_to(PAPER.resolve())
                    assert z.read(name) == path_in_paper.read_bytes()
            else:
                assert set(z.namelist()) == evidence
            for f in z.namelist():
                data = z.read(f)
                assert not any(k in data for k in (b"/home/local/", b"/raid/home/", b"private/key.json"))
    sums = "".join(f"{hashlib.sha256(v).hexdigest()}  {k}\n" for k, v in files.items())
    files["SHA256SUMS"] = sums.encode()
    files["README.md"] = CONTENTS.format(title=title, stem=stem).encode()
    output = ROOT / f"{stem}-review.zip"
    temp = ROOT / f".{output.name}.{os.getpid()}.tmp"
    with ZipFile(temp, "x", ZIP_DEFLATED) as z:
        for name, payload in files.items():
            z.writestr(name, payload)
    with ZipFile(temp) as z:
        assert z.testzip() is None and set(z.namelist()) == files.keys()
        assert all(z.read(k) == v for k, v in files.items())
    temp.replace(output)
    print(sums, end="")
    print(hashlib.sha256(output.read_bytes()).hexdigest(), output.name)


if __name__ == "__main__":
    build()
