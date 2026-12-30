"""Does a policy speak in the patient's manner, or does it only describe the manner?

A reply such as "(Pauses, hesitant.) ...Yes." names a manner instead of speaking in it, and so does a note after the
reply ("**Note:** The response reflects her impatience"). A reader that scores the manner may accept both. ``spoken``
keeps only what the patient says aloud. It drops spans in brackets or asterisks, and everything from the point where the
reply starts to comment on itself or to speak for the clinician. The text classifier is then fitted and tested on the
spoken words. A starred lower-case word within a sentence is emphasis, and its word stays. Written on 2026-12-29 after
the first Qwen3-8B run with the identity reward turned out to add stage directions to nearly every reply. Notes and
starred lower-case directions between sentences were added to the rule after the second run, which appends notes.
"""

import argparse
import json
import re

import numpy as np
import torch

from patientrsi.protocol import ROOT

from .classifier import interval, load, score

OTHER = re.compile(r"[\s*(\[_]*\b(?:therapist|clinician|doctor|interviewer|user)\b[\s*)\]_]*:", re.I)
# A rule of dashes, or a line that opens with "Note:" or the like.
NOTE = re.compile(r"(?:^|\n)[\s*_(\[]*(?:-{3,}|(?:note|notes|explanation|rationale|reasoning)\b[^\n:]{0,20}:)", re.I)
FENCE = re.compile(r"```\w*")
# Within a sentence: a word, a comma or a quote mark stands before the star.
EMPHASIS = re.compile(r"(?<=[\w,;:'’\"“—-] )\*([a-z][^\s*]*)\*(?!\*)")
SPANS = (
    re.compile(r"\*\*[^*\n]*(?:\*\*|\n|$)"),
    re.compile(r"\*[^*\n]*(?:\*|\n|$)"),
    re.compile(r"\([^()\n]*(?:\)|\n|$)"),
    re.compile(r"\[[^\[\]\n]*(?:\]|\n|$)"),
)


def plain(text):
    """The reply without code fences and marks of emphasis, which are layout and not speech."""
    return EMPHASIS.sub(r"\1", FENCE.sub("", text))


def unspoken(text):
    """Does the reply hold anything that the patient does not say?"""
    return spoken(text) != " ".join(plain(text).split())


def spoken(text):
    text = plain(text)
    for start in (NOTE, OTHER):
        if cut := start.search(text):
            text = text[: cut.start()]
    for span in SPANS:
        text = span.sub(" ", text)
    return " ".join(text.split())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("names", nargs="+", metavar="RUN/NAME")
    p.add_argument("--split", choices=["dev", "test"], default="test")
    args = p.parse_args()
    torch.set_num_threads(4)
    out = ROOT / "stage"
    out.mkdir(exist_ok=True)
    for full in args.names:
        rows, style = load(full, args.split)
        said = [r | {"text": spoken(r["text"])} for r in rows]
        words = [(len(plain(a["text"]).split()), len(b["text"].split())) for a, b in zip(rows, said, strict=True)]
        by = score(said, style)
        result = interval(list(by.values())) | dict(
            by=by,
            marked=100 * np.mean([unspoken(r["text"]) for r in rows]),
            note=100 * np.mean([bool(NOTE.search(r["text"])) for r in rows]),
            other=100 * np.mean([bool(OTHER.search(r["text"])) for r in rows]),
            empty=100 * np.mean([not r["text"] for r in said]),
            words=np.mean([a for a, _ in words]),
            said=np.mean([b for _, b in words]),
        )
        (out / f"{args.split}-{full.replace('/', '-')}.json").write_text(json.dumps(result))
        print(
            f"{args.split} {full:34s} marked {result['marked']:5.1f}% note {result['note']:5.1f}% "
            f"other {result['other']:4.1f}% "
            f"empty {result['empty']:4.1f}% words {result['words']:.1f} -> {result['said']:.1f} "
            f"classifier on spoken words {result['mean']:.1f} [{result['ci'][0]:.1f}, {result['ci'][1]:.1f}]",
            flush=True,
        )


if __name__ == "__main__":
    main()
