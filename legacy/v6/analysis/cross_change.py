"""What training changes, as measured and at equal reply length.

Short replies carry fewer cues, so a policy that writes less is recognized less. The comparison at equal length sorts
the replies to contrast items into bins of words and gives the reference the length distribution of the policy:
sum over bins of (share of the policy's replies in the bin) x (mean of the policy - mean of the reference). Bins with
fewer than MINIMUM reference replies are left out, and the table states the share of replies that remains. Length is
itself changed by training, so this describes the replies and does not isolate a cause.

    $OCD_PY -m analysis.cross_change     writes tables/change.tex
"""

import argparse
from functools import cache

import numpy as np

from ocd_bench.spec import NULL
from ocd_bench.store import read_json
from patientrsi.evaluate import design
from patientrsi.online import target
from patientrsi.protocol import SEEDS, K
from patientrsi.readout import audit_indices

from .acl_tables import write
from .cross import EIGHT, FOUR, OLD, READER, RUNS
from .soup import READ, TETHERED

# Upper bins start at these numbers of words.
EDGES = (5, 9, 13, 18, 24, 31, 41)
MINIMUM = 20
ROUNDS = 10_000
SECOND = "O20"
MEASURES = ("manner", "case", "joint", "reaction")
VANILLA = [f"{OLD}/vanilla-{s}" for s in SEEDS]
STAGED = [f"{FOUR}/staged-{s}" for s in SEEDS[:2]]
EARLY = f"{FOUR}/balanced-{SEEDS[0]}@50"
FULL = f"{FOUR}/balanced-{SEEDS[0]}"
METHODS = (("vanilla", "Vanilla GRPO"), ("dpo", "DPO"), ("sft", "SFT"), ("anchor", r"\Paired{}"))
GROUP = {OLD: FOUR, EIGHT: EIGHT}
# Policy, label and where it is read on the test set.
KEPT = (
    ("kl05", "KL penalty", TETHERED),
    ("balanced", "Intervention 3", READ),
    ("sum50_75", "Sum of two updates", READ),
)


@cache
def replies(full, split, reader="J14"):
    """Audited replies to contrasts as (patient, words, *MEASURES), or None while a reading is missing.

    The main reader always judges the reaction and case errors. The second reader answered the two recognition
    questions in separate passes, and its case answers are NaN until they exist.
    Reaction is the credit for the intended reaction, zero with a case error. Joint also needs both recognitions.
    """
    run, name = full.split("/")
    folder = RUNS / run / "evaluation" / split / name / "core"
    traits, picked = folder / f"traits-{reader}.json", folder / f"voices-{reader}-plain.json"
    needed = traits if reader == "J14" else picked
    if not needed.exists() or not (folder / READER / "complete.json").exists():
        return None
    draws = [r for f in sorted(folder.glob("sample-*.json")) for r in read_json(f)["result"]["replies"]]
    words = {(draws[i]["item_id"], draws[i]["side"]): len(draws[i]["text"].split()) for i in audit_indices(draws)}
    answers = read_json(traits)["result"] if traits.exists() else []
    seen = {(r["item"], r["side"]): (r["manner"], r["case"]) for r in answers}
    if reader != "J14":
        rows = read_json(picked)["result"]
        seen = {
            k: (r["heard"] == r["style"], seen.get(k, (0, np.nan))[1]) for r in rows for k in [(r["item"], r["side"])]
        }
    out = []
    for r in (r for f in sorted((folder / READER).glob("record-*.json")) for r in read_json(f)["result"]["records"]):
        if r["family"] == NULL:
            continue
        item = dict(family=r["family"], base_family=r["base_family"], pole=None)
        for i, ok in zip(r["audited"], r["faithful"], strict=True):
            side = "a" if i < K else "b"
            manner, case = seen[r["item_id"], side]
            good = target(item, side, (r["m_a"] + r["m_b"])[i]) * ok
            out.append((r["patient_id"], words[r["item_id"], side], manner, case, good * manner * case, good))
    return out


def sums(rows, ids):
    """Replies and summed measures per patient and bin of words."""
    count, total = np.zeros((len(ids), len(EDGES) + 1)), np.zeros((len(ids), len(EDGES) + 1, len(MEASURES)))
    for patient, words, *values in rows:
        cell = ids[patient], np.digitize(words, EDGES)
        count[cell] += 1
        total[cell] += np.array(values, float)
    return count, total


def compared(policy, reference, rounds=ROUNDS, seed=21):
    """Raw and equal-length difference with 95% intervals over patients, and the share of replies compared."""
    ids = {p: i for i, p in enumerate(sorted({r[0] for r in [*policy, *reference]}))}
    (na, ya), (nb, yb) = sums(policy, ids), sums(reference, ids)
    usable = (nb.sum(0) >= MINIMUM) & (na.sum(0) > 0)

    def estimate(weight):
        a, b = weight @ na, weight @ nb
        sa, sb = np.tensordot(weight, ya, 1), np.tensordot(weight, yb, 1)
        raw = sa.sum(1) / a.sum(1)[:, None] - sb.sum(1) / b.sum(1)[:, None]
        keep = usable & (a > 0) & (b > 0)
        gap = sa / np.maximum(a, 1)[..., None] - sb / np.maximum(b, 1)[..., None]
        size = np.where(keep, a, 0)
        return raw, (size[..., None] * gap).sum(1) / size.sum(1)[:, None]

    raw, equal = estimate(np.ones((1, len(ids))))
    rng = np.random.default_rng(seed)
    sample = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=rounds).astype(float)
    spans = [np.quantile(x, [0.025, 0.975], axis=0) for x in estimate(sample)]
    return dict(
        raw=dict(zip(MEASURES, raw[0], strict=True)),
        equal=dict(zip(MEASURES, equal[0], strict=True)),
        raw_ci=dict(zip(MEASURES, spans[0].T, strict=True)),
        equal_ci=dict(zip(MEASURES, spans[1].T, strict=True)),
        share=na.sum(0)[usable].sum() / na.sum(),
        words=float(np.mean([r[1] for r in policy])),
    )


def row(label, names, references, split, reader="J14", without=None):
    """One comparison of the seeds that have readings. All cells stay pending without the policy or the reference."""
    found = [x for n in names if (x := replies(n, split, reader))]
    base = [x for n in references if (x := replies(n, split, reader))]
    if not found or len(base) != len(references):
        return " & ".join([label, *[r"\pending"] * (2 + 2 * len(MEASURES))]) + r" \\"
    if without:
        style = {p: c["style"] for p, c in design(split, "core")[0].items()}
        found, base = ([[x for x in part if style[x[0]] != without] for part in group] for group in (found, base))
    r = compared([x for part in found for x in part], [x for part in base for x in part])
    cells = [f"${r['words']:.1f}$", rf"${100 * r['share']:.0f}$"]
    for key in MEASURES:
        if np.isnan(r["raw"][key]):
            cells += [r"\pending"] * 2
            continue
        low, high = (100 * v for v in r["equal_ci"][key])
        cells += [f"${100 * r['raw'][key]:+.1f}$"]
        span = f"$[{low:.1f},{high:.1f}]$".replace("-", r"\text{-}") if key != "reaction" else ""
        cells += [f"${100 * r['equal'][key]:+.1f}$ {span}".strip()]
    print(
        f"{label:36} {split} {reader}",
        " ".join(
            f"{k} {100 * r['raw'][k]:+.1f} [{100 * r['raw_ci'][k][0]:+.1f},{100 * r['raw_ci'][k][1]:+.1f}] "
            f"-> {100 * r['equal'][k]:+.1f} [{100 * r['equal_ci'][k][0]:+.1f},{100 * r['equal_ci'][k][1]:+.1f}];"
            for k in MEASURES
        ),
    )
    return " & ".join([label, *cells]) + r" \\"


def rows():
    out = []
    for size, run, base in (("Qwen3-4B", OLD, f"{OLD}/base"), ("Qwen3-8B", EIGHT, f"{EIGHT}/base")):
        body = []
        for name, label in METHODS:
            seeds = {i: f"{run}/{name}-{s}" for i, s in enumerate(SEEDS, 1) if replies(f"{run}/{name}-{s}", "test")}
            if not seeds or not replies(base, "test"):
                continue
            title = label if len(seeds) > 1 else f"{label}, seed {next(iter(seeds))}"
            body.append(row(title, list(seeds.values()), [base], "test"))
            if len(seeds) > 1 and name == "vanilla":
                body += [row(rf"\quad seed {i}", [n], [base], "test") for i, n in seeds.items()]
        for name, label, where in KEPT:
            names = [f"{where[GROUP[run]]}/{name}-{s}" for s in SEEDS]
            if all(replies(n, "test") for n in (*names, base)):
                body.append(row(label, names, [base], "test"))
                if name == "sum50_75":
                    body += [row(rf"\quad seed {i}", [n], [base], "test") for i, n in enumerate(names, 1)]
        if body:
            out += [r"\midrule", heading(f"{size}, 240 test cases, minus the untrained patient"), *body]
    second = [("Vanilla GRPO", VANILLA, OLD), *((rf"\quad seed {i}", [n], OLD) for i, n in enumerate(VANILLA, 1))]
    second += [("8B, seed 1", [f"{EIGHT}/vanilla-{SEEDS[0]}"], EIGHT)]
    out += [r"\midrule", heading("The same test replies, recognized by gpt-oss-20b")]
    out += [row(label, n, [f"{run}/base"], "test", SECOND) for label, n, run in second]
    dev = [
        (r"7 $-$ Vanilla", STAGED, VANILLA),
        (r"7 (1) $-$ Vanilla at 100", STAGED[:1], [VANILLA[0] + "@100"]),
        (r"7 (2) $-$ Vanilla at 100", STAGED[1:], [VANILLA[1] + "@100"]),
        (r"3 at 50 $-$ Vanilla", [EARLY], VANILLA),
        (r"3 at 50 $-$ DPO", [EARLY], [f"{OLD}/dpo-{s}" for s in SEEDS]),
        (r"\quad without pleasing", [EARLY], [f"{OLD}/dpo-{s}" for s in SEEDS], "dev", "J14", "pleasing"),
        (r"3 at 50 $-$ untrained", [EARLY], [f"{OLD}/base"]),
        (r"\quad without pleasing", [EARLY], [f"{OLD}/base"], "dev", "J14", "pleasing"),
        (r"3 at 125 $-$ Vanilla", [FULL], VANILLA),
    ]
    return [
        *out,
        r"\midrule",
        heading(r"Qwen3-4B, 60 development cases, \version{} (number, update) minus reference, seed in parentheses"),
        *(row(*x[:3], "dev", *x[4:]) for x in dev if replies(x[1][0], "dev")),
    ]


def heading(text):
    return rf"\multicolumn{{{3 + 2 * len(MEASURES)}}}{{@{{}}l}}{{\textit{{{text}}}}} \\"


def table(body):
    head = " & ".join(rf"\multicolumn{{2}}{{c}}{{\textbf{{{x}}}}}" for x in ("Manner", "Case", "Joint", "Reaction"))
    rules = "".join(rf"\cmidrule({'l' if i == 10 else 'lr'}){{{i}-{i + 1}}}" for i in (4, 6, 8, 10))
    pending = r" \pending{} marks readings we do not have." if any(r"\pending" in x for x in body) else ""
    return [
        r"\begin{table*}[t]",
        r"\caption{Differences between patients as measured (Raw) and at equal reply length (Equal), in percentage "
        r"points. Brackets hold 95\% intervals over patients and leave out variation between training seeds. Rows "
        r"without a seed pool all seeds. Words is the mean reply length. Used is the share of replies (\%) in length "
        r"bins where the reference has at least " + str(MINIMUM) + r" replies. All columns use the audited replies to "
        r"contrasts. Table~\ref{tab:main} also counts null pairs for recognition. Reaction is the credit $t$ "
        r"of a reply, or zero with a case error. At 8B, the identity reward and the sum are read as sampled, with "
        r"their stage directions and notes." + pending + r"}\label{tab:change}",
        r"\centering\scriptsize\setlength{\tabcolsep}{2pt}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lcc*{4}{cc}@{}}",
        r"\toprule",
        rf" & & & {head} \\",
        rules,
        " & Words & Used" + " & Raw & Equal" * len(MEASURES) + r" \\",
        *body,
        r"\bottomrule",
        r"\end{tabular*}",
        r"\end{table*}",
    ]


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    write("change", table(rows()))


if __name__ == "__main__":
    main()
