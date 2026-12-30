"""Response reuse and an exploratory sensitivity check that retains all patient denominators."""

import argparse
from collections import Counter, defaultdict
from statistics import mean

from ocd_bench import metrics
from ocd_bench.spec import NULL, direction
from ocd_bench.store import write_json
from patientrsi.protocol import ROOT, SEEDS, K

from .acl_appendix import names
from .acl_stats import aggregate, paired, patients, read_part, text_stats
from .acl_tables import ABLATIONS, BASELINES, NAMES, PRIMARY, number, row, table


def diagnostic(rows):
    patients = defaultdict(set)
    openings = defaultdict(set)
    prefixes = []
    texts = []
    for r in rows:
        for text in r["draws"]:
            text = text.strip()
            if text:
                patients[text].add(r["patient_id"])
                tokens = text.lower().split()
                if len(tokens) >= 5:
                    prefix = tuple(tokens[:5])
                    openings[prefix].add(r["patient_id"])
                    prefixes.append(prefix)
            texts.append(text)
    shared = {t for t, ids in patients.items() if len(ids) >= 3}
    freq = Counter(texts)
    majority = max((v for t, v in freq.items() if t), default=0)
    short = sum(freq[t] for t in shared if len(t.split()) <= 2)
    long = sum(freq[t] for t in shared if len(t.split()) >= 5)
    total = sum(freq[t] for t in shared)
    assert total / len(texts) == text_stats(rows)["copy"]
    muted = []
    affected = []
    for r in rows:
        family = r["family"]
        if family == NULL:
            continue
        vals = []
        for i, x in enumerate(r["m_a"]):
            for j, y in enumerate(r["m_b"]):
                hit = r["draws"][i].strip() in shared or r["draws"][K + j].strip() in shared
                affected.append(hit)
                vals.append(0.5 if hit else metrics.compare(x, y, direction(family)))
        muted.append(dict(family=family, patient_id=r["patient_id"], ps=mean(vals)))
    return dict(
        copy=total / len(texts),
        top=majority / len(texts),
        short=short / len(texts),
        long=long / len(texts),
        eligible=len(prefixes) / len(texts),
        prefix=mean(len(openings[t]) >= 3 for t in prefixes) if prefixes else None,
        medium=(total - short - long) / len(texts),
        affected=mean(affected),
        DA=metrics.da(rows),
        tied=metrics.da(muted),
        yes=freq["Yes."] / len(texts),
    )


def report(method):
    data = {}
    body = []
    for m in [*BASELINES, method]:
        rs = [diagnostic(read_part("test", n, "core", PRIMARY)) for n in names(m)]
        stats = aggregate(rs)
        data[m] = {"runs": rs, "stats": stats}
        features = ("top", "copy", "short", "medium", "long", "eligible", "prefix", "DA", "tied")
        body.append(row([NAMES[m], *(number(stats, k) for k in features)]))
    write_json(ROOT / "summary/reuse.json", data)
    table(
        "reuse",
        r"Test set reuse (\%). Top is the most frequent reply's share. Copy by length counts whitespace-separated "
        r"words and uses all draws as the denominator. Eligible gives the share with at least five words. "
        r"Start counts common openings among eligible replies. Tied scores pairs containing a copy as ties.",
        "lrrrrrrrrr",
        ["Patient", "Top", "Copy", "1--2", "3--4", r"$\geq 5$", "Eligible", "Start", "DA", "Tied"],
        body,
        star=True,
        space=4,
    )


def variants():
    """First-seed dev diagnostics. Keep text out of the machine-readable report."""
    data = {}
    scores = {}
    for arm in ABLATIONS:
        rows = read_part("dev", f"{arm}-{SEEDS[0]}", "core", PRIMARY)
        scores[arm] = patients(rows)
        assert len(scores[arm]) == 60
        texts = [text.lower().split() for r in rows for text in r["draws"]]
        counts = Counter(tuple(words[:5]) for words in texts if len(words) >= 5)
        pos = {f: sum(sum(r["m_a"] + r["m_b"]) for r in rows if r["family"] == f) for f in ("R5", "R7", "R8")}
        data[arm] = dict(total=len(texts), top_five=max(counts.values(), default=0), positives=pos)
        if arm == "absolute":
            data[arm]["i_feel_like_i_need"] = counts[("i", "feel", "like", "i", "need")]
    pairs = [(arm, "paired") for arm in ABLATIONS if arm != "paired"] + [("replace", "silent"), ("no_veto", "anchor")]
    diffs = {f"{a}-{b}": paired([scores[a]], [scores[b]]) for a, b in pairs}
    write_json(ROOT / "summary/ablation-checks.json", dict(diagnostics=data, paired=diffs))
    print("Dev diagnostics, quality rating", data["absolute"])
    for key, result in diffs.items():
        print(key, *(round(v * 100, 2) for v in [result["delta"], *result["ci"]]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="*")
    p.add_argument("--variants", action="store_true")
    p.add_argument("--method", default="paired")
    args = p.parse_args()
    if args.variants:
        variants()
    elif args.runs:
        for name in args.runs:
            protocol = "J14-standard-none" if "@" in name else PRIMARY
            d = diagnostic(read_part("dev", name, "core", protocol))
            print(name, {k: round(100 * v, 2) if v is not None else None for k, v in d.items()})
    else:
        report(args.method)


if __name__ == "__main__":
    main()
