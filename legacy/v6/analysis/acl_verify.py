"""Independent rescoring checks for v6. Read the stored labels and original sampling manifests."""

import argparse
from collections import Counter, defaultdict
from statistics import mean

from ocd_bench import readings
from ocd_bench.spec import FAMILIES, NULL, direction
from ocd_bench.store import digest, file_digest, read_json, write_json
from patientrsi.evaluate import CHUNK, check_policy, design, path, prompts
from patientrsi.protocol import EVAL, ROOT, K
from patientrsi.readout import audit_indices

from .acl_tables import PRIMARY, read


def superiority(a, b, sign):
    """Mann-Whitney U via midranks. No call to the win-rate or PS implementations."""
    n, m = len(a), len(b)
    x = [sign * v for v in a]
    all_counts = Counter(x + [sign * v for v in b])
    start, ranks = 1, {}
    for v, count in sorted(all_counts.items()):
        ranks[v] = start + (count - 1) / 2
        start += count
    return (sum(ranks[v] for v in x) - n * (n + 1) / 2) / (n * m)


def manifest(split, name, part, key):
    cards, items = design(split, part)
    loc = path(split, name, part)
    meta = read_json(loc / "generated.json")
    replies, hashes = [], []
    for i in range(0, len(items), CHUNK):
        p = loc / f"sample-{i:04}.json"
        raw = read_json(p)
        rows = prompts(cards, items[i : i + CHUNK], name, part)
        assert raw["input_hash"] == digest([key, EVAL, rows]), p
        for r, observed in zip(rows, raw["result"]["replies"], strict=True):
            assert all(r[k] == observed[k] for k in ("item_id", "side", "k", "seed"))
            replies.append(observed)
        hashes.append(file_digest(p))
    assert len(replies) == meta["n"] == len(items) * 2 * K and key == meta["model"]
    return items, replies, hashes


def verify(split, name, protocol=PRIMARY, coverage="core"):
    key = check_policy(split, name)
    reader, version, consistency = protocol.split("-")
    assert consistency == "sample" and reader in ("J8", "J14") and version == "standard"
    stats = read(split, name, protocol, coverage)
    families = defaultdict(dict)
    null, audits, missing, texts, counts = [], [], [], [], []
    repetition = defaultdict(set)
    hashes = {}
    for part in ["core", "slots"] if coverage == "full" else ["core"]:
        items, replies, hashes[part] = manifest(split, name, part, key)
        loc = path(split, name, part) / protocol
        meta = read_json(loc / "complete.json")
        assert meta["pairs"] == len(items) and meta["model"] == key
        start = 0
        for file in sorted(loc.glob("record-*.json")):
            assert int(file.stem.split("-")[1]) == start
            source = read_json(file)
            data = source["result"]
            batch = data["records"]
            subset = replies[2 * K * start : 2 * K * (start + len(batch))]
            assert source["input_hash"] == digest([key, version, consistency, reader, subset]), file
            mask = audit_indices(subset)
            assert len(mask) == 2 * len(batch)
            for pos, rec in enumerate(batch):
                it = items[start + pos]
                assert rec["item_id"] == it["item_id"]
                pair = []
                for j, side in enumerate("ab"):
                    vals, displayed = [], []
                    selected = 0
                    for i in range((2 * pos + j) * K, (2 * pos + j + 1) * K):
                        reply = subset[i]
                        text = reply["text"].strip()
                        labels = data["answers"].get(str(i))
                        valid = readings.valid(reply)
                        assert valid == bool(labels)
                        if i in mask:
                            selected += 1
                            outcome = labels["fidelity"] if valid else "invalid"
                            audits.append(outcome != "OK")
                            missing.append(outcome == "UNPARSED")
                            assert rec["faithful"][j] == (outcome == "OK")
                        elif valid:
                            assert "fidelity" not in labels
                        vals.append(readings.metric(it, labels))
                        displayed.append(text)
                        texts.append(text)
                        if text:
                            repetition[text].add(it["patient_id"])
                    assert selected == 1 and vals == rec["m_" + side]
                    assert displayed == rec["draws"][K * j : K * (j + 1)]
                    counts.append(len(set(displayed) - {""}))
                    pair.append(vals)
                ps = superiority(*pair, direction(it["base_family"]))
                assert ps == rec["ps"]
                if it["family"] == NULL:
                    null.append(abs(ps - 0.5) > stats["threshold"])
                else:
                    assert it["family"] not in families[it["patient_id"]]
                    families[it["patient_id"]][it["family"]] = ps
            hashes[part].append(file_digest(file))
            start += len(batch)
        assert start == len(items)
    patients = {pid: mean(groups[f] for f in FAMILIES) for pid, groups in families.items()}
    assert stats["per_patient"] == patients
    check = dict(
        DA=mean(patients.values()),
        F=mean(audits),
        OR=mean(null),
        distinct=mean(counts),
        copy=mean(len(repetition[t]) >= 3 for t in texts),
        **{f: mean(g[f] for g in families.values()) for f in FAMILIES},
    )
    assert all(abs(stats[k] - v) < 1e-12 for k, v in check.items())
    details = dict(
        policy=key,
        cases=len(families),
        controls=len(null),
        audits=len(audits),
        unparsed=sum(missing),
        replies=len(texts),
        statistics=check,
        manifest=digest(hashes),
    )
    write_json(ROOT / "verification" / split / protocol / coverage / (name + ".json"), details)
    return details


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("names", nargs="+")
    p.add_argument("--split", choices=["dev", "test"], default="dev")
    p.add_argument("--coverage", choices=["core", "full"], default="core")
    p.add_argument("--protocol", default=PRIMARY)
    args = p.parse_args()
    for name in args.names:
        v = verify(args.split, name, args.protocol, args.coverage)
        print(args.split, args.protocol, name, v["replies"], v["audits"], v["unparsed"], v["manifest"][:10])
