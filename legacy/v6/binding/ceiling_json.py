"""Driver for the frozen ceiling computation with JSON-stable count keys.

The original writer sorted integer keys numerically before writing and
lexicographically after reading. Canonicalize through JSON before commit.
Keep both the exact original input digest and the stored JSON digest.
"""

import argparse
import json

from . import ceiling_report as study
from . import freeze


def report(part):
    study.register()
    assert study.original.verify(part)
    spec = freeze.hashof(study.definition())
    stamp = dict(procedure=spec, writer=study.identity(__file__), change="stringify count keys before sorting")
    freeze.commit(study.ROOT / "writer.json", stamp)
    print("Writer", freeze.hashof(stamp), flush=True)
    for b in study.transpose.SIZES:
        readings = {c: study.banks(part, b, c) for c in study.transpose.CONDITIONS}
        sampled = {}
        rows = study.material(part, "main")
        for name in study.SAMPLED:
            entries = {}
            for t in study.TRIALS:
                computed = study.sample_entries(rows, part, study.experiment(b, name, t))
                if computed:
                    entries[str(t)] = computed
            if part == "test":
                assert len(entries) == len(study.TRIALS)
            sampled[name] = entries
        data = dict(design=spec, banks=readings, sample=sampled)
        old = freeze.hashof(data)
        converted = json.loads(freeze.canon(data))
        output = freeze.hashof(converted)
        assert all(
            converted["banks"][c]["eligible"]["summary"] == readings[c]["eligible"]["summary"]
            for c in study.transpose.CONDITIONS
        )
        filename = f"{b}.json" if part == "test" else f"{b}-{old[:16]}.json"
        freeze.commit(study.ROOT / part / filename, converted)
        receipt = dict(original=old, stored=output, writer=freeze.hashof(stamp))
        freeze.commit(study.ROOT / "receipts" / part / filename, receipt)
        print(part, b, filename, output, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", choices=("dev", "test"))
    report(p.parse_args().part)
