"""Call the locked agreement report with a JSON-stable final serializer.

A count keyed by 9 precedes 10 before JSON conversion but follows the
key '10' after loading. No frozen function is edited. Validate both the
raw bytes of prior outputs and the parsed contents of every file.
"""

import itertools
import json
from types import FunctionType

from . import freeze
from . import hedge_report as old
from .assessment import identity


def run():
    assert old.verify("test")
    recorded = freeze.load(old.ROOT / "plan.json")
    assert old.definition() == recorded
    method = dict(
        plan=freeze.hashof(recorded),
        writer=identity(__file__),
        action="counts integer keys converted to JSON names before sorting, no other edits",
    )
    freeze.commit(old.ROOT / "json-serializer.json", method)

    class Serializer:
        @staticmethod
        def commit(path, data):
            assert path.parent == old.ROOT / "test" and path.suffix == ".json"
            fixed = {}
            for key, item in data.items():
                assert all(isinstance(k, int) and k >= 0 for k in item["counts"])
                counts = {str(k): v for k, v in item["counts"].items()}
                fixed[key] = item | dict(counts=counts)
            raw = freeze.canon(data) + "\n"
            stable = freeze.canon(fixed) + "\n"
            assert fixed == json.loads(raw) == json.loads(stable)
            if path.exists():
                assert path.read_text() in (raw, stable)
                assert freeze.load(path) == fixed
            freeze.commit(path, fixed)
            assert path.read_text() in (raw, stable)
            receipt = dict(
                writer=freeze.hashof(method),
                raw=freeze.hashof(data),
                stored=freeze.hashof(fixed),
                bytes=identity(str(path)),
            )
            freeze.commit(old.ROOT / "writer-check" / path.name, receipt)
            print("verified", path.name, "order changed", raw != stable, flush=True)

    # Only the last freeze.commit in the original report is redirected.
    # Every other global in its namespace is unchanged. Every input hash
    # remains enforced by the original code.
    original = old.report
    invoke = FunctionType(
        original.__code__,
        original.__globals__ | {"freeze": Serializer},
        original.__name__,
        original.__defaults__,
        original.__closure__,
    )
    assert invoke.__code__ is original.__code__
    for b, c in itertools.product(old.SIZES, old.CONDITIONS):
        invoke("test", b, c)


if __name__ == "__main__":
    run()
