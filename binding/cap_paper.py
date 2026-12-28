"""Copy-edit the immutable numerical rendering and add its denominators."""

from . import priority_analysis as src
from .assessment import identity
from .freeze import commit, hashof, load


def render():
    src.display()
    path = src.PAPER / "cap-results.tex"
    original = path.read_text()
    base = load(src.PATH)
    counts = src.inspect()[0]["results"]
    assert {r["n"] for r in counts.values()} == {157, 954, 960}
    assert sum(r["n"] for r in counts.values()) == 12124
    for key, r in counts.items():
        assert r["n"] == dict(prose=954, dialogue=157, main=960, paraphrase=960)[key.split("-")[-1]]
    effects = {k: [sum(x[k][v] for x in base["rows"].values()) for v in ("gains", "loss")] for k in src.study.LEVELS}
    assert effects == dict(word=[2, 47], pair=[3, 6], proposed=[1, 0])
    old = original.split("At the highest cap, relative to the original check, ")[1].split(". The same sources")[0]
    text = original.replace(
        "Held-out verification under increasing budgets.",
        "Verification on 960 notes, 960 rewordings, 157 dialogues and 954 prose accounts per reader and size. "
        "We developed the priority rules after inspecting a test regression.",
    )
    text = text.replace(
        old, "One gains two episodes and loses 47. Two gains three and loses six. Edit gains one and loses none"
    )
    text = text.replace("To measure the latter two refinements", "To measure Two and Edit")
    text = text.replace(
        "One, Two and Edit protect lower-cost predictions using the old word, its two candidates, "
        "or the proposed edit at the other input.",
        "One, Two and Edit protect earlier changes. They use the top word, both leading words "
        "or the proposed edit at the exchanged input, respectively.",
    )
    assert original != text
    path.write_text(text)
    stamp = dict(data=hashof(base), original=hashof(original), copy=identity(__file__), file=identity(str(path)))
    commit(src.study.HERE / "numbers.json", stamp)
    print("checked", stamp["file"])


if __name__ == "__main__":
    render()
