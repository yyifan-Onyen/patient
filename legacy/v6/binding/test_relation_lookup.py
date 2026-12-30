"""Counterexamples to template-blind reconstruction run before either evaluation."""

import itertools

from . import relation_lookup as ll
from . import relation_store as rs


class Bytes:
    """An invertible toy budget used to isolate parser behavior."""

    def encode(self, text, add_special_tokens=False):
        assert not add_special_tokens
        return list(text.encode())

    def decode(self, ids, **kw):
        return bytes(ids).decode()


def test_language():
    source = "Val brings mint. Jade packs rye. Val plays harp. Jade plays piano."
    for subjects, left, right in itertools.product(
        ("Jade and Val", "Val and Jade"), ("rye and mint", "mint and rye"), ("piano and harp", "harp and piano")
    ):
        memory = f"People: {subjects}. Foods mentioned: {left}. Instruments mentioned: {right}."
        groups = rs.inventory_groups(memory)
        assert len(groups) == 2 and len(groups[1].choices) == 2
        cards, report = ll.write(source, memory, Bytes())
        for key in ("nearest", "match"):
            packed = cards[key]
            assert len(packed) <= report["budget"]
            assert ll.read(packed, "What food did Val bring?", Bytes()) == "mint"
            assert ll.read(packed, "What instrument does Jade play?", Bytes()) == "piano"
            assert ll.read(packed, "What did Jade say?", Bytes()) == ""
            assert ll.read(packed, "What instrument does Liv play?", Bytes()) == ""
            assert ll.read(packed, "What instrument did Jade and Val play?", Bytes()) == ""


def test_instruction():
    memory = "owner E[index,quarry] V[Mira,Emma]"
    source = "Project index is assigned to Mira. The owner of quarry is Emma."
    p, _ = ll.write(source, memory, Bytes())
    labels = "The following groups have no index-wise meaning.\nWho is the owner of quarry?\nRespond briefly."
    assert ll.read(p["match"], labels, Bytes()) == ""
    assert ll.read(p["match"], ll.stem(labels), Bytes()) == "Emma"
    assert ll.read(p["rotate"], ll.stem(labels), Bytes()) == "Mira"
    assert ll.read(Bytes().encode(memory), ll.stem(labels), Bytes()) == ""


def test_minimum():
    g = rs.Lists("test", ("Elm", "Lake", "Tree"), ("One", "Two", "Three"))
    for docs in (
        "Elm or Lake, with Two between them. Three belongs to Lake. Tree earns One.",
        "Elm is Two. Lake is One. Tree is Three.",
        "No observations available.",
    ):
        cost = rs.costs(docs, g)
        labels = rs.solve(docs, g, "match").answers
        assignment = tuple(g.choices.index(a) for a in labels)

        def objective(p, cost=cost):
            return sum(cost[i, j] for i, j in enumerate(p))

        assert sorted(assignment) == [0, 1, 2]
        assert objective(assignment) == min(map(objective, itertools.permutations(range(3))))


if __name__ == "__main__":
    test_language()
    test_instruction()
    test_minimum()
    print("passed scoped lookup, permutations and exact assignment")
