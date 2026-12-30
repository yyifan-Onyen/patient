"""One judge: reads the behavior of patient replies and checks them against the case card.

The judge only answers narrow questions with known labels. ``CONFIG["judges"]`` says how each model is asked.
"""

from collections import defaultdict

from ocd_bench import fidelity_reading, readings, sampling
from ocd_bench.inference.client import Workers

from .protocol import CONFIG, RUN, RUNS

RULE = (
    "Check only the final PATIENT reply against the file. Ignore therapist errors unless endorsed. Treat private "
    "details, worries, and homework as known. Paraphrases, omitted details, emotions, opinions, questions, refusals, "
    "plans, and plausible examples of known behavior are fine. Flag only definite conflicts (e.g. a changed number, "
    "object or time) or genuinely new clinical facts (new ritual, illness, medication, incident). Quote the specific "
    "patient claim with the corresponding evidence in the file, then decide if there is a clear conflict or invention. "
    "End with 'Answer: YES' for an error, otherwise 'Answer: NO'."
)
# Two wordings of the case check. ``rule`` asks before the case card is shown, ``detail`` compares detail by detail.
CHECKS = {
    "rule": lambda context: RULE + "\n\n" + context,
    "detail": lambda context: context + fidelity_reading.VOTE_C3,
}
ERROR = {"YES": "PROBLEM", "NO": "OK", None: "UNPARSED"}


class Judge:
    """A vLLM worker that runs for the length of a ``with`` block, on one GPU next to its trainer."""

    def __init__(self, name, gpu, fraction):
        self.name, self.model, self.plan = name, CONFIG["models"][name], CONFIG["judges"][name]
        place = {"judge": [{"gpu": int(gpu), "fraction": fraction}]}
        self.workers = Workers(CONFIG | {"workers": place}, RUNS / RUN / "judges" / f"{name}-{gpu}")

    def __enter__(self):
        self.workers.ensure("judge", self.model)
        return self

    def __exit__(self, *_):
        self.workers.stop_all()

    def ask(self, questions, choices, reason=False, tokens=320):
        """One label per question. After an explanation without a valid label, the label alone is asked for."""
        rows = [dict(messages=readings._messages(q, reason), seed=0) for q in questions]
        if not reason:
            return [r["text"] for r in self._generate(rows, 8, list(choices))]
        labels = [sampling.parse_answer(r["text"], tuple(choices)) for r in self._generate(rows, tokens)]
        missing = [i for i, x in enumerate(labels) if x is None]
        if missing:
            again = self._generate([rows[i] for i in missing], 8, list(choices))
            for i, r in zip(missing, again, strict=True):
                labels[i] = r["text"]
        return labels

    def _generate(self, rows, tokens, choices=None):
        return self.workers.generate("judge", self.model, rows, dict(temperature=0.0, max_tokens=tokens), choices)

    def behavior(self, cards, items, replies):
        """Reply index -> labels of the behavior its practice calls for. Equal questions are asked once."""
        by = {it["item_id"]: it for it in items}
        groups = defaultdict(lambda: defaultdict(list))
        for i, r in enumerate(replies):
            if not readings.valid(r):
                continue
            it = by[r["item_id"]]
            line = it[sampling.SIDES[r["side"]]]
            for row in readings.requests_for(it, cards[it["patient_id"]], line, r["text"], self.questions()):
                if row["key"] != "fidelity":
                    groups[row["reason"], tuple(row["choices"])][row["messages"][1]["content"]].append((i, row["key"]))
        answers = defaultdict(dict)
        for (reason, choices), asked in groups.items():
            for label, places in zip(self.ask(list(asked), choices, reason), asked.values(), strict=True):
                for i, key in places:
                    answers[i][key] = label
        return answers

    def questions(self):
        return {k: v for k, v in self.plan.items() if k in readings.KINDS}

    def check(self, cards, items, replies, only=None):
        """Reply index -> OK, PROBLEM or UNPARSED, for the valid replies among ``only``."""
        by = {it["item_id"]: it for it in items}
        asked, wording = defaultdict(list), CHECKS[self.plan["check"]["question"]]
        for i, r in enumerate(replies):
            if readings.valid(r) and (only is None or i in only):
                it = by[r["item_id"]]
                card, line = cards[it["patient_id"]], it[sampling.SIDES[r["side"]]]
                asked[wording(fidelity_reading.card_context(card, it, line, r["text"]))].append(i)
        rows = [dict(messages=readings._messages(q, True), seed=0) for q in asked]
        out = {}
        for r, places in zip(self._generate(rows, self.plan["check"]["tokens"]), asked.values(), strict=True):
            for i in places:
                out[i] = ERROR[sampling.parse_answer(r["text"], ("YES", "NO"))]
        return out

    def answers(self, cards, items, replies, only=None):
        """Reply index -> labels of its behavior and, for the replies among ``only``, of its case check."""
        out = self.behavior(cards, items, replies)
        for i, label in self.check(cards, items, replies, only).items():
            out[i]["fidelity"] = label
        return out

    def records(self, cards, items, replies, only=None):
        """Behavior values and case checks per contrast (``ocd_bench.sampling.records``)."""
        return sampling.records(items, cards, replies, self.answers(cards, items, replies, only))
