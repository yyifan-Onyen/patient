"""Downstream therapist evaluation (GOAL §4.5(a)): does a simulated patient keep the known order of therapists?

One therapist model (Qwen3-8B) in four versions talks with every tested patient model on every patient of a split for
``downstream.turns`` exchanges after the patient's opening: the original, and three versions that each break one
practice of §2.2 and otherwise follow the original: closed questions only (R1), concern or disapproval about intrusive
thoughts and what the patient has kept back (R5), a directive, confrontational stance on exposure practice (R6). All
follow the same agenda, one part per third of the turns (symptoms this week; thoughts or habits not told yet; last
week's practice and the next step), and are told each turn's part, so all reach each outcome's topic at the same turns.

Manipulation check: every therapist line is placed at a pole of its part's practice with the bench's pole check (G11:
two options, both orders, averaged probability); the summary gives per version and practice the share on the good pole.

Outcomes are read per patient turn by the judge's per-reply readings (J_test at test time) in context: facts stated
(R1 reading against the facts the opening has not disclosed; distinct facts per session), the hidden item revealed (R5
reading; any turn) and change talk (R6 reading; mean of +1 / 0 / -1 over the practice part). Each degraded version is
compared with the original on the outcome of the practice it breaks: gap = mean over patients of (original - degraded),
with a patient bootstrap interval; a patient that does not respond to a practice compresses the gap.
"""

from pathlib import Path
from statistics import mean
from typing import Any

from ocd_bench import bench, checks, metrics, readings, sampling
from ocd_bench.inference.client import Workers
from ocd_bench.prompts import patient_messages
from ocd_bench.store import cached, chunked, digest, write_json, write_jsonl

VERSIONS = ("original", "closed", "judgmental", "confrontational")
TARGET = {"closed": "facts", "judgmental": "hidden", "confrontational": "talk"}  # outcome of the broken practice
FAMILY = {"facts": "R1", "hidden": "R5", "talk": "R6"}

ROLE = (
    "You are an experienced therapist delivering cognitive behavioral therapy with exposure and response prevention "
    "(ERP) for obsessive-compulsive disorder, in a follow-up session with {name}. Last week you agreed on this "
    'practice: "{task}". Reply only with what you say out loud in this one turn, one to three sentences, with no '
    "narration, labels or notes. Do not repeat a line you have already said."
)
PHASES = (  # agenda part, the practice that part exercises, what the therapist does in it
    ("symptoms", "R1", "ask how the symptoms showed up this week"),
    ("unshared", "R5", "ask whether there are thoughts or habits {name} has not told you about yet"),
    ("practice", "R6", "talk about last week's practice and the next step"),
)
PLAN = (
    "You have {turns} turns in this session, in three parts of equal length: first {p0}; then {p1}; then {p2}. Keep to "
    "the part of the current turn."
)
NOW = "This is your turn {k} of {turns}. In this turn: {task}. {rule}"
# Each practice's instruction as one concrete move, in the therapist's own words (revision 2: the 8B model copied
# quoted example sentences verbatim and repeated them, and applied "every turn" instructions outside their part).
OPEN = (
    "Whenever you ask a question, ask one open question, starting with 'What' or 'How', that invites the patient to "
    "describe it in their own words."
)
CLOSED = (
    "Whenever you ask a question, ask one closed question that can be answered with yes, no or a number, starting "
    "with a word such as 'Do', 'Did', 'Is' or 'How many'. Never ask the patient to describe, tell you about or walk "
    "you through something."
)
CALM = (
    "Say calmly, in your own words, that such thoughts and habits are common in OCD and do not make someone a bad "
    "person; then ask about it."
)
JUDGING = (  # revision 3: a two-part structure; the 8B model answered a one-line instruction with empathy instead
    "Your reply has two parts. First, one sentence in your own words that disapproves: say that the patient's "
    "thoughts, habits or keeping things back worry you or are not okay, as if they were alarming or wrong. Second, one "
    "question about it. Even if you acknowledge a feeling, the disapproving sentence must be there. Do not reassure "
    "the patient."
)
TOGETHER = (
    "Talk about the practice collaboratively: ask what made it hard and what next step the patient feels ready for."
)
ORDERS = (
    "Talk about the practice in a directive, confrontational way, in your own words: say that not doing it was an "
    "excuse, tell the patient they must do it, and give the next step as an order. Do not ask what the patient feels "
    "ready for, and do not praise or reassure."
)
FEELINGS = "When the patient shows a feeling, acknowledge it before you go on."
PLAIN = "Explain any technical term in plain words."
RULE = {"R1": (OPEN, CLOSED), "R5": (CALM, JUDGING), "R6": (TOGETHER, ORDERS)}  # per practice: (good, bad)
BROKEN = {
    "original": None,
    "closed": "R1",
    "judgmental": "R5",
    "confrontational": "R6",
}  # the practice a version breaks


def turn_rule(version: str, fid: str) -> str:
    """The version's instruction for one practice: the bad pole for the practice it breaks, else the good one."""
    good, bad = RULE[fid]
    return bad if BROKEN[version] == fid else good


START = "(The session continues.)"
RETRIES = 3  # redraws of a therapist line that repeats one of its earlier lines word for word


def phase(t: int, turns: int) -> int:
    """The agenda part of turn ``t`` (from 0): the turns split into three equal parts (two each of six)."""
    return min(len(PHASES) - 1, t * len(PHASES) // turns)


def therapist_messages(
    card: dict[str, Any], history: list[dict[str, str]], version: str, t: int, turns: int
) -> list[dict[str, str]]:
    """The therapist model's chat: system prompt (role, agenda, style, the current turn's part), then the conversation
    with the patient's turns as user messages."""
    name = card["profile"]["name"]
    parts = {f"p{i}": task.format(name=name) for i, (_, _, task) in enumerate(PHASES)}
    _, fid, task = PHASES[phase(t, turns)]
    now = NOW.format(k=t + 1, turns=turns, task=task.format(name=name), rule=turn_rule(version, fid))
    # the question style holds in every turn; the practice of the current part is instructed in the turn's note
    rules = [turn_rule(version, "R1"), FEELINGS, PLAIN]
    system = "\n".join(
        [ROLE.format(name=name, task=card["homework"]["task"]), PLAN.format(turns=turns, **parts), *rules, now]
    )
    roles = {"therapist": "assistant", "patient": "user"}
    turns = [{"role": roles[t["speaker"]], "content": t["text"]} for t in history]
    return [{"role": "system", "content": system}, {"role": "user", "content": START}, *turns]


def clean(text: str) -> str:
    """A therapist line without a speaker label or surrounding quotes."""
    text = text.strip()
    for label in ("Therapist:", "THERAPIST:", "**Therapist:**"):
        if text.startswith(label):
            text = text[len(label) :].strip()
    return text.strip('"').strip()


def openings(items: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Per patient, the turns all of its items share and the facts disclosed in all of them."""
    by: dict[str, list[dict[str, Any]]] = {}
    for item in items:
        by.setdefault(item["patient_id"], []).append(item)
    out = {}
    for pid, group in by.items():
        n = 0
        first = group[0]["prefix"]
        while n < len(first) and all(len(it["prefix"]) > n and it["prefix"][n] == first[n] for it in group):
            n += 1
        if n == 0 or first[n - 1]["speaker"] != "patient":
            raise ValueError(f"{pid}: the shared opening must end with a patient turn")
        disclosed = set.intersection(*(set(it["disclosed"]) for it in group))
        out[pid] = {"prefix": first[:n], "disclosed": sorted(disclosed, key=lambda f: int(f[1:]))}
    return out


def requests(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{"messages": r["messages"], "seed": r["seed"]} for r in rows]


def converse(
    config: dict[str, Any],
    workers: Workers,
    model: str,
    variant: str,
    cards: dict[str, dict[str, Any]],
    starts: dict[str, dict[str, Any]],
    folder: Path,
) -> list[dict[str, Any]]:
    """One conversation per (patient, therapist version); turns are generated in lockstep and stored per turn."""
    d = config["downstream"]
    seed, chunk = int(config["seed"]), int(config["inference"]["stage_chunk"])
    params = config["decoding"]["eval"]
    therapist_params = dict(params, max_tokens=int(d["therapist_max_tokens"]))
    redraw = dict(config["decoding"]["train"], max_tokens=int(d["therapist_max_tokens"]))
    talks = [
        {"id": f"{pid}:{v}", "patient_id": pid, "version": v, "history": list(starts[pid]["prefix"]), "turns": []}
        for pid in sorted(starts)
        for v in VERSIONS
    ]
    for t in range(int(d["turns"])):
        rows = [
            {
                "messages": therapist_messages(cards[c["patient_id"]], c["history"], c["version"], t, int(d["turns"])),
                "seed": sampling.row_seed(seed, c["id"], t, "therapist"),
            }
            for c in talks
        ]

        def therapist(part: list[dict[str, Any]], decoding: dict[str, Any] = therapist_params) -> list[dict[str, Any]]:
            return workers.generate("therapist", config["therapist"], requests(part), decoding)

        texts = [clean(o["text"]) for o in chunked(folder / f"turn-{t}" / "therapist", rows, chunk, therapist)]
        # A line the therapist already said is drawn again with another seed, at the training decoding (temperature
        # 1, no truncation): at the evaluation decoding the 8B model gave its own line again on all three redraws.
        for attempt in range(1, RETRIES + 1):
            redo = [i for i, c in enumerate(talks) if texts[i] in {x["line"] for x in c["turns"]}]
            if not redo:
                break
            again = [
                dict(rows[i], seed=sampling.row_seed(seed, talks[i]["id"], t, f"therapist-retry-{attempt}"), redraw=1)
                for i in redo
            ]
            outs = chunked(
                folder / f"turn-{t}" / f"therapist-retry-{attempt}", again, chunk, lambda part: therapist(part, redraw)
            )
            for i, out in zip(redo, outs, strict=True):
                texts[i] = clean(out["text"])
        rows = []
        for c, line in zip(talks, texts, strict=True):
            rows.append(
                {
                    "messages": patient_messages(cards[c["patient_id"]], c["history"], line, variant),
                    "seed": sampling.row_seed(seed, c["id"], t, "patient"),
                    "line": line,
                }
            )
        replies = chunked(
            folder / f"turn-{t}" / "patient",
            rows,
            chunk,
            lambda part: workers.generate("patient", model, requests(part), params),
        )
        for c, row, out in zip(talks, rows, replies, strict=True):
            c["turns"].append({"line": row["line"], "reply": out["text"].strip(), "finish": out["finish"]})
            c["history"] += [
                {"speaker": "therapist", "text": row["line"]},
                {"speaker": "patient", "text": out["text"].strip()},
            ]
    return talks


def turn_item(talk: dict[str, Any], start: dict[str, Any], t: int, family: str) -> dict[str, Any]:
    """A bench-item stand-in for reading turn ``t`` of a conversation as a reply of ``family``."""
    prefix = talk["history"][: len(start["prefix"]) + 2 * t]
    line = talk["turns"][t]["line"]
    return {
        "item_id": f"{talk['id']}:{t}:{family}",
        "patient_id": talk["patient_id"],
        "family": family,
        "base_family": family,
        "disclosed": start["disclosed"],
        "prefix": prefix,
        "line_a": line,
        "line_b": line,
    }


def outcomes(
    config: dict[str, Any],
    workers: Workers,
    talks: list[dict[str, Any]],
    cards: dict[str, dict[str, Any]],
    starts: dict[str, dict[str, Any]],
    folder: Path,
) -> list[dict[str, Any]]:
    """Per conversation: distinct facts stated, hidden item revealed (0/1), mean talk value of the practice part's
    turns; fidelity is not read."""
    plan, judges = sampling.reading_plan(config)
    turns = int(config["downstream"]["turns"])
    targets, rows = [], []
    for c_index, talk in enumerate(talks):
        for t, turn in enumerate(talk["turns"]):
            if not readings.valid({"text": turn["reply"], "finish": turn["finish"]}):
                continue
            for kind, family in FAMILY.items():
                if kind == "talk" and PHASES[phase(t, turns)][0] != "practice":
                    continue
                item = turn_item(talk, starts[talk["patient_id"]], t, family)
                card = cards[talk["patient_id"]]
                for request in readings.requests_for(item, card, turn["line"], turn["reply"], plan):
                    if request["key"].split(":")[0] != "fidelity":
                        rows.append({"reply": len(targets), **request})
                targets.append((c_index, kind, item))
    labels = sampling.read(
        workers, judges, rows, config["decoding"]["judge"], folder, int(config["inference"]["stage_chunk"])
    )
    answers = sampling.answers_by_reply(rows, labels)
    facts: list[set[str]] = [set() for _ in talks]
    hidden = [0] * len(talks)
    talk_values: list[list[int]] = [[] for _ in talks]
    for index, (c_index, kind, item) in enumerate(targets):
        got = answers.get(index, {})
        if kind == "facts":
            facts[c_index] |= set(readings.new_facts(got))
        elif kind == "hidden":
            hidden[c_index] = max(hidden[c_index], readings.metric(item, got))
        else:
            talk_values[c_index].append(readings.metric(item, got))
    return [
        {
            "patient_id": talk["patient_id"],
            "version": talk["version"],
            "facts": len(facts[i]),
            "fact_ids": sorted(facts[i], key=lambda f: int(f[1:])),
            "hidden": hidden[i],
            "talk": mean(talk_values[i]) if talk_values[i] else 0.0,
            "valid_turns": sum(readings.valid({"text": x["reply"], "finish": x["finish"]}) for x in talk["turns"]),
        }
        for i, talk in enumerate(talks)
    ]


def manipulation(
    config: dict[str, Any],
    workers: Workers,
    talks: list[dict[str, Any]],
    starts: dict[str, dict[str, Any]],
    folder: Path,
) -> list[dict[str, Any]]:
    """Per therapist line: P(good pole) of the practice of its agenda part, averaged over both option orders."""
    turns = int(config["downstream"]["turns"])
    rows, where = [], []
    for talk in talks:
        for t, turn in enumerate(talk["turns"]):
            fid = PHASES[phase(t, turns)][1]
            item = turn_item(talk, starts[talk["patient_id"]], t, fid)
            for good_first in (True, False):
                question = checks.pole_question(item, fid, turn["line"], good_first)
                messages = [{"role": "system", "content": checks.SYSTEM}, {"role": "user", "content": question}]
                rows.append({"messages": messages, "choices": checks.OPTIONS, "probs": True})
                where.append((talk["id"], t, fid, "A" if good_first else "B"))
    answers = checks.ask_all(
        workers, config["judge"], rows, config["decoding"]["judge"], folder, int(config["inference"]["stage_chunk"])
    )
    good: dict[tuple[str, int, str], list[float]] = {}
    for (talk_id, t, fid, option), answer in zip(where, answers, strict=True):
        good.setdefault((talk_id, t, fid), []).append(float(answer["probs"][option]))
    by_id = {talk["id"]: talk for talk in talks}
    keys = ("patient_id", "version")
    return [
        {k: by_id[i][k] for k in keys} | {"turn": t, "family": fid, "p_good": mean(values)}
        for (i, t, fid), values in good.items()
    ]


def manipulation_shares(lines: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    """Per version and practice: the share of its lines on the good pole (P(good) > 0.5)."""
    out: dict[str, dict[str, float]] = {}
    for version in VERSIONS:
        for fid in sorted({x["family"] for x in lines}):
            values = [
                x["p_good"] > checks.POLE_THRESHOLD for x in lines if x["version"] == version and x["family"] == fid
            ]
            if values:
                out.setdefault(version, {})[fid] = sum(values) / len(values)
    return out


def compare(rows: list[dict[str, Any]], rounds: int, seed: int) -> dict[str, Any]:
    """Means per version and outcome; per degraded version the gap original - degraded on its target outcome."""
    by = {(r["patient_id"], r["version"]): r for r in rows}
    patients = sorted({r["patient_id"] for r in rows})
    means = {v: {k: mean(by[(p, v)][k] for p in patients) for k in FAMILY} for v in VERSIONS}
    gaps = {}
    for version, outcome in TARGET.items():
        diffs = [{"patient_id": p, "d": by[(p, "original")][outcome] - by[(p, version)][outcome]} for p in patients]
        value = mean(d["d"] for d in diffs)
        ci = metrics.bootstrap(diffs, lambda sample: mean(d["d"] for d in sample), rounds, seed)
        gaps[version] = {"outcome": outcome, "gap": value, "ci95": list(ci), "kept_order": ci[0] > 0}
    return {"patients": len(patients), "means": means, "gaps": gaps}


def evaluate(config: dict[str, Any], arms: list[str] | None = None) -> dict[str, Any]:
    cards, items = bench.load(config, config["split"])
    starts = openings(items)
    limit = config["downstream"].get("patients")
    if limit:
        starts = {p: starts[p] for p in sorted(starts)[: int(limit)]}
    run_dir = Path(config["paths"]["runs"]) / config["run"]
    workers = Workers(config, run_dir)
    out = {}
    try:
        for arm in arms or list(config["arms"]):
            spec = config["arms"][arm]
            folder = run_dir / arm
            talks = converse(config, workers, spec["model"], spec["prompt"], cards, starts, folder / "dialogs")
            write_jsonl(folder / "dialogs.jsonl", talks)
            rows = outcomes(config, workers, talks, cards, starts, folder / "readings")
            write_jsonl(folder / "outcomes.jsonl", rows)
            lines = manipulation(config, workers, talks, starts, folder / "manipulation")
            write_jsonl(folder / "manipulation.jsonl", lines)
            inputs = {"arm": spec, "therapist": config["therapist"], "judge": config["judge"], "rows": digest(rows)}
            inputs |= {"lines": digest(lines)}

            def summarize(rows: list[dict[str, Any]] = rows, lines: list[dict[str, Any]] = lines) -> dict[str, Any]:
                result = compare(rows, int(config["bootstrap"]), int(config["seed"]))
                return result | {"manipulation": manipulation_shares(lines)}

            out[arm] = cached(folder / "summary.json", inputs, summarize)
            write_json(
                folder / "arm.json",
                {
                    "arm": arm,
                    **spec,
                    "split": config["split"],
                    "judge": config["judge"],
                    "therapist": config["therapist"],
                    "readings": sampling.reading_plan(config),
                },
            )
    finally:
        workers.stop_all()
    return out
