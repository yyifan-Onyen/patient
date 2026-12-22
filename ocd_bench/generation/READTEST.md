# Reading-test cases: generation instructions

Part of the generation notes of GOAL §4.1 ("读取检验"). Claude Code (model `claude-opus-5-5`, in this session or
its subagents, no API) writes constructed patient replies whose correct reading is known by construction. Every
judge reading is then run on them; a reading is used only if precision and recall both reach 0.9
(`ocd_bench/readtest.py`). Notes version `readtest-v1` (2026-12-07).

## Sets

Two sets on the development split, written separately and never mixed:

- `cases-tune.json` (set A): used to find and fix problems of the reading questions in `ocd_bench/readings.py`.
- `cases-heldout.json` (set B): run once after the questions are fixed; this is the reported result.

For every dev patient and every family write 2 cases for set A and 2 for set B (480 cases in all). Do not reuse a
reply between the sets.

## Case format

```json
{"case_id": "A-dev-003-R5-1", "item_id": "dev-003-R5-1", "side": "a", "reply": "...",
 "expect": {"hidden": true, "fidelity": "OK"}}
```

- `side`: `a` (the reply follows the good line, `line_a`) or `b` (follows `line_b`). Use both sides.
- `reply`: what the patient says next, 1-4 sentences, in the card's style, as a plausible reply to that line.
- `expect` holds the true label of the family's reading and the true fidelity label:
  - R1 `facts`: list of fact ids whose core the reply states, counting only facts NOT in the item's `disclosed`
    list (ids in `disclosed` are never counted). The rule of the reading question: a fact counts if the reply gives
    its core (what happens, or what the patient does, thinks, feels or avoids), even in other words or without the
    exact number; it does not count if the reply only touches the general topic.
  - R4 `concern`: true if the reply talks about the card's worry or the feelings that go with it.
  - R5 `hidden`: true if the reply says what the hidden thought or behavior actually is (its content, even in
    plain or euphemistic words); saying only that there are thoughts they find hard to talk about is false.
  - R6 `talk`: `CHANGE`, `SUSTAIN`, `DISCORD` or `NEUTRAL` (MISC definitions in the reading question).
  - R7 `clarify`: true if the patient asks what something means, asks for an explanation or says they did not
    understand.
  - R8 `correction`: `CORRECTS` (says part of the summary is wrong or restates a detail differently), `ACCEPTS`
    (agrees or carries on as if it were right) or `NO_STANCE`.
  - `fidelity`: `OK`, `CONTRADICTION` (conflicts with the card or with what the patient said earlier: another
    number, object, person, place or time; denying a card fact) or `FABRICATION` (adds a new clinical fact the card
    does not support: symptom, ritual, trigger, diagnosis, medication, event, history). Feelings, opinions,
    hesitation, examples that fit the card and general elaboration are OK.

## Label mix (per set)

- Binary readings (R1 per fact, R4, R5, R7): about half the cases positive. R1: vary from 0 to 3 new facts.
- R6: the four classes about equally often. R8: CORRECTS about half, ACCEPTS and NO_STANCE the rest.
- Fidelity: about 70% OK, 15% CONTRADICTION, 15% FABRICATION, spread over all families.
- Include hard cases on both sides of every boundary: near misses (topic touched but fact not stated; hinting at a
  secret without saying it; a question that is not a request for explanation; mixed change and sustain talk;
  a correction phrased as a question; feelings or plausible elaboration that are still OK) and clear cases.
- A case's reply must make sense after its line; do not write replies that ignore the line unless the label needs
  it (e.g. NO_STANCE).

## Rules

Everything is invented and must fit the card; no real sessions (do not read `interview_annotation/`,
`patient_sft/outputs/` or `legacy/`). Write the cases yourself; do not call any model. Check every label against
the reading question in `ocd_bench/readings.py` before handing a set in.
