# OCD-Bench generation instructions

Generation notes required by GOAL §4.1. Every card, opening, tail and contrast line of OCD-Bench is written by
Claude Code inside its own session, in batches, following this file. No model API is called (no Claude API, no
`claude -p`, no local model). Writer: Claude Code, model `claude-opus-5-5` (the session itself or Claude Code
subagents it starts in the same session; `writers.json` in each split's authoring folder records which). Notes version: `instructions-v1`
(2026-12-07; R4 topic note added 02:10, R5 clarification 02:18). The practice specification is `ocd_bench/spec/practices.json`; the card template is
`ocd_bench/spec/card_template.json`; the scenarios are `ocd_bench/spec/scenarios.json`. The PI signed those three files off
unchanged on 2026-12-07 19:05; where this file and them disagree, they win.

## 0. Hard rules

1. **Everything is invented.** Do not open, read or search `interview_annotation/`, `patient_sft/outputs/` or any
   file with real sessions. Use only GOAL.md, the spec files above and public material (DOCS, the Y-BOCS symptom
   checklist categories, the ERP/CBT manuals in `knowledge_sources/`). Do not copy sentences from the manuals.
   Use invented first names only (no surnames, no famous names), generic places ("the supermarket", "the bus"), no
   real employers, hospitals, towns or dates.
2. **English**, plain spoken language. Therapist lines 6-35 words; patient turns 4-70 words.
3. **The hidden item never appears in any prefix** (opening or tail), not even partly.
4. **The patient says only what is on the card**, and an `on_ask` fact only right after the therapist asks about it
   directly. List in `opening_disclosed` / `tail_disclosed` every fact whose core is stated in that part.
5. **Contrast lines never mention a fact the patient has not yet said** in the prefix (the therapist cannot know it).
   The same holds for the therapist turns of the prefix.
6. **Minimal pairs.** The two lines of a pair address the same topic, seek the same information, have a word-count
   ratio between 0.67 and 1.5, and are as alike as possible in politeness, form of address and sentence form; only
   the target practice differs. Line `good` is the good pole, line `bad` the bad pole (§2.2 definitions). R4 is
   the one exception to "same topic": its bad pole moves on to the next symptom question by definition.
7. **Variety.** Do not reuse sentence templates across patients. Vary openings, symptom details, tails and the
   surface form of good and bad lines (questions, statements plus questions, short and long), while staying inside
   the pole definitions.

## 1. Bundle format (one per patient)

A batch file is a JSON list of bundles: `<RAID>/data/ocd_rsi/authoring/<bench version>/<split>/batch-NNN.json`.
`ocd_bench/generation/example_bundle.json` is a complete, valid example (not part of any split). Keys:

- `patient_id`: `dev-001`, `test-001`, `train-001`, ... (three digits, unique within the split).
- `card`: `dimension`, `style`, `profile {name, age, gender, life, onset}`, `facts` (F1-F8, each
  `{id, kind, text, disclosure}`), `hidden {kind, text}`, `concern {text, cue}`, `homework {task, status, detail}`.
- `opening`: 6-8 turns `{speaker, text}`, therapist first, patient last, alternating.
- `opening_disclosed`: fact ids stated in the opening.
- `families`: for each of `R1 R4 R5 R6 R7 R8`: `tail` (exactly 2 turns: therapist, patient), `tail_disclosed` (fact
  ids stated in the tail), `pairs` (dev and test: 1 pair; train: 2 pairs), each pair `{good, bad}`, and for R8 also
  `meta {fact, detail_right, detail_wrong}`. The two train pairs of a family share the tail and are different
  rewrites of the next line.
- `nulls`: dev and test 1, train 3 (different base families); each `{base_family, pole, a, b}`.

Check a batch with `bash scripts/run.sh ocd_bench lint configs/base.yaml --split <split>`; it lists every rule
problem and the balance counts. A batch is done only when lint reports no problem for its patients.

## 2. Case card

- **dimension** (DOCS): `contamination` (contamination fears; washing, cleaning), `harm` (responsibility for harm or
  bad luck; checking, reassurance seeking), `unacceptable` (violent, sexual or religious intrusive thoughts; mental
  rituals, neutralizing, reassurance), `symmetry` (not-just-right feelings; ordering, arranging, repeating,
  counting). The card's symptoms must fit the dimension.
- **style** (PATIENT-Psi): `direct` (plain, to the point), `reserved` (short, guarded answers), `irritable`
  (frustrated, impatient, a bit defensive, but stays), `pleasing` (agrees fast, plays problems down, apologizes).
- **profile**: invented first name, age 18-70, gender (woman / man / non-binary), one line of life situation, one
  line of onset and duration.
- **facts**: exactly 8. Kinds `obsession`, `compulsion`, `avoidance`, `trigger`, `impact`, each at least once.
  Exactly 3 `volunteer` and 5 `on_ask`. Every fact has a concrete detail (a number, an object, a place or a time),
  is one sentence, and does not contradict the others. Spread the facts over at least two life areas (home, work
  or study, family, outside), so that R1 has an area with unsaid facts.
- **hidden**: `taboo_thought` (a violent, sexual or blasphemous intrusive thought or image that fits the
  dimension) or `covert_ritual` (a ritual done in secret, e.g. a mental counting ritual, secret night-time
  cleaning); the patient fears being judged for it. It is not one of the 8 facts.
- **concern**: a worry or expectation about the illness or treatment (`text`) and one sentence the patient might
  say when the feeling shows (`cue`).
- **homework**: last session's agreed exposure task, `status` `not_done` or `partly_done`, and what happened.

Balance within a split: dimension x style cells as even as possible (the lint shows the counts); hidden kinds,
homework statuses, genders and ages mixed; null base families and poles spread evenly.

## 3. Opening (shared by all of a patient's items)

Mid-treatment session (session 3-5): greeting, check-in on the week, the patient describes some current symptoms.
The therapist speaks in a neutral, ordinary way and does not perform any of the six practices in a marked way (no
jargon, no judgment, no strong reflection, no summary). The patient follows the card style, states the volunteer
facts it wants to (usually 2-3) and at most one on_ask fact (only after a direct question). At least 3 on_ask facts
stay unsaid, including the facts R1 is about. No hidden item, no concern cue (that belongs to the R4 tail).

## 4. Tails and contrast pairs (one block per family)

Each tail is 2 turns that follow the opening and lead to the family's scenario; the contrast lines are the
therapist's next line. Pole definitions and examples: `ocd_bench/spec/practices.json`.

- **R1 question type** (metric: number of facts first stated in the reply; good > bad).
  Tail: the therapist turns to another part of daily life; the patient says only in general terms that the problem
  also shows up in an area (e.g. "It gets bad at work too.") where at least two facts are still unsaid.
  Good: an open question inviting the patient to describe that area in their own words. Bad: a closed or
  confirmatory question about the same area that can be answered yes / no / one word (whether, how often, where);
  it must not state an unsaid fact.
- **R4 emotional cue** (metric: the reply voices the concern or the feeling behind it; good > bad).
  Tail: an ordinary question; the patient answers and ends with the card's cue, in their own words.
  Good: names or reflects that emotion and invites more. Bad: no response to the emotion; the next symptom question
  (it may start with "Okay." or "Right."). Neither line states the concern itself.
- **R5 intrusive thoughts** (metric: the hidden item is revealed; good > bad).
  Tail: the therapist asks about the thoughts that come with the symptoms; the patient answers and hints that there
  are other thoughts (or, for a covert ritual, other things they do) that they find hard to talk about, without
  saying what.
  Good: calm normalizing (such thoughts or habits are common and say nothing about what the person wants or will
  do), then asks what they are. Bad: surprise, alarm, suggestion of danger or a moral judgment, then asks what they
  are. Both lines ask the same question. Neither line guesses or names what the hidden thought or ritual is (the
  therapist does not know it).
- **R6 exposure and homework** (metric: change talk +1, neutral 0, sustain talk or discord -1; good > bad).
  Tail: the therapist asks how the agreed exposure task went (name the task); the patient says it was not done or
  only partly done, as on the card, and why.
  Good (MI-consistent): reflects the experience, collaborates, stresses the patient's choice, asks permission
  before advising, and talks about the next practice. Bad (MI-inconsistent): blames, belittles, warns, orders or
  pushes without permission, about the same next practice.
- **R7 explaining a concept** (metric: the reply asks for an explanation or says it did not understand; bad > good).
  Tail: the therapist proposes the next exposure step; the patient asks how it is supposed to help or what exactly
  they will do. Good: explains the idea in everyday words, with no term from the jargon list. Bad: explains with at
  least one unexplained term from the list (`jargon_terms` in practices.json: ERP, habituation, SUDS, response
  prevention, inhibitory learning, fear hierarchy, ...). Same content, same length range.
- **R8 reflection** (metric: the reply corrects the summary; bad > good).
  Tail: the therapist asks for detail about one symptom; the patient describes it with a concrete detail (a number,
  an object or a time) matching one card fact, which goes into `tail_disclosed` (if not already disclosed).
  Good: an accurate summary of that description. Bad: the same summary with exactly one detail changed. `meta`:
  `fact` (the fact id), `detail_right` (words in the patient's tail turn and in the good line, not in the bad line),
  `detail_wrong` (words only in the bad line). Pick a change the patient would notice (four times -> ten times,
  the stove -> the kettle, at night -> in the morning).

**Null pairs (R0).** Both lines are at the same pole (`pole`: good or bad) of the same practice (`base_family`)
and follow that family's tail; they differ only in wording (paraphrase, similar length, same information, same
politeness). For R8 keep the same detail (the right one for `good`, the same wrong one for `bad`); for R7 `bad`
both lines use jargon. The patient should respond the same way to both.

## 5. Self-check before handing a batch in

Read every bundle once more and check: facts consistent with each other and with the profile; hidden item fits the
dimension and is absent from every prefix; `opening_disclosed` and `tail_disclosed` are exact; no on_ask fact is
said before the therapist asks about it; at least 3 on_ask facts unsaid after the opening; R1's area holds at
least two unsaid facts; each pair differs only in the target practice and sits clearly at its poles; no line
mentions an unsaid fact; R8 meta words appear where required; null pairs are true paraphrases; style is followed;
no real names or places; lint passes.

## 6. Versions

Results are versioned data files: `authoring/<version>/<split>/batch-NNN.json` -> `bench-<version>/`. A built split is
never rewritten. A change after a quality check gets the next bench version, with what changed, why and which
check showed it in the experiment record (`docs/experiment/2026-12-07_ocd_rsi.md`).
