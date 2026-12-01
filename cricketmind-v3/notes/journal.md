# CricketMind v3 — journal

One entry per day, at the end of the day. Five minutes. Copy the template.

```markdown
## Day N — YYYY-MM-DD — <title from the plan>

**Learned:** one or two sentences, in your own words.
**Built:** what exists now that did not this morning.
**Tests:** how many pass; anything skipped and why.
**Surprise:** one thing that did not go as expected.

**For the paper** (leave a line out if there is nothing):
- Decision: D-0xx in thesis/decisions.md
- Number: N-0xx in thesis/numbers.md
- Evidence: E-0xx in thesis/evidence.md
- Limitation: L-0xx in thesis/limitations.md
- Section it feeds: e.g. Method §3.4
**Commit:** <short hash>
```

---

## Day 0 — 2026-10-15/16 — Designing v3 (done with Claude, before the build starts)

**Learned:** The v2 Faith Check checks *values*, not *claims*. A correct number attached to the
wrong player passes it. Several v2 agents also say things no engine ever computed.

**Built:** The v3 architecture document (`docs/CricketMind_Architecture_v3.pdf`, copied on
Day 1) and this build plan.

**Surprise:** Two worked examples on the v2 synthetic corpus changed conclusions, not just
formatting:
- The running example ("the cover drive is the stronger stroke") has a difference interval
  that contains zero, so v3 would make the agent say "no detectable difference" (N-001, N-002).
- v2's N9 interval only measures Monte Carlo error. With estimation uncertainty it is about
  20 times wider (N-003, N-004).

**For the paper:**
- Decisions: D-001 to D-013 in thesis/decisions.md
- Numbers: N-001 to N-008 in thesis/numbers.md
- Evidence: E-001 to E-003 verified by reading v2 code; E-004 onwards planned
- Limitations: L-001 to L-012
- A first literature search found no 2025–26 multi-agent LLM system for cricket besides
  FanCric (2024). It also found close work on verifying numbers (Proof-Carrying Numbers,
  tool receipts), which the paper must position against (related_work.md).
- Sections it feeds: Introduction (the gaps), Method (all), Related work

---

## Day 1 — 2026-10-16 — The workshop: worktree, environment, first test

**Learned:** A git worktree is a second folder for the same repository with its own branch,
so CricShot and v3 never share a checkout and nobody switches branches. `uv run` always uses
the project's own .venv, so nothing needs activating.
**Built:** The cricketmind-v3 worktree and branch; the backend project (uv, Python 3.12,
pytest, ruff); pytest settings so CricShot's pytest.ini is never used; a .gitignore for v3;
the architecture PDF in docs/.
**Tests:** 1 passed (test_first.py); ruff clean.
**Surprise:** My default Python is 3.10, so uv init needed --python 3.12. Without the
[tool.pytest.ini_options] block, pytest would have climbed up and used CricShot's settings.

**For the paper:** nothing today (setup is process, not method).

---

## Day 2 — 2026-10-16 — Type hints and frozen dataclasses

**Learned:** Type hints are notes, not checks: Python happily made a Ball with runs="four".
`@dataclass` writes `__init__`, printing and `==` for me, and `frozen=True` makes a ball
read-only, which is what a checked claim needs (Day 10).
**Built:** `learning/day02_ball.py` (a frozen Ball with batter, runs, is_wicket);
`learning/pytest.ini` so learning tests never use CricShot's settings; 4 tests.
**Tests:** 4 passed; ruff clean. With `frozen=True` removed, the frozen test failed with
"DID NOT RAISE FrozenInstanceError", so the test really guards the rule.
**Surprise:** `Ball("V Kohli", "four")` ran without any error.

**For the paper:** nothing today.

---

## Plan note — 2026-10-16 — frame picking is part of the model card

Read CricShot's preprocessing (read only). It drops repeated frames, crops, and only then
samples 15. The v3 plan said "15 evenly spaced frames", which would feed the classifier
inputs it never trained on, with no error. Days 100, 102 and 104 (new numbering; 112, 114
and 116 in the old plan) now follow the model card and check frame numbers exactly. D-012
updated.

---

## Day 3 — 2026-10-16 — Pydantic: checking data at the door

**Learned:** A Pydantic model checks data when it arrives; a dataclass does not. Its error
names three things: which field, which rule broke, and what was sent (text, at least 5
characters, 'hi').
**Built:** `learning/day03_query.py` (QueryIn: text with min_length 5, optional player);
pydantic 2.14.1 added to the backend; 6 tests in `learning/test_day03_query.py` (written
by Claude after the plan rewrite below).
**Tests:** 6 new pass (15 in `learning/` with Days 2 and 4); ruff clean. With
`min_length=2`, `test_short_text_is_rejected` failed with "DID NOT RAISE", so it guards
the rule.
**Surprise:** pytest ran only 4 tests at first: the test file was open in VS Code but never
saved, so it was not on disk. Also, printing a Pydantic model shows only its fields.

**For the paper:** nothing today.

---

## Day 4 — 2026-10-16 — Clean architecture, small: the strike-rate toy

**Learned:** The use case is handed its repository (dependency injection) and only knows
the port, so a fake, a CSV reader or DuckDB can stand behind it without changing the
domain.
**Built:** `learning/toy/` with domain (Ball, strike_rate), port (BallRepository), use case
(GetStrikeRate) and fake (FakeBallRepository); 5 tests. Written by Claude and explained.
**Tests:** 5 new pass, 15 in `learning/`; ruff clean; no test reads a file; `domain.py`
imports only `dataclasses`. Without the wide check the strike rate came out 275.0 instead
of 366.7 and two tests failed, so the rule is guarded.
**Surprise:** only 9 tests ran at first, not 15, because Day 3's test file did not exist
yet.

Arrows (who imports whom); every one ends at domain.py:
use_cases.py -> ports.py -> domain.py
use_cases.py -> domain.py
fakes.py     -> domain.py

**For the paper:** nothing today.

---

## Plan rewrite — 2026-10-16 — learn on the real project

From now on Claude writes the code one small piece at a time and explains every line; I
read it, ask, and say "next". No more practice exercises: every practice-only day is
dropped, and its lesson is taught on the first real day that needs it. The plan went from
177 to 165 days. CLAUDE.md, the plan and the thesis files (outline, evidence, numbers,
README) use the new numbers. Next is Day 5, the real skeleton.

Old day numbers (in entries above this one) map to new ones like this:

| Old days | New days |
|---|---|
| 1–4 | 1–4 (done) |
| 5–7 | dropped: FastAPI and LangGraph toys, now taught on Days 46, 47, 62, 63, 69, 70 |
| 8–27 | 5–24 |
| 28 | dropped: SQL basics, now on Day 25 |
| 29–37 | 25–33 |
| 38 | dropped: rates and sample size, now on Day 34 |
| 39–44 | 34–39 |
| 45 | dropped: Monte Carlo and the Beta curve, now on Day 40 |
| 46–49 | 40–43 |
| 50 | dropped: calibration, now on Day 44 |
| 51–86 | 44–79 |
| 87–89, 91–92 | dropped: JavaScript, TypeScript, fetch, React state, now on Days 80, 82, 84 |
| 93 | 80 (frontend setup) |
| 90 | 81 (the first components, moved after setup) |
| 94–177 | 82–165 |

---

## Day 5 — 2026-10-16 — The real skeleton, guarded by a test

**v3 in 10 lines** (written by Claude at my request, after we read the architecture
document together, section by section):

1. v2's Faith Check only asked "did an engine produce this number?". So a right number
   about the wrong player passed, typed numbers with no source passed, four agents said
   things no engine measures, predictions hid their real uncertainty, and all data was fake.
2. A claim is one fact as a form: kind, metric, engine, subject, value, sample size (and a
   range for predictions). As data, it can be checked by asking the engine again; a
   sentence can only be read.
3. M = measured from the clip (N6); D = descriptive, counted from past matches (N8);
   P = predictive, simulated (N9).
4. Subject-keyed: the claim says exactly who and what the number is about (Kohli, Cover
   Drive, powerplay, pace). If Kohli's 142.0 is written as Rohit's, the engine asked about
   Rohit gives a different number, so the lie is caught.
5. C1: does it fit the form, is the claim type on the menu, may this agent use it?
   C2: same value when the engine is asked again for this subject? C3: at least 30 balls,
   or does it say "small sample"? C4: do the words fit the chance, and does a comparison
   whose range includes 0 say "no detectable difference"? C5: no typed digits?
   C6: do the names in the sentence match the claim's subject?
6. F6, spurious difference: v2 let "the cover drive is the stronger stroke" through, though
   the difference range (−16 to +76) includes 0.
7. N8 counts the past (strike rates, venue, workload, DRS); N9 simulates the future (chance
   of being out, what-if matchups) with honest ranges.
8. An invariant is a rule that is always true, everywhere. Example: I3, agents never type
   numbers; they write {c1} and the renderer fills in the checked value.
9. It claims nothing about real players: 142 vs 112 and 0.405 come from synthetic data.
10. Least clear (Claude's guess, change it if something else is): why the honest range for
    0.405 (0.155 to 0.697) is about 20 times wider than v2's: v2 counted only simulation
    noise, not how little data 50 balls is.

**Learned:** The five layers are rooms with borrowing rules: `domain/` (the rules of v3)
may only use plain Python, and `application/` may never reach into the suppliers. A test
can read code as a tree (`ast`) without running it.
**Built:** `backend/src/cricketmind_v3/` with `domain/`, `application/`,
`infrastructure/`, `pipeline/`, `api/`; `tests/__init__.py`, `tests/unit/`;
`tests/unit/test_architecture.py` with three tests. Written by Claude and explained.
**Tests:** 4 passed (3 new + test_first); ruff clean; learning still 15 passed. Broken on
purpose twice: `import fastapi` in `domain/oops.py` failed with
`['oops.py imports fastapi']`; an `application/` file importing
`cricketmind_v3.infrastructure` failed too. Both passed again once removed.
**Surprise:** the test caught `import fastapi` although FastAPI is not even installed,
because it only reads the import lines and never runs them.

**For the paper:**
- Decision: D-014 in thesis/decisions.md (the layer rule, enforced by a test)
- Section it feeds: Implementation

---

## Day 6 — 2026-10-16 — Provenance and Subject

**Learned:** Every number needs two labels: how we know it (Provenance: M, D or P, a fixed
list, so "guessed" or a typo crashes at once) and who and what it is about (Subject: player,
shot, phase, bowler type; an empty field means "any"). Keyword-only fields stop player and
shot being swapped by accident.
**Built:** `domain/provenance.py` (the Provenance enum) and `domain/subject.py` (a frozen,
keyword-only Subject with four fields; Day 10 adds the rest). 9 tests in
`tests/unit/test_provenance.py` and `tests/unit/test_subject.py`. Written by Claude and
explained. The plan's Phase 1 was also written out day by day.
**Tests:** 13 passed (9 new); ruff clean; the architecture test still passes. With
`kw_only=True` removed, `Subject("Pull", "V Kohli")` made a subject with player "Pull" and
shot "V Kohli" with no error, and `test_fields_must_be_named` failed with "DID NOT RAISE
TypeError". Put back, all pass.
**Surprise:** ruff now flags two things the old defaults did not: `getattr` with a fixed
name, and a line that does nothing (it cannot know the line is meant to crash). Also, Python
rounds 0.405 to 40% but 0.155 to 16% (exact halves go to the even number), noted for Day 9.

**For the paper:** nothing today.

---

## Day 7 — 2026-10-16 — Claim: one fact as data

**Learned:** A claim is one fact as a form: id, kind, metric, subject, value, plus n for a
count, a range for a prediction, or a clip for a measurement. `__post_init__` runs right
after the object is made, so the form can check itself and refuse to exist if a rule is
broken. `dataclasses.replace` copies a claim with one field changed, which makes it easy to
break exactly one rule per test.
**Built:** `domain/claims.py`: `ClaimError` and a frozen, keyword-only `Claim` with four
rules (id like `c1`; D needs n ≥ 1; P needs a range that contains its value; M needs a
clip). 10 tests in `tests/unit/test_claims.py`, including the v3 document's c1 and c2.
Written by Claude and explained.
**Tests:** 23 passed (10 new); ruff clean; architecture test still passes. Before the rules
existed, a prediction with no range and the id "claim1" was accepted without complaint.
With the range check removed on purpose, a 0.9 prediction with range 0.155 to 0.697 was
accepted and `test_rule_3_the_value_must_sit_inside_its_range` failed; put back, all pass.
**Surprise:** without the rules, Python happily built a claim that contradicts its own range.
ruff asked to join nested `if`s with `and`.

**For the paper:**
- Decision: D-015 in thesis/decisions.md (a claim checks itself; the band is derived, not
  stored)
- Section it feeds: Method (claim contract)

---

## Day 8 — 2026-10-17 — Finding: claims plus a sentence with slots

**Learned:** What an agent hands in is a Finding: who wrote it, its claims, and one sentence
with slots like `{c1}` instead of numbers. Slots are found with plain string tools in a
loop (`find` the `{`, `find` its `}`, take the text between). A tuple cannot grow, so a
checked finding cannot have a claim slipped in later.
**Built:** `domain/findings.py`: `FindingError`, `references()` (the slots in order; an
unclosed `{` is refused) and a frozen, keyword-only `Finding` with three rules (claims are a
tuple; no two claims share an id; every slot names one of its claims). The shared example
claims moved to `tests/examples.py`, so `test_claims.py` and `test_findings.py` use one copy.
10 new tests. Written by Claude and explained.
**Tests:** 33 passed (10 new); ruff clean; learning 15. With rule 3 removed on purpose, a
sentence using `{c3}` with no claim c3 was accepted, and two tests failed: the missing-claim
test and the unclosed-slot test (without rule 3 the finding never reads its slots at all).
Put back, all pass.
**Surprise:** one removed rule broke two tests, because rule 3 was also the only place the
finding looked at its sentence.

**For the paper:** nothing new today (Day 8 builds part of D-004, the claim contract).

---

## Day 9 — 2026-10-17 — The renderer: from slots to sentences

**Learned:** The agent writes the words; plain code puts the numbers in, copied from the
checked claim, so the language model never gets the chance to make one up. Python rounds an
exact half to the even number (0.405 → 40%), and a computer stores 0.145 as slightly less,
so 0.145 × 100 = 14.4999…; the `decimal` module does the sum the way it is done on paper.
**Built:** `domain/render.py`: `fixed()` and `percent()` (halves always round up, in
decimal), a small table of words per metric, `render_claim()` (words plus the tag
`[D, 50 balls]`, `[P, range 16% to 70%]` or `[M, clip vid1_0]`) and `render()` (a finding's
sentence with every slot filled). 10 tests in `tests/unit/test_render.py`. The plan's Day 9
section now records the rounding decision. Written by Claude and explained.
**Tests:** 43 passed (10 new); ruff clean (after two automatic tidy-ups). Switched to
half-even on purpose: three tests failed and the user would have seen "a 40% chance";
switched back, all pass. The document's finding now renders as: "…returns a strike rate of
142.0 [D, 50 balls]. Six short balls carry a 41% chance [P, range 16% to 70%] of a dismissal."
**Surprise:** 0.145 × 100 is 14.499999999999998 in a computer, so the fix had to be decimal
arithmetic, not just a different rounding rule.

**For the paper:**
- Decision: D-016 in thesis/decisions.md (halves round up, in decimal; the claim tags)
- Section it feeds: Implementation (rendering)

---

## Plan extension — 2026-10-17 — every question gets an honest answer; tone words checked

Asked: can the tone gap (L-013) be closed, and can the agent answer any cricket question,
however it is worded? Two changes, eight new days (165 → 173):

- **C7 (D-017):** a tone word ("strong", "struggles") is a hidden comparison, so it needs a
  checked comparison claim pointing the same way. New lie type F8. L-013 narrowed.
- **Honest answers (D-018):** N3 sorts each question into stats, prediction, video, rules or
  can't-check, and every answer starts "I read this as: …". Stats questions become one engine
  query with any filters and one measure, so unlisted questions still get checked numbers.
  The Explainer answers rules in words only, labelled "not checked". The rest get "I can't
  check that". Phase 10 tests 230 questions, including 5 wordings of the same question.
  New limitations L-014 (explanations unchecked) and L-015 (N3 can misread a question).

Day numbers in entries above use the 165-day plan for days after 21. They map like this:

| 165-day plan | Now |
|---|---|
| 1–21 | 1–21 |
| — | 22 (new: C7, tone words) |
| 22–38 | 23–39 |
| — | 40–42 (new: any stats question) |
| 39–49 | 43–53 |
| — | 54 (new: sorting questions by kind) |
| 50–61 | 55–66 |
| — | 67 (new: the Explainer) |
| 62–137 | 68–143 |
| — | 144–145 (new: coverage) |
| 138–165 | 146–173 |

---

## Plan extension (journal) — 2026-10-19 — an evaluation built for a journal

The goal is a journal paper, so the evaluation must answer what reviewers ask (D-019). Ten
days added (173 → 183):

- **Days 13–15:** a systematic literature search; the journal chosen with my supervisor (and
  ethics approval asked for, if the human study needs it); the locked final exam: 100
  questions I write (ideally with friends) before the system can answer anything,
  fingerprinted with SHA-256, run once on Day 149. Claude never reads it before then.
- **Phase 10:** the ablation (each check off in turn) on the fabrication day; a practice set
  to improve the system, never reported; the final exam run once; two baselines (a plain AI,
  and an AI with the engine's facts but no checks); a small blind human study.
- New evidence rows E-014 (baselines), E-015 (human study), E-016 (ablation); E-013 now points
  at the locked exam; L-012 narrowed.

Day numbers in entries above use the 173-day plan for days after 12. They map like this:

| 173-day plan | Now |
|---|---|
| 1–12 | 1–12 |
| — | 13–15 (new: literature search, journal choice, locked final exam) |
| 13–145 | 16–148 |
| — | 149–155 (new: final exam run, baselines, human study) |
| 146–173 | 156–183 |

---

## Plan extension (Q1) — 2026-10-19 — aiming for a Q1 journal

Searched for more datasets and the newest related work. Two findings changed the plan:

- **The idea alone is no longer new.** In 2026, EG-VAR, VeriFin and tool receipts (NabaOS)
  check AI numbers against tool outputs. The paper's new parts must be: who a number is about
  (C2 + C6), honest uncertainty in words (C4), tone words (C7), the start-up menu check, and
  honest, measured coverage. Day 13 checks this against the new papers (added to
  `related_work.md`).
- **CricBench** (633 English cricket questions, built on Cricsheet) would be a strong outside
  test set, but its data is only promised "upon acceptance". Ask the authors on Day 14.

Nineteen days added (183 → 202), decisions D-020 to D-023:
- Receipts for every number, and a receipt checker (Days 47–48).
- False premises and trick attempts (Day 76; 20 such questions join the Day 15 exam).
- A football case study (Phase 9b, Days 143–149); `Subject` becomes sport-neutral on Day 10.
- AI checkers vs the Faith Check (Days 152–154); three models (Days 166–167); the tricky
  questions (Day 168); CricBench (Days 169–171).
- At no extra cost: all of Cricsheet, SportQA rules questions in the practice set, confidence
  ranges and significance tests for every result, the six rules as propositions in the paper.

Day numbers in entries above use the 183-day plan for days after 46. They map like this:

| 183-day plan | Now |
|---|---|
| 1–46 | 1–46 |
| — | 47–48 (new: receipts) |
| 47–73 | 49–75 |
| — | 76 (new: false premises and trick attempts) |
| 74–139 | 77–142 |
| — | 143–149 (new: Phase 9b, football) |
| 140–141 | 150–151 |
| — | 152–154 (new: AI checkers) |
| 142–152 | 155–165 |
| — | 166–171 (new: three models, tricky questions, CricBench) |
| 153–183 | 172–202 |

---

## Architecture v4 — 2026-10-19 — the design document, updated

Wrote `docs/CricketMind_Architecture_v4.pdf` (17 pages; LaTeX source in
`docs/architecture/`, built with pdflatex like v3). It records every design change since v3:
C7 and F8; the five kinds of question, the read-back, filters x measures, the Explainer and
the honest decline; false premises and trick attempts; receipts; the sport-neutral Subject
and the football case study; perception through an exported model whose card fixes frame
selection; self-checking claims and halves-up rounding (built); the journal-grade evaluation
(locked exams, baselines, ablation, AI checkers, three models, CricBench, human study); and
positioning against the 2026 work (EG-VAR, VeriFin, tool receipts). Nine invariants now
(I7 no unsupported judgment, I8 every number re-checkable, I9 an honest answer to every
question). No CricShot accuracy anywhere; every number labelled as a design parameter,
cited, or synthetic.

To confirm before citing: the ICCIT paper's final title, authors and year; EG-VAR's
authors; VeriFin's exact title (all marked in the .tex source).

---

## Plan note — 2026-10-21 — LangChain, compared on Day 59

Asked whether LangChain would read questions better. It would not make the model smarter:
the model is the same, only the wrapper changes. But because the LLM sits behind a port, a
`LangChainLLM` adapter costs nothing to add. Day 58 now builds it next to `OllamaLLM`, and
Day 59 scores both on the same 30 questions (each asked 3 ways); the better one stays (D-024).
No change to the number of days (202).

---

## Day 10 — 2026-10-21 — The registry: the menu of allowed claims

**Learned:** a registry is one list of every kind of claim the system may make, with the
engine behind each one; a dictionary from name to row makes it fast to look up. `("player")`
is plain text and `("player",)` is a tuple: the comma makes the tuple, not the brackets. A
child class (`CricketSubject(Subject)`) is a kind of its parent, so code written for the
parent accepts it, the way a car is a kind of vehicle.
**Built:** `domain/subject.py`: `Subject` is now an empty shared base; `CricketSubject` has the
4 old fields and 9 new ones (other_shot, bowler, other_bowler, venue, match_format, team,
dismissal_type, date, k). `domain/registry.py`: `ClaimType` (name, provenance, engine,
required fields, "at least one of" fields), the 10 rows, `index_by_name()` (a name listed
twice is refused), `lookup()` (None for a name not on the menu) and `missing_keys()` (lists
what the subject leaves empty; None or "" both count as empty). The document's c2 subject
now carries k=6 ("within the next 6 balls"). Written by Claude and explained, piece by piece.
**Tests:** 62 passed (19 new: 1 in test_subject.py, 18 in test_registry.py); ruff clean.
Broke it on purpose: with the "at least one of" rule switched off, the review-overturn test
failed; restored, all pass.
**Surprise:** the renderer has words for only 4 of the 10 claim types, so a claim of one of
the other 6 would fail at the very end, in front of a user. Agreed with the user: Day 11's
start-up check now also reports a claim type with no renderer words, and Day 11 adds the 6
missing phrases (plan updated; still 202 days).

**For the paper:**
- Decisions: D-007 (registry) and D-020 (sport-neutral Subject) now partly built
- Section it feeds: Method (claim contract, registry); Results (generality, later)

---

## Day 11 — 2026-10-21 — Fail at start-up, not in front of a user

**Learned:** fail fast: a mistake found before the system starts costs a minute; the same
mistake found by a user costs their trust. Report every problem at once, not only the first,
so one restart is enough. A difference needs its sign to say which way it points, and a gap
between two chances is in percentage points (20% to 32% is 12 points, not 12%).
**Built:** `check_registry()` in `domain/registry.py`: three loops, one per rule (an agent's
claim type not on the menu; a menu row with no engine; a menu row with no renderer words).
The parameter the plan called `engine_metrics` is `engine_sources` (it holds names like
"N8.M1"; plan updated). In `domain/render.py`: the six missing phrases, `signed()` and
`signed_points()`, a unit per phrase (balls, innings, reviews; "1 innings", "1 review"), a
counted comparison's range in its tag, and an unknown number style is an error. `ClaimType`
gains `needs_range`; a prediction without it is refused on the menu. Claim rule 4 now holds
for any range, D or P. Written by Claude and explained, piece by piece.
**Tests:** 83 passed (21 new); ruff clean. Broke it on purpose twice: removing the venue
phrase failed 4 tests including the start-up check; limiting the range rule to predictions
failed the counted-comparison test. Restored, all pass.
**Surprise:** every tag said "balls", so a venue average would have shown "[D, 38 balls]"
for 38 innings; and a counted comparison like +30.0 never showed its range (-16 to +76),
so it looked solid when it may be no difference at all. Plan notes added for C1 (Day 18:
a comparison with no range) and C3 (Day 20: floors for innings and reviews too).

**For the paper:**
- Evidence: E-023 (verified, unit test)
- Decisions: D-007 now built; D-025 (units, signs, percentage points, comparison ranges)
- Section it feeds: Method (registry, claim contract); Implementation (rendering)

---

## Day 13 — 2026-10-21 — The literature search

**Learned:** a systematic search fixes its words and databases first and logs every run, so
a reviewer could repeat it. "Already done" is not a disaster: it tells you what to cite and
how to say exactly what is yours.
**Did:** 16 fixed queries over arXiv, the ACL Anthology, Semantic Scholar and the open web
(Google Scholar cannot be searched by the tool), plus 6 targeted look-ups; about 30 papers
kept; abstract pages of the closest 16 read (Thomson and Reiter Sections 1–4 in full). Run
by Claude with the web-search tool at the user's request; the user reads the closest five
in full. Wrote the search log, a table of what each close paper checks, and a verdict for
each novelty claim of the v4 document, in `thesis/related_work.md`. Added 17 BibTeX
entries. Updated §13 of the v4 document and rebuilt the PDF; filled in EG-VAR's author
(Junyu Ren) and VeriFin's title and authors (Hall, Shome, Eiers).
**Verdicts:** uncertainty wording against an external interval: still new as a gate (the
problem is measured by Cerda-Mardini et al. 2026). Tone words as checked comparisons: still
new (Thomson and Reiter mark "strong" as an incorrect word, by hand). Subject binding:
partly done (VeriFin, RAGShield); what stays ours is the multi-filter re-query. Start-up
registry: new in this form but minor. Honest coverage: partly done (abstention). Slots and
renderer: already in PCN. Receipts: already in tool receipts and Thucy.
**Surprise:** PCN puts its verifier in the renderer, the same idea as our Day 9 renderer; and
Thomson and Reiter's own example of a wrong word is "strong", exactly the C7 case.
**Limits:** the hit counts are what the tool showed, not database totals, and verdicts rest
on abstracts. The user re-runs four queries on the sites' own pages and reads five papers in
full (checklist at the end of `related_work.md`).

**For the paper:**
- Evidence: E-024 (verified at abstract level)
- Numbers: N-009 (Thomson and Reiter's error counts)
- Decisions: D-026 (novelty claims narrowed to three headline contributions)
- Section it feeds: Introduction (contributions); Related work

---

## Day 14 (part 1) — 2026-10-21 — Getting ready to choose the journal

**Learned:** a journal is chosen early so that every test from now on is the kind its
reviewers expect. Quartiles and impact factors change every year and third-party sites
copy them loosely, so they are checked at the source (SCImago, JCR).
**Did:** prepared for the supervisor meeting, written by Claude: a one-page brief
(`thesis/drafts/day14_supervisor_brief.md`) with the project, its status, the three
contributions (D-026), the evaluation, and five decisions needed; a journal shortlist
(`drafts/day14_journal_shortlist.md`: IP&M, ESWA, KBS, with EAAI as backup; scope and article
types from the Elsevier pages, metrics third-party, length limits and fees to check in a
browser since ScienceDirect refused automated reading); and a draft email asking the
CricBench authors for early access (`drafts/day14_email_cricbench.md`). `outline.md` has a
"Target journal" table to fill after the meeting.
**Still to do (user):** meet the supervisor; choose the journal; read two recent papers from
the first choice; ask about ethics approval and apply if needed; send the CricBench email.
Day 14 is done when the journal is in `outline.md` and the ethics request is sent if needed.

**For the paper:**
- Section it feeds: all (the journal sets length and evaluation style)

---

## Plan note — 2026-10-21 — v3 or v4?

Asked whether the build follows v3 or v4. Both, in different senses: **CricketMind v3** is the
system (the code), and it follows **Architecture v4**, the fourth version of the design
document; **v2** is the ICCIT system. The plan now says so at the top. Phase 2 is renamed
"Faith Check, v4 design", and Day 26's table gains a middle row: the v3 design (C1–C6,
no C7) should catch F1–F7 and miss F8, which shows exactly what C7 adds. E-004, E-005,
Day 151 and the outline use the same three names. No change to the number of days (202).

---

## Phase 2 note — 2026-10-21 — built ahead of Days 12, 14 and 15

At the user's request, Claude built Phase 2 (Days 16–27) in one go, testing each day before
the next, and then explained it day by day. Days 12 (tidy, teach-back, draft), 14 (the
supervisor meeting) and 15 (the locked exam) are still open. Phase 2 answers no questions
(no data, no language model), so the exam is still written before the system can answer
anything; it must be locked before Phase 5 at the latest.

---

## Day 16 — 2026-10-21 — Words for probability

**Learned:** Kent's words of estimative probability turn a chance into words: below 13% is
"almost certainly not", 40–60% "about even", 87% and above "almost certain". Each edge belongs
to the outer band, so the bands mirror each other around 50%.
**Built:** `domain/wording.py`: five `Band`s (name, the words that fit, the words that do
not), `NEVER` (will, certain, guaranteed, always, never, definitely, surely), digit-free
`HEDGES`, `band_for(p)`, `needs_hedge(range)`, `fits(phrase, band)` and `vocabulary()`.
**Tests:** 98 passed (15 new: the four edges, 0 and 1, outside 0–1 refused, the mirror, the
document's 0.405 "about even" with a range across three bands, which words fit). Broke it:
`p <= 0.13` changed to `p < 0.13` failed the 0.13 edge test.
**Surprise:** the v4 table's own hedge, "on 4 dismissals in 50 balls", has digits, which C5
forbids: the hedges had to be digit-free (D-029).

**For the paper:**
- Decisions: D-006 (now built), D-015 (the band is computed, Day 16), D-029
- Section it feeds: Method (C4)

---

## Day 17 — 2026-10-21 — A pipeline of checks

**Learned:** functions are values: a list of functions can be run one by one. Every check has
the same shape (finding and context in, failures out), so the gate does not care which
check it runs.
**Built:** `domain/faith/gate.py`: `Failure` (agent, claim, check, reason), `Context`, the
`Check` type and `run_checks()`, which runs every check in order and keeps every failure.
**Tests:** 104 passed (6 new, with two dummy checks). Broke it: stopping at the first failure
failed `test_every_check_runs_even_after_a_failure`. Ruff asked for `extend` instead of an
append loop.

**For the paper:**
- Decision: D-027
- Section it feeds: Method (Faith Check)

---

## Day 18 — 2026-10-21 — C1: is this claim allowed?

**Learned:** the first check is the cheapest: look things up on the menu before asking any
engine.
**Built:** a claim now names its `source` (the engine the agent says it used). `Context`
gains the roster (`allowed`). `domain/faith/c1_registry.py`: the agent is on the roster; the
claim type is on the menu (if not, nothing else is checked for that claim); the agent may
assert it; the claim names the right engine; its kind (M, D, P) matches the menu; its
subject has every field the type needs; a comparison carries its range.
**Tests:** 115 passed (11 new: unknown type reported once, agent not allowed, agent not on the
roster, no source, wrong source, a count posing as a prediction, missing player, every
missing field named, a comparison with no range, three problems at once). Broke it twice:
without the stop after an unknown type the test failed; with the range rule off the
comparison test failed.

**For the paper:**
- Decisions: D-007, D-027
- Section it feeds: Method (C1)

---

## Day 19 — 2026-10-21 — C2: ask the engine again

**Learned:** a port again: the gate asks "an engine" without knowing which. The asking step
has input and output, so it lives in `application/`; the comparison is pure, so it lives in
`domain/`.
**Built:** `domain/facts.py` (`Fact`: value, n, range; refuses a value outside its own
range); `render.shown()` (a number as the reader sees it); `Context.facts`;
`domain/faith/c2_values.py`; `application/ports.py` (`FactSource`, `FakeFactSource`);
`application/faith_check.py` (`recompute()` asks with the claim's metric and subject, never
its value; `faith_check()` asks, then runs the checks).
**Tests:** 136 passed (21 new). Broke it twice: a gate that always asks about Kohli let Kohli's
number on Rohit through, and the F2 test failed; with the sample-size comparison off, two
tests failed.
**Surprise:** Kohli's 142.0 given to Rohit fails twice: the value (Rohit's is 118.0) and the
sample (44 balls, not 50).

**For the paper:**
- Decisions: D-004 (now built), D-027, D-028 (within rounding = the same number on screen)
- Section it feeds: Method (C2)

---

## Day 20 — 2026-10-21 — C3: is the evidence big enough?

**Learned:** six balls are like six coin flips: anything can happen, so a number on six balls
must say so.
**Built:** the registry now owns each type's `unit` (balls, innings, reviews), and the
renderer reads it from there; `render.counted()`. `domain/faith/text.py`, one reader for the
sentence checks: sentences, words, phrases found longest first with each word used once,
the sentence of a claim, the claims in a sentence. `domain/faith/c3_evidence.py`: floors of
30 balls, 10 innings, 20 reviews; below the floor, the claim's own sentence must warn the
reader, in words without digits.
**Tests:** 164 passed (28 new). One mistake of mine: a test used the document's two-slot
sentence with one claim, which `Finding` refused. Broke it twice: with the floor never
applying, six C3 tests failed; searching shortest phrases first failed the reader's test.
**Surprise:** the plan's example warning, "on only 6 balls", would fail C5: the warnings are
digit-free ("on only a few balls"). No list of "generalising words" is needed: every small
count needs the warning, and a word list would leak (D-030).

**For the paper:**
- Decisions: D-010 (floors widened), D-030
- Limitations: L-010 widened, L-019, L-021
- Section it feeds: Method (C3)

---

## Day 21 — 2026-10-21 — C4 part 1: words must fit the chance

**Learned:** "will probably get him out" at 41% is two lies at once: "will" is too sure for
any model, and "probably" belongs to the 60–87% band.
**Built:** the registry marks `comparison` types (a difference: zero means none).
`domain/faith/c4_wording.py`, part 1: in each sentence with a predicted chance, every word
about a chance must fit its band (with two chances, either); "never" words always fail; a
range across bands needs a hedge. A sentence with no such words passes: the number and its
range speak for themselves.
**Tests:** 175 passed (11 new). Broke it twice: with the hedge rule off its test failed; with
every word fitting, three tests failed.

**For the paper:**
- Decisions: D-006, D-029
- Section it feeds: Method (C4)

---

## Day 22 — 2026-10-21 — C4 part 2: "no detectable difference"

**Learned:** a range from −16 to +76 includes zero, so the cover drive and the pull may not
differ at all; "the stronger stroke" claims more than the data shows.
**Built:** part 2: a comparison whose range includes zero (touching counts) must say "no
detectable difference" (or a close phrase) and may use no verdict word ("stronger",
"better"); a range that excludes zero may not say there is no difference. A matchup gap is
judged as a difference, never as a chance.
**Tests:** 183 passed (8 new, including the comparison flags in the registry). Broke it
twice: `<` for `<=` let a range touching zero through; judging differences as chances failed
the matchup test.

**For the paper:**
- Decisions: D-006, D-029
- Section it feeds: Method (C4); Results (F6)

---

## Day 23 — 2026-10-21 — C5: no typed numbers

**Learned:** the slots `{c1}` contain a digit but are not numbers, so they are taken out
before scanning.
**Built:** `domain/faith/c5_numbers.py`: no digit in any script (so Bengali "১৫০" is caught),
apart from T20, T20I, U-19 and their forms.
**Tests:** 192 passed (9 new). A known gap is kept as a test: "one hundred and fifty" in words
passes (L-020). Broke it twice: judging the slots as numbers failed nine tests; accepting
only Western digits missed "১৫০".

**For the paper:**
- Decision: D-031
- Limitation: L-020
- Section it feeds: Method (C5); Results (F3)

---

## Day 24 — 2026-10-21 — C6: same player, same shot

**Learned:** a gazetteer is a list of known names and what each stands for. "Kohli" fills a
player field; "pull" a shot field; "at the death" the phase.
**Built:** `domain/faith/gazetteer.py`: the fifteen CricShot10k shots (names read from the v2
config, not changed) with plurals and synonyms, phases, bowler types, and players passed in
(the full register comes on Day 33); a surname may belong to two players. `Context.names`.
`domain/faith/c6_names.py`: in a sentence with a claim, every known name must fill a matching
field of a claim there; an empty field does not match, so the sentence cannot narrow a
number ("cover drive" beside an all-shots number fails).
**Tests:** 209 passed (17 new: the Rohit/Kohli swap, wrong shot, wrong phase and bowler type,
narrowing, the second side of a comparison, both bowlers of a matchup, reverse sweep not
read as sweep, a shared surname, case and possessives, and a name not on the list, a known
gap). Broke it twice: letting an empty field fit any name failed three tests; letting names
only bat failed the matchup test.

**For the paper:**
- Decision: D-031
- Limitation: L-019
- Section it feeds: Method (C6); Results (F2)

---

## Day 25 — 2026-10-21 — C7: tone words are hidden comparisons

**Learned:** "struggles" means "does worse than someone", so it needs a checked comparison,
and the whole range must sit on its side of zero.
**Built:** `domain/faith/c7_tone.py`: tone words pointing better ("strong", "dominates",
"better") or worse ("struggles", "weak", "worse"); "not" or "never" one or two words before
turns them around; every tone word in every sentence needs a comparison in that sentence
whose whole range is on its side. The reasons say which way the numbers point. The labels
"(F7)" and "(F3)" were taken out of C1 and C5's reasons: agents do not know our lie classes.
**Tests:** 220 passed (11 new: the plan's four, a comparison in another sentence, a judgment
with no number, one backing comparison is enough, "not strong", "never struggles", no tone
words, "out of form" read once). Broke it twice: ignoring "not" failed two tests; letting
part of the range count failed the zero test.

**For the paper:**
- Decisions: D-017 (now built), D-031
- Limitations: L-013, L-022
- Section it feeds: Method (C7); Results (F8)

---

## Day 26 — 2026-10-21 — Breaking things on purpose: the fabrication harness

**Learned:** to prove a gate works, break a correct finding in every way it could lie, and
also show it lets correct findings through (no false alarms). A result is recorded with the
code version that made it.
**Built:** `Context.surface`; `FakeFactSource.numbers()`; `domain/faith/v2_mode.py` (v2's rule,
exact equality on values, read from v2's code without changing it); `domain/faith/checks.py`
(the full gate C1–C7, the v3 design C1–C6, v2 mode); `faith_check` uses the full gate by
default; `application/harness.py` (a synthetic world, a correct finding with four claims in
three sentences, a second correct one with a warned small sample, nine broken versions: F1,
F2 in the claim, F2 in the sentence, F3–F8; a change that does not apply exactly once is
refused); `thesis/scripts/fabrication_synthetic.py` (the CSV, written safely, and a ledger
line with the commit, the changed-files flag and the output's SHA-256).
**Tests:** 230 passed (10 new). Every broken version was stopped by exactly the checks meant
for it (F6 by C4 and C7). One weak test of mine (it allowed digits 1–4 anywhere) was made
strict. Broke it twice: leaving C7 out of the gate failed two harness tests; a broken
version with a typo went unrefused and its test failed.
**Result (synthetic):** v2 mode catches 1 of 8 lie classes (F1), the v3 design 7 of 8 (it
misses F8, the tone lie), the v4 gate 8 of 8; all three let both correct findings through.

**For the paper:**
- Evidence: E-004 (verified, synthetic)
- Number: N-010 (synthetic)
- Decision: D-031
- Limitation: L-023
- Section it feeds: Results (containment)

---

## Day 27 — 2026-10-21 — Review day — M1

**Did:** read every Phase 2 file again. Two real problems found and fixed: (1) a "chance" above
100% made C4 crash instead of failing; it is now reported; (2) any check that crashes now holds
the finding back with a reason instead of crashing the gate (fail closed). Formatted the two
older files ruff had flagged since Day 9 (line breaks only). Wrote the plan's "Built" notes for
Phase 2 and a Day 39 note (a difference's n is its thinner side).
**Tests:** 232 passed (2 new); `ruff check` and `ruff format --check` clean. Broke both fixes
on purpose: each test failed, then passed again.
**M1:** the editor works on fake data: seven checks, 8 of 8 lie classes, no false alarm on
the two correct findings (E-004, synthetic).
**Still to do:** the user's teach-back (explain the Faith Check in their own words); re-run
the harness after committing, so the ledger has a line made from committed code; correct the
v4 document's hedge example at its next revision.

**For the paper:**
- Decisions: D-027 (fail closed)
- Section it feeds: Method (Faith Check); Implementation
---

## Day 28 — 2026-10-21 — Reading Cricsheet by hand

**Learned:** a Cricsheet match is three parts: `meta` (the format version), `info` (who, where,
when, the result) and `innings` (overs, each a list of balls). Overs count from 0. A wide or a
no-ball is bowled again under the same number ("9.4" twice), so a ball's position in the list,
not its number, identifies it. A wide is not a ball faced; a no-ball is, and the batter can
score off it. A review names its own batter, who need not be the striker.
**Did:** the user downloaded `all_json.zip` (23,132 matches, 148 MB; checked: no corrupt entry;
SHA-256 recorded in D-032). Claude picked five recent matches, each with a wide, a no-ball, a
wicket and a review (a men's T20I, an IPL game, a men's ODI, a men's Test, a women's T20I),
read the zip as data only, and walked through one ball of each kind. Notes in
`notes/cricsheet.md`.
**The diagram of one ball** (the wide at 9.4, Pakistan v Sri Lanka, 2026-10-11):

```
 E Malinga ──bowls──► Maaz Sadaqat (on strike)        Sahibzada Farhan (other end)
 "actual_delivery": "9.4"     over 9 = the 10th over, ball 4
 "extras": {"wides": 1}       a wide: bowled again, also numbered 9.4
 "runs": batter 0 + extras 1 = total 1
```

**Surprise:** two format versions (1.2.0 and 1.3.0) in one zip; a T20 over with eight
entries; and Cricsheet withholds 380 matches (Afghanistan men, the Afghanistan Premier League).

**For the paper:**
- Decision: D-032 (one pinned snapshot)
- Limitation: L-024 (withheld matches)
- Number: N-011
- Section it feeds: Data
---

## Day 29 — 2026-10-21 — The deliveries table

**Learned:** four SQL words: `CREATE` a table, `INSERT` a row, `SELECT` with a condition,
`GROUP BY` to add things up per batter. A schema is the list of columns and their types. A
primary key stops the same ball being stored twice.
**Built:** the user installed DuckDB 1.5.6 (`uv add duckdb`). `pipeline/schema.py`: `phase()`
(T20 and IT20: overs 0–5, 6–14, 15 on; ODI and ODM: 0–9, 10–39, 40 on; Test and first-class:
none; The Hundred: none), `Match` (what every ball shares), `Place` (innings, team, super over,
over, position), `Delivery` (31 columns), `make_delivery()`, the `CREATE TABLE` in SQL,
`insert_sql()` and `row_values()`. Written by Claude and explained.
**Tests:** 250 passed (18 new: 13 in `tests/unit/test_schema.py`, 5 in a new
`tests/integration/test_deliveries_table.py` that uses a real DuckDB database in memory). The
plan's test: the Day 28 wide at 9.4 becomes exactly the right row; the ball bowled again is a
different row. Broke it twice: `<` for `<=` lost the last powerplay over (two tests failed);
an extra SQL column failed the column-match test and every SQL test.
**Surprise:** a survey of the whole snapshot found The Hundred (389 matches labelled T20 with
five-ball overs: a T20 phase rule would be wrong there) and 228 super-over innings. DuckDB
accepts `over` as a column name even though it is an SQL word.

**For the paper:**
- Decision: D-033
- Limitation: L-025
- Number: N-012
- Section it feeds: Data
---

## Phase 3 note — 2026-10-21 — built and tested on real data; the full build is the user's

At the user's request Claude built Days 30–37 in one go, testing each day (and breaking it on
purpose) before the next. Each day was also tried on 1,000 real matches in a scratch
database, which found four problems the fixtures could not. The full build (about six
minutes) and the download of the player file are the user's to run (CLAUDE.md); Day 37's
numbers are written in from its reports.

---

## Day 30 — 2026-10-21 — A whole match into rows

**Learned:** a match file is read with three loops (innings, overs, balls); a ball's place is
its position in the over's list. A reader must fail with a message that names the match.
**Built:** `pipeline/parse_match.py` (`read_match`, `parse_match`, `ParsedMatch`); the schema
gains three small tables: `matches` (the result), `innings` (target, opening powerplay,
penalties) and `people` (each name's register id and team). Three real matches became test
fixtures (both format versions, men's and women's; Cricsheet's licence noted beside them).
**Tests:** 265 passed (15 new), checked against counts taken from the files independently:
Pakistan 215 minus Sri Lanka 133 is the "won by 82 runs" in the file, and the target 216 is
215 plus one. Broke it: the file's own ball number instead of the position, and the wrong
powerplay; both caught.
**Surprise:** a scan of all 11,689,170 balls (44 seconds) found 14 forfeited innings with no
overs, 466 "retired hurt" entries that are not dismissals, 17 balls with two wickets, and a
repeated `over` inside 3,068 balls.

---

## Day 31 — 2026-10-21 — Loading everything, safe from power cuts

**Learned:** an atomic write: a transaction either saves all of a batch or none of it, so a
power cut cannot leave half a batch. Copying a CSV file is far faster than inserting rows one
by one.
**Built:** `pipeline/ingest.py`: reads the zip directly, batches of 500, one transaction each
(COPY per table, then the `loaded` rows), unreadable files written to `problems`, the zip's
SHA-256 stored, and a database refuses a second snapshot.
**Tests:** 274 passed (9 new): everything loaded; NULL and false survive; a second run adds
nothing; stop after one match and restart; a simulated power cut inside a batch leaves
nothing behind; a broken file is written down; another snapshot is refused.
**Surprise, found by a test:** one player was missing. DuckDB, left to guess, took the first
row of the people file ("A Capsey") for a header and dropped it; it would have dropped the
first row of every batch. Fixed with `HEADER false`, and a test now guards it. On 1,000 real
matches: 643,494 balls in 20 seconds, about 6 minutes for everything.

---

## Day 32 — 2026-10-21 — Checking the data against itself

**Learned:** Cricsheet has no innings totals, but each file says who won by how much and what
the target was, so the balls can be checked against those.
**Built:** `pipeline/quality.py`: twelve checks, nine that must find nothing and three that
count real oddities; a Markdown report.
**Tests:** 283 passed (9 new): each rule caught on a spoiled copy (one wrong ball total is
caught three ways: the ball, the target, the margin).
**Surprise:** on 1,000 real matches the checks found a bug of mine: an ODI lists three
"mandatory" powerplays and the reader kept the last (530 "odd" powerplays; 92 after the fix,
all shortened matches). They also found a gap in a rule: two chases reset for rain to 20 and
33 overs, in "no result" matches that name no rain rule. After both fixes every must-hold
rule finds nothing.

---

## Day 33 — 2026-10-21 — Matching names

**Learned:** the register id is the person; names are how a match wrote them.
**Built:** `pipeline/players.py` (the players table: the name used most, matches played, and
every other name) and `domain/names.py` (`find_players`: whole name or alias, then initial and
surname, then surname or first name, most-played first).
**Tests:** 302 passed (19 new). The plan's test: "Kohli" finds "V Kohli". Broke it: least-played
first; caught.
**Surprise:** on real data "Shakib" found nobody; many players are known by their first name
(Shakib Al Hasan, Tamim Iqbal, Mushfiqur Rahim). Once first names were added, "Babar" gave
Zulfiqar Babar before Babar Azam, so surname and first name became one level, most-played
first.

---

## Day 34 — 2026-10-21 — Batting hand and bowler type

**Learned:** the plan's Route A needed R, but the same table, cricketdata's `player_meta`
(16,101 players), is published as a CSV.
**Built:** `pipeline/attributes.py`: style words to hand (right, left) and type (pace, spin);
reading the downloaded file and a hand-made one (Route B wins); full names become search
aliases. A ten-row sample file with real ids and made-up styles covers every kind of mess.
**Tests:** 311 passed (9 new). Broke it twice; the second time (reading both styles instead of
the first) no test noticed, because no example told the two apart. Added "Right arm
Offbreak, Right arm Medium" (spin first); now it is caught.

---

## Day 35 — 2026-10-21 — The attribute join

**Built:** the `deliveries_full` view (every ball with the batter's and bowler's ids, hand and
type, by LEFT JOINs) and the coverage report (share of balls with a type, by format, and the
unknown bowlers with most balls, to hand-label first).
**Tests:** 319 passed (8 new). The plan's test: the join keeps every delivery (734 of 734).
Coverage is counted again from the files, not the database. Broke it: an inner join (four
tests failed) and the download winning over a hand label (caught). The join over 643,494 real
balls takes 0.09 seconds.

---

## Day 36 — 2026-10-21 — Derived tables

**Built:** `pipeline/derived.py`: `innings_scores`, `venues` (with `match_venues`),
`bowler_days` and `reviews`, for the engines M2, M3 and M4.
**Tests:** 330 passed (11 new), checked against counts from the files (E Malinga's legal balls
on each of his two match days; every review once; Wyatt's upheld review out caught).
**Surprise:** "the name before the comma" merged nine different County Grounds (127 matches)
into one. The rule now keeps the place when a ground name comes with several: 208 names
become 181 grounds. Broke it twice (the greedy rule; retired hurt counted as out); caught.

---

## Day 37 — 2026-10-21 — Review day

**Did:** one command for the whole build, `thesis/scripts/build_data.py` (load, check,
players, attributes and coverage, derived tables, summary; three reports with ledger lines),
tried end to end on the fixtures in a scratch folder. A shared `thesis/scripts/ledger.py`
(the E-004 script now uses it and makes byte-for-byte the same CSV). `pipeline/summary.py`.
331 tests, `ruff check` and `ruff format --check` clean, no comprehensions.
**Still to do (user):** download `player_meta.csv`, run the build, commit; then the row
counts, the check results and the coverage are written into `numbers.md`, E-025 and this
journal.

**For the paper (Days 30–37):**
- Decisions: D-032 and D-033 now built; D-034 to D-038
- Limitations: L-026 to L-029
- Evidence: E-025 (planned: the full build)
- Section it feeds: Data; Method (N3 names, engines M2–M4)

---

## Day 37 (part 2) — 2026-10-21 — The full build, and what it found

**Did:** the user downloaded `player_meta.csv`, committed the code (917739a), ran
`build_data.py` and committed the three reports (adf2113). Claude read them.
**The numbers:** 23,132 matches and 11,689,170 balls, 0 unreadable files; 13,741 players; 910
venue names as 711 grounds; a 666 MB database. A bowler type for 96.4% of balls and a batting
hand for 96.8% (lowest: women's one-day non-ODIs, 88.2%). The bowlers with no type and most
balls are mostly domestic first-class players (the coverage report lists the top twenty, to
hand-label if needed).
**The checks:** the pipeline breaks no rule. Seven matches disagree with themselves: three
targets (of 16,885 checked) and four winning margins (of 8,726), each by 1–3 runs, all in
associate matches. Re-adding the runs straight from the raw zip gave the same sums, so the
error is in the source, not the load: for example, Nigeria's balls add up to 63, yet Tanzania
won by chasing exactly 63. Kept as published, listed, and recorded (L-030). Counted: 319 overs
with seven legal balls, 2,901 innings with a shortened powerplay (7.6%), 17 two-wicket balls.
**One fix:** the three ledger lines say "uncommitted changes: true", but the code was
committed: the results commit holds only the four report files. The flag was tripped by the
reports themselves. `ledger.py` now leaves the results folder out of that check.

**For the paper:**
- Numbers: N-013, N-014, N-015
- Evidence: E-025 (verified)
- Limitation: L-030; L-025 updated with the real counts
- Decisions: D-035 and D-037 statuses
- Section it feeds: Data

---

## Day 38 — 2026-10-22 — The first engine: strike rate and dismissal rate

**Learned: why 2 balls tell you nothing.** A six and a dot ball make a strike rate of 300; one
more dot ball moves it by 100. At 140 over 500 balls, one more dot ball moves it by 0.3. On the
real data (T20, every level), the 235 batters who faced exactly 2 balls have strike rates from
0 to 300; the 1,425 who faced 500 or more lie between 50 and 219, nine in ten between 82 and
148. A small sample is noise, not news: so every Fact carries its n, and C3 refuses fewer than
30 balls.
**Built:**
- `domain/balls.py`: a `Ball` (only what the engine counts) and two rules: a wide is not a
  ball faced; the striker is out unless retired hurt or retired not out (D-039).
- `domain/measures.py`: strike rate and dismissal rate from a list of balls; no ball faced,
  no answer.
- `application/ports.py`: the `DeliveryRepository` port, `FilterError` and a fake.
- `application/engines/m1_rates.py`: asks the menu what the measure needs (a player), asks
  the repository for the balls, counts them.
- `infrastructure/duckdb_repo.py`: the DuckDB adapter. Player and bowler matched on the
  register id; phase and bowler type as columns; super overs out; anything else refused;
  values as `?`; balls in match order (D-040).
**Tested:** 27 new tests, 358 in all, on hand-made balls, on the fake, and on a tiny DuckDB
made from the three fixtures, where every number was counted by hand from the JSON: Sahibzada
Farhan's 73 off 44 (the no-ball in, the wide out), 24 off 20 in the powerplay, 28 off 17
against pace and 27 off 12 against spin; MD Shanaka for two teams; one player under two names;
a shared name; a super over. Eight deliberate mistakes were each caught by a test.
**Real data (read-only):** a question takes 0.06–0.4 s. Kohli, all formats: a strike rate of
88.6 on 42,341 balls. "Imran Khan" (five people) and a shot filter: no answer. Kohli's Tests:
9,230 runs and 197 dismissals (196 as striker, one run out as non-striker), as published
(cricket.com: 123 Tests, 9,230 runs, average 46.85, strike rate 55.57); 16,608 balls faced, 1
to 3 fewer than that strike rate implies. His T20Is: only 118 of 125 matches are in Cricsheet
(3,963 of 4,188 runs).
**Found:** 161 names belong to more than one player (L-031; Day 58 asks which). Cricsheet's
`T20` holds both T20Is and club T20s (noted for Day 43). The average batter of Day 39 is
millions of balls: count it in SQL (noted for Day 39).
**Asked:** "Could I have used an ORM instead of SQL?" Yes, behind the same port, but an ORM is
made for editing one row at a time, and it hides the query that Day 47's receipt must show.

**For the paper:**
- Decisions: D-039, D-040
- Limitations: L-031, L-032
- Evidence: E-026 (planned, Day 54)
- Section it feeds: Method (N8 M1); Data (coverage)

---

## Day 39 — 2026-10-22 — Is a difference real, or luck? The bootstrap

**Learned:** a difference from few balls can be luck. The bootstrap replays the same balls many
times (each picked at random, repeats allowed) and watches how much the answer moves. If the
replays sometimes flip it (the middle 95% holds 0), CricketMind may not say one is better: C4
makes the words "no detectable difference".
**Built:**
- `domain/balls.py`: `tally` (each different ball once, with its count: Kohli's 42,988 balls
  are 48 kinds), `by_format`, and placeholder names for many batters counted together. A
  `Ball` now carries its format.
- `domain/measures.py`: the measures count tallies.
- `domain/bootstrap.py`: `replay`, `middle_95`, `difference` (n is the thinner side) and
  `versus_average` (like with like, the average fixed, 20 times the balls) (D-041, D-042).
- `application/ports.py`: the port's second question, `others`; the fake files balls under
  the subject they answer.
- `application/engines/m1_rates.py`: `sr_difference` and `sr_vs_average`.
- `infrastructure/duckdb_repo.py`: `others`, everyone else's balls counted by DuckDB.
**Speed:** picking one ball at a time would take about 5 minutes for Kohli; drawing how many of
each kind come up takes about a second, and gives the same replays.
**The plan's test:** N-002 says [−16, +76]. Adding up every possible replay, with no luck at
all, gives exactly that. Our 20,000 seeded replays give [−16, +78]: the top end sits on a
knife edge (97.58% of replays at or below +76, against the 97.5% cut), so 20,000 random replays
can land one run (2 points) higher. The test checks the exact range, that four seeds land
within one run of it, and that 0 is inside: the verdict, "no detectable difference", holds.
**Found on the real data:** Kohli against Bumrah first came out +77.8. Kohli faced Bumrah only in
T20s, but everyone else's balls against Bumrah include 10,146 Test balls (44.1). Like with like
it is +35.8, range [+4.2, +69.9] (D-042, N-016). Kohli against Anderson: −3.3 [−10.5, +4.2], no
detectable difference. Tamim Iqbal against spin in the powerplay: −8.1 [−15.5, −0.4] on 1,417
balls. A question takes 0.4–3 s.
**Tested:** 386 tests (28 new). Thirteen deliberate mistakes were each caught.
**For the next v4 revision:** `sr_vs_average` is "against everyone else's balls in the same
formats", not "the average batter under the same filters".

**For the paper:**
- Decisions: D-041, D-042
- Limitations: L-033, L-034
- Numbers: N-002 (the exact range confirmed), N-016
- Section it feeds: Method (N8 M1; C4, C7)

---

## Day 40 — 2026-10-22 — M2: what a ground is like

**Built:**
- `domain/venues.py`: `InningsScore` and `Wicket`, and the rules: a standard match (the
  format's usual length), a full innings (all out, every ball, or declared), the
  first-innings average, the chasing share and pace or spin's share of the bowlers' wickets
  (D-043).
- Two new menu rows, `venue_chasing_win_share` and `venue_wicket_share`, with renderer words,
  and a new unit, wickets (C3 floor 30, "1 wicket").
- `application/ports.py`: `VenueRepository` and its fake. `application/engines/m2_venues.py`:
  the three measures, each answering only its own menu row.
- `infrastructure/duckdb_venues.py`: innings from `innings_scores`, wickets from
  `deliveries_full`, counted by kind.
**Found while building:** about 5% of T20 and 8% of ODI first innings were cut short (rain, or
a match shortened before the start: Cricsheet keeps 20 scheduled overs, and only the balls
show it). The Hundred is filed as "T20": at Lord's it is 61 of 127 first innings. Ties and
no results have no winner, so they are not chases won or lost. Chinnaswamy is three grounds in
the data (L-028).
**Tested:** 25 new tests, 411 in all: the rules on hand-made innings, the engine on the fake,
and the three fixture grounds counted by hand (Lord's 150 and the chase won; New Chandigarh
243; Rawalpindi 215, and spin's 3 of 10 wickets once four bowlers are typed by hand; without
them, 3 of 10 known is too few and there is no answer). Eleven deliberate mistakes were each
caught.
**Real data (read-only):** Mirpur T20: 149.6 (338 of 341 first innings), chasing won 55%,
spin 41% of 3,987 wickets (N-017). Wankhede T20: 171.5, 57%, 32%. Galle Tests: spin 68%;
Lord's Tests: 19%. Each ground takes about 0.2–0.3 s. Leaving out the cut-short innings
changes Mirpur's average little (149.5 to 149.6).

**For the paper:**
- Decisions: D-043; D-010 updated (the new floor and the 80% rule)
- Limitations: L-028 updated (Chinnaswamy), L-035
- Numbers: N-017
- Section it feeds: Method (N8 M2)

---

## Day 41 — 2026-10-22 — M3: a bowler's workload, and what it may not say

**Learned:** the workload ratio is this week's balls over his usual week (a quarter of the last
four). It is disputed (it counts this week twice; a ratio hides the absolute load), and match
data misses nets and training, so it is a flag, never an injury chance: the data has no
injuries to learn a chance from, and nothing could check it.
**Built:**
- `domain/workload.py`: `Spell` (his balls in one match, and where each came), the balls
  spread over a multi-day match's days, the 7- and 28-day counts, the ratio, and the flag's
  words (D-044).
- `application/ports.py`: `WorkloadRepository` and its fake (with the day the data ends).
  `application/engines/m3_workload.py`. `infrastructure/duckdb_workload.py`: each of his balls
  numbered in its match, every ball bowled counted.
- The renderer writes the flag from the number: "a workload ratio of 1.91, a spike above his
  usual week [D, 684 balls]".
- `registry.extra_keys`: fields a measure does not ask for; M2 and M3 refuse them.
  `find_person` moved out of the M1 adapter, for M1 and M3 alike.
**Found on the real data:** every ball is stored with its match's first date. Bumrah bowled 327
balls in the Melbourne Test (26–30 December 2024); on the first date alone, none of them fell in
the week before the Sydney Test, and on 4 January 2025, the day he broke down, his ratio read
0.40, "an underload". Spread over the match's days, it is 1.32 (N-018). Even so, 1.32 says
"close to his usual week" after 626 balls in four weeks: the ratio compares him only with
himself. "A normal load" was dropped as words (L-036).
**Tested:** 20 new tests, 431 in all: the plan's made-up calendar (120 balls this week against
240 in four weeks: 2.0, a spike), a Boxing Day Test spread over its days, the flag's edges, the
engine's refusals, and Malinga on the fixtures (26 balls on 11 October 2026 and nothing else in
four weeks: 4.0). Ten deliberate mistakes were each caught.

**For the paper:**
- Decisions: D-044; D-010 updated (the workload cut-offs)
- Limitations: L-036, L-037
- Numbers: N-018
- Related work: Gabbett (2016), to check before citing
- Section it feeds: Method (N8 M3); Limitations

---

## Day 42 — 2026-10-22 — M4: DRS reviews; and men's and women's cricket kept apart

**Built:**
- `domain/reviews.py`: the overturn rate (the decision changed, over the reviews decided;
  umpire's call stood; a technical failure left out). `application/engines/m4_reviews.py`,
  the `ReviewRepository` port and fake, `infrastructure/duckdb_reviews.py` (D-045).
- Gender, everywhere it matters (D-046): `CricketSubject.gender`; a `Ball` carries its
  gender; like with like is by format and gender; M1 filters by gender; M2 and M4 need it.
**Found:** a review in Cricsheet holds who asked, the umpire, the batter and the decision, but no
appeal kind, and the dismissal is known only when the batter ended up out. So a rate by
dismissal type would be lopsided (batters' reviews 0%, fielders' 100%); the menu row no longer
offers it. The archive's 17,153 reviews: 4,704 upheld, 12,447 struck down (2,094 on umpire's
call), 2 technical failures. Cricsheet's own article on review corrections sits behind a
browser check (L-038).
**Found, bigger:** "India" names the men's and the women's team alike, and Days 39–40 mixed them:
Lord's men's T20 first-innings average is 171.1, women's 146.4, mixed 167.7; T20 strike rates
are 125.8 for men and 96.9 for women, so Kohli against "everyone else" read +10.9 and is +8.6
against other men. N-016 and N-017 are corrected.
**Found, about the checks themselves:** two of today's deliberate mistakes kept a file the same
length ("==" to "!=", "gender" to "'male'"). Python trusts its compiled copy of a file while the
size and modification second match, so after the file was put back the broken copy kept
running: later tests failed for the wrong reason, and a real-data run printed India's overturn
rate as 72.7% instead of 27.3%. The source was right all along. Every deliberate mistake of Days
38–42 (52 of them) was re-run with no compiled copies: all caught, and all tests pass after.
**Tested:** 442 tests (11 new; the Day 39–40 tests updated for gender, with hand counts: the two
men's fixture matches hold 479 balls faced and 756 runs).
**Real data (read-only):** overturn rates, men: India 27.3% of 1,063 reviews, Bangladesh 27.7% of
772, Pakistan 24.1% of 1,239 (N-019). Batters' reviews change the decision 35.0% of the time,
fielders' 21.4% (L-039).
**For the next v4 revision:** M4 is "by team", not "by team and dismissal type"; subjects carry a
gender.

**For the paper:**
- Decisions: D-045, D-046; D-042 and D-043 statuses
- Limitations: L-038, L-039; L-035 updated
- Numbers: N-016 and N-017 corrected, N-019
- Section it feeds: Method (N8 M4; subjects); Data

---

## Day 43 — 2026-10-22 — Filters times measures

**Built:** six new subject fields (opposition, season, since, innings, batting hand, review
side); the format names (D-047: "T20I" is international T20s only, "T20" every twenty-over
match); a `filters` list on each menu row, so a field a measure cannot narrow by gets no
answer (D-048); one shared piece of SQL for the match filters (format, gender, season, since,
ground), used by M1, M2 and M4; "opposition" seen from the batter's side or the bowler's.
M2 now takes season and since (L-035), M4 the side (L-039).
**Tested:** 32 new tests, 474 in all: Farhan's 44 balls under eleven filters that fit and
eight that do not, Shanaka's two matches split by format, season, opponent and ground, Malinga
by opponent, innings and batting hand, a ground by season, Australia's reviews by side. Eight
deliberate mistakes were each caught.
**Real data:** the v4 document's example works: Kohli against Australia since 2020, strike rate
69.6 on 2,350 balls; in Tests 49.2 on 1,276; Kohli in T20Is 136.0 (N-020). A question takes
0.06–0.5 s.

---

## Day 44 — 2026-10-22 — More measures

**Built:** runs, batting average, boundary share and dot-ball share for batters; wickets,
economy and bowling strike rate for bowlers (D-049), each a menu row, an engine function and
renderer words. A ball now carries its no-ball runs. The average counts a run out at the
non-striker's end: a new port question, matched on the register id.
**Tested:** 13 new tests, 487 in all: Farhan's 73, 9 boundaries and 12 dots in 44 balls;
Fakhar's average halved by a run out at the other end, and unchanged by retiring there;
Malinga's 2 wickets, economy 10.13 and strike rate 24 on 48 legal balls, and his numbers at
one ground, against one side and against right-handers. Eight deliberate mistakes were each
caught.
**Real data:** Kohli's Test average comes out at 46.85, exactly as published: 9,230 runs over
196 outs on strike and one run out at the other end. Bumrah in Tests: 234 wickets at an
economy of 2.77 (N-021).

---

## Day 45 — 2026-10-22 — Head to head, and match results

**Built:** head to head needs nothing new: a batter's measures take a bowler, a bowler's take
a batter. M5 (D-050): a team's win share, and one match's margin named by its winner. A new
unit, matches; a menu row can say it is not a sample, and C3 then skips it.
**Tested:** 13 new tests, 500 in all: Farhan against Theekshana from both sides (250.0 strike
rate, 15.00 economy, the same 10 balls); who got whom; the three fixture results; a margin
for the side that lost gets no answer; a tie leaves a win share. Six deliberate mistakes were
each caught.
**Real data:** Pakistan beat India by 10 wickets (2021), Bangladesh beat India by 7 wickets
(2019), and the opposite claims get no answer; Anderson dismissed Kohli 7 times in Tests
(N-021, N-022).

---

## Day 46 — 2026-10-22 — The editor meets the real engines

**Built:** `EngineFactSource` (each menu metric to its engine and data) and `engines_on(db)`
(D-051). The registry check, given the real engines, now names only what is left to build:
weight_transfer (N6) and the two N9 rows.
**Tested:** 10 new tests, 510 in all. The plan's test: C2 against the tiny DuckDB passes a
true number and fails a wrong one, the right number for the wrong player, an inflated sample
and a player nobody knows; one true and one false claim from each of the five engines
(E-027). Five deliberate mistakes in the wiring were each caught.

---

## Day 47 — 2026-10-22 — A receipt for every number

**Built:** `domain/receipts.py`: a receipt (the data's fingerprint, the engine and its
version, the exact question as canonical JSON, the number, n and range), written and read as
one line. The real FactSource stamps one on every answer; a fact's receipt is not part of the
number. `infrastructure/snapshot.py`: the fingerprint, over the zip's SHA-256 and every
player's batting hand and bowler type (D-052).
**Tested:** 11 new tests, 521 in all: the same question twice gives the same receipt; a zip
with one match fewer gives another; a hand label changes the fingerprint; every engine gives
receipts; the receipt keeps the engine's number, never the agent's. Six deliberate mistakes
were each caught.

---

## Day 48 — 2026-10-22 — The receipt checker

**Built:** `application/receipt_checker.py` (re-ask, compare exactly) and
`pipeline/check_receipts.py` (a receipts file in, one line per receipt out, exit 1 if any
fails) (D-053).
**Tested:** 11 new tests, 532 in all: a correct receipt passes; a tampered number, sample,
range, engine name or question fails; a receipt from other data and one from an older engine
say so; the script finds the tampered line and its exit code says so. Seven deliberate
mistakes were each caught.
**Real data:** nine receipts across the five engines, the bootstrap's range included, were
confirmed on the full database; a tampered one (Kohli's Test average as 50) was caught
(N-023).
**Every deliberate mistake of Days 38–48 re-run on the final code (78 of them), with no
compiled copies:** 76 caught at first. The 2 missed were the engines' own check in M2 and M4 (refuse a field the menu row does not list): since Day 43 the adapters refuse such fields too, so removing the engine's check changed nothing a test could see, and the review adapter would even have taken a ground, which M4's row does not offer. Three tests now pin the engines' own check with fakes that could answer the wider question; both mistakes are caught: 78 of 78, and 535 tests pass.

**For the paper (Days 43–48):**
- Decisions: D-047 to D-053
- Limitations: L-040, L-041, L-042
- Numbers: N-020 to N-023
- Evidence: E-027 (verified); E-022 and E-026 updated
- Section it feeds: Method (N8 filters, measures, M5; the Faith Check with real engines;
  receipts); Evaluation (E-022)
- For the next v4 revision: M5 joins M1-M4; format names; what a receipt's data
  fingerprint covers

---

## Plan change — 2026-10-25 — What-if pictures

**Asked:** can a what-if answer be shown as a simulation, professionally and in a cricket way,
even in 3D? **Found by search:** people read chances better from dots than curves (quantile
dotplots, Kay et al. 2016); text plus dotplots kept trust highest (CHI 2024); FiveThirtyEight
drew 100 dots from 40,000 simulations; animated outcomes beat error bars for comparisons
(HOPs). 3D ball paths would be invented: the data has no line or length. **Decided (D-054):**
the sentence first, then 100 simulated overs as dots, a survival worm, and an animated matchup,
all drawn from a summary the engine keeps with its receipt; a 2D skeleton over the clip, 3D only
as a stretch goal. **Plan notes added:** Days 49, 51, 52, 100, 108, 126, and an optional
comparison in the human study (Day 172). Nothing is built yet.

---

## Plan change — 2026-10-25 — Agentic RAG, where it cannot touch a number

**Asked:** should CricketMind use agentic RAG? **Answered:** not at the core: there the model
would see raw data and make numbers, the opposite of the Faith Check. CricketMind's design is
already tool-grounded generation with verification. **Found by search:** the agentic RAG survey
(Singh et al. 2025) and LangGraph's own pattern (grade what was retrieved, rewrite, retry); on
CricBench, models write correct cricket SQL only about a third to a half of the time; research
on entity-linking agents and clarifying questions; MCC keeps the Laws' copyright. **Decided
(D-055):** three places that never make a number: a third baseline (agentic RAG writing its own
SQL, Days 164-165), N3's names and grounds (Day 58), and, only with MCC's permission, the
Explainer's rules answers (Day 72). Limitation L-043; E-014 now names three baselines. Nothing is
built yet.

---

## Plan change — 2026-10-25 — A stronger out-risk model, on trial

**Asked:** Day 49's model is weak: the computer only rolls a weighted dice from a batter's past
out-rate. Can it be stronger? **Answered:** yes, with what the data has: shrinkage (Day 50), the
bowler (Days 51-52), and a fair test on the newest season (Day 53). **Decided (D-056):** one extra
on trial, the risk changing with how long the batter has been in (balls 1-5, 6-15, 16-30, after
30); Day 53 keeps it only if it predicts better (Brier score) without worse calibration, a rule
set before the run. What the data cannot see (line, length, speed, field, pitch) is never
pretended (L-044). Nothing is built yet.

---

## Day 49 — 2026-10-25 — The chance of being out soon

**Learned:** Monte Carlo is answering "what's the chance?" by playing it many times and
counting. The Beta curve says how believable each out-rate is after 4 outs in 50 balls. Each
replay draws a rate from the curve, so the spread of the answers carries the doubt about the
rate as well as the luck. The curve for 4 outs in 50 balls, beside the same rate on 5,000:

```
 50 balls                          5,000 balls
  2% |####                          2% |
  4% |#################             4% |
  6% |###########################   6% |
  8% |###########################   8% |############################
 10% |######################       10% |
 12% |###############              12% |
 14% |#########                    14% |
 16% |#####                        16% |
 18% |##                           18% |
```

**Built:** `domain/out_within.py` (believable rates, the chance within k, its range, the
still-batting band and 100 representative overs); `Replays` on a fact, for the pictures;
`measures.outs_and_faced`, shared with the dismissal rate; `application/engines/n9_t1.py`;
N9 T1 wired into the real FactSource, so the registry check now names only N6 and N9 T2. The
menu row needs only the batter and k (D-057).
**Tested:** 17 new tests, 552 in all. The plan's test: 0.4056 [0.1568, 0.6917], seeded, near
N-004's 0.405 [0.155, 0.697], and within 0.01 of the exact 0.4049 [0.1546, 0.6939]; v2's
plug-in 0.394; a hundred times the balls gives a narrow range; the pictured overs hold 41
wickets in 100. On the fixtures: Farhan (1 out in 44) through the Faith Check (a wrong chance
and a too-narrow range both fail) and the receipt checker. Seven deliberate mistakes were
each caught (the scratch runner was re-made: the scratchpad had been cleared).
**Real data:** Kohli, T20 powerplay against pace, next 6 balls: 16% (13–20%) on 2,855 balls;
Bumrah batting: 51% (32–70%) on 107; a pull gets no answer until the bridge (N-024).
**For the next v4 revision:** the honest range is about forty times wider than v2's (0.542
against 0.013), not twenty; and the prediction's menu row needs only the batter and k.

**For the paper:**
- Decisions: D-057
- Numbers: N-004 reproduced, N-024
- Evidence: E-028 (verified)
- Section it feeds: Method (N9 T1)

---

## Day 50 — 2026-10-26 — Pulled toward normal

**Learned:** shrinkage. A small record says little, so it starts from what is normal and
moves only as far as its balls allow: (his outs + the prior's) over (his balls + the
prior's). The prior comes from the other batters: their normal rate, and how much they
really differ. Their rates spread partly because they differ and partly by luck; take luck's
share away (the method of moments) and what is left says how hard to pull. Few balls: near
normal. Many balls: his own number.

```
 men's T20s, out-rate a ball      his own   pulled toward   pulled toward
                                            every batter    his place (the fix)
 1 out in 2 balls (A Faletar)     50.0%     6.1%            10.3%   (he bats in the tail)
 Bumrah batting, 12 in 107        11.2%     8.0%            10.4%   (tail)
 Kohli, 310 in 9,841              3.15%     3.18%           3.20%   (top)
```

**Built:** `domain/shrinkage.py` (the prior and the pull); `domain/stages.py` (four stages by
balls faced so far); `out_within` takes a prior, and `out_within_stages` gives each ball the
risk of its stage (one stage is Day 49's answer exactly); a derived table `ball_stages` (the
balls faced before each ball, on the whole innings); the repository's `records` and
`others_records`; the engine pulls toward the other batters in his format and gender, and by
stage when the question says how many balls he has faced. The menu row now needs the format.
**Tested:** 42 new tests, 594 in all. The plan's tests: 1 out in 2 balls comes out near 6.5%
on made-up batters, not 50%; on hand-made innings each ball's count is as counted (a wide
does not count, a no-ball does, a second innings starts again, a super over is left out);
Farhan's 44 balls by stage, by hand from the file (5, 10, 15, then 14 with the out), and his
middle overs start at stage 3, not 1. DuckDB's counts match balls.py's for every batter in
the fixtures. The fit finds a prior it was not told: made from 5% and worth 100 on 2,000 made-up
batters, it finds 4.93% and 96.8. Thirty-two deliberate mistakes were each caught in the end.
The first run missed one, a non-striker's run out counted as the striker's out: the fixtures
hold no such ball, so a test now makes one, and a batter retiring hurt on strike. Two more
were missed because a second check stood behind the first (as on Day 42); tests now pin that
the engine itself refuses first.
**Real data, first version** (a copy of the database, so yours is untouched until you
rebuild it): normal from every batter is 5.48% a ball in men's T20s, worth 139 balls; 1.66% in
Tests, worth 200. Kohli barely moved (16.4% to 16.8%). Bumrah batting moved a lot: 51% to 39%.
**The problem this showed (L-045):** "every batter" is mostly top-order batters, so a
tailender was pulled toward a risk that is not his. Like judging a goalkeeper's shooting by
the average of all players. In men's T20s the tail is out 9.22% a ball, the top 4.82%.
**The fix, the same day (D-059):** normal is for batters who bat where he bats: the top
(1-3), the middle (4-7) or the tail (8 on). A new derived table, batting_slots, says where
everyone batted in every innings: the order they came in, from the first ball they were seen
on at either end (on the first ball, the striker before the non-striker). His place is where
he faced the most balls. Hand-made innings test it: openers, a new batter after a wicket, one
seen only at the other end, a batter back after retiring hurt, a second innings starting
again. My first version sorted 23 million rows at once and ran out of memory on the real data;
the second finds each batter's first ball, then numbers only those: 438,336 places in seconds.
**Real data, with the fix:** Bumrah 47.7% (32.7–62.9%), near his own 51%; the tailender out
once in two balls, 9.9% for his next ball, not 5.9%; Kohli 16.8%, Tamim 16.4%, Kohli in Tests
30.1%, all as before. Batters in one part of the order differ less, so the top's prior is
worth 281 balls, every batter's 139. Each question takes 1-2 seconds. Your database needs the
two new tables: rebuild the derived tables once. Day 53 tests this prior against every
batter's, by the same rule as the stages.
**The surprise, for the trial:** "most at risk early" is true in Tests (2.32% a ball in the
first five, 1.38% after 30) but not in T20s, where the risk rises (5.04% to 6.42%): set
batters attack. Kohli in T20s: 14.1% just in, 24.3% after 30 balls, 17.7% with one risk.
Day 53 decides whether the stages predict better; the rule was written before (D-056).
**For the next v4 revision:** the prediction names its format; N9's range starts from a
prior fitted on the other batters in his part of the order (not Jeffreys); the stages and the
batting-place prior on trial.

**For the paper:**
- Decisions: D-058, D-059
- Numbers: N-025, N-026, N-027, N-028
- Evidence: E-029, E-030 (verified)
- Limitations: L-045 (found and fixed), L-046, L-047
- Section it feeds: Method (N9 T1)

---

## Days 51-52 — 2026-10-26 — What if another bowler bowled?

**Learned:** a what-if is a difference against a baseline: the chance he is out within his
next balls if Bumrah bowled, minus the chance if Shami did. Three records decide each side:

```
Kohli against everyone   (pulled toward top-order batters)  -┐
Bumrah against top-order batters (pulled toward bowlers)    -┼─ the odds rule: what to expect
their meetings (102 balls, 5 outs)  ── nudge it, as much as meetings matter ─┘
```

The odds rule (log5): Kohli's odds of being out are about 0.6 of normal, Bumrah's about 0.9,
so together about 0.54 of normal. Each replay draws one Kohli and both bowlers, so the difference is the
bowler alone, not luck; both overs are played with the same balls, for the pictures.
**Found on the way, and fixed (D-060):** how much do meetings matter? Day 50's method (the
spread, less luck's share) said meetings were everything: worth 7 balls. It was fooled. A
batter bats until he is out, so his balls depend on his outs, and that method assumes they
did not. Tested on made-up innings with a known truth: when meetings add nothing, it said 7;
maximum likelihood said 1,167. It also set Day 50's normal too low (1.47% for a true 1.7% in
Tests: good batters face more balls). So the prior is now fitted by maximum likelihood too:
top-order men in T20s are 5.22% a ball, worth 683 balls (Day 50 said 4.82%, 277). And a fit
that sees no difference at all now gives no answer: on the 11 batters of the fixtures it
would have pulled Farhan to a range of 27.6-28.0%, falsely sure.
**Built:** `domain/matchups.py` (the odds rule; how much meetings matter; 20,000 paired
replays; paired overs); `n9_t2.py`, the engine, on the real FactSource; the repository's
`pairs` (every batter against every bowler, by part of the order) and `person`; a fact's
pictures keep the other side (`versus`); the shrinkage fit by likelihood.
**Tested:** 27 new tests, 621 in all. By hand: the odds rule (10% against 8% at 5% normal is 15.5%; I first
wrote 14.8%, taking the odds of 10% as 0.1053, and the test caught me); a sharp bowler (8%)
against a mild one (2%) for a normal batter: 39.4% against 11.4%. Farhan's 44 balls bowler by
bowler, from the file; Shanaka's 17 balls to the top three (I guessed 18). DuckDB's pairs
count as balls.py does, for every batter and every bowler. Made-up meetings worth 50 are
found near 50; a field where meetings matter makes the engine listen (30 outs in 100 moved
the chance by more than 20 points). The Faith Check on the real engine: a wrong difference
fails, a range made surer fails, a range across zero must say "no detectable difference".
Nineteen deliberate mistakes were each caught in the end; one was missed at first (the two named bowlers left in the bowlers' own normal: too small to change an answer), so a test now checks who each prior is fitted on.
**Real data** (your database, read-only): meetings in men's T20s are worth a million balls,
the ceiling (they add nothing); in Tests 8,000 to 25,000. Kohli in T20s: Bumrah instead of
Shami, +0.0 points (-2.5 to +2.5); in the death overs, Bumrah instead of Chahal, -5.7 (-13.8
to +2.5); Smith in Tests, Anderson instead of Root, +5.0 (-1.9 to +11.7). Every range includes
zero: for one batter, the data can rarely tell two bowlers apart. Each takes 2-5 seconds. With
the new fit, Day 49-50's answers moved a little: Kohli 17.9%, Bumrah 46.0% (N-026).
**For the next v4 revision:** the matchup row (format needed, phase a filter); the odds rule
and meetings fitted by likelihood; the priors by likelihood.

**For the paper:**
- Decisions: D-060, D-061
- Numbers: N-025 (superseded), N-026 to N-028 updated, N-029 to N-031
- Evidence: E-031, E-032, E-033 (verified)
- Limitations: L-048 to L-051
- Section it feeds: Method (N9 T2); Results (matchups)

---

## Plan change — 2026-10-26 — An ML baseline, judged by the same test

**Asked:** should the result come from running an ML or DL model again and again? **Answered:**
N9 already runs a model again and again (20,000 replays); it is a statistical model, chosen
because the data holds who faced whom, not line or length, because it gives an honest range,
and because its answers can be checked by receipt. ML is worth taking up only if it predicts
better. **Decided (D-062):** after Day 53, on its exact split, logistic regression and
gradient-boosted trees predict the same thing from what the data held before each match
(records, format, phase, balls faced, place in the order, wickets, the chase). The rule is
written down on Day 53, before any model is fitted: better Brier score by more than its
uncertainty, calibration no worse, an honest range; otherwise ML is reported as a baseline.
Deep learning stays in CricShot, where the inputs are video. **Plan notes added:** Days 53, 54
and 150; E-034 planned. Nothing is built yet.

---

## Plan extension (learned models) — 2026-10-26 — 202 → 217 days

**Asked:** use ML, DL and transformers wherever possible, even only for comparison; think out
of the box; search for the best current methods. **Found by search:** no transformer trained
on ball-by-ball cricket, while football has event transformers that simulate matches and swap
players (Large Event Models, EventGPT, ScoutGPT); tabular transformers (TabPFN-2.5, TabICL);
small hallucination detectors (LettuceDetect, MiniCheck, HHEM-2.1); a small trained sorter beat
a zero-shot LLM in one test (91% against 69%); GLiNER and Qwen3 embeddings for names; DSPy for
prompts; transformer pose models usually more accurate than MediaPipe; PyTorch now trains on
Intel Arc GPUs. **Decided (D-063, D-064):** a new Phase 9c builds the ball model, a small
transformer trained on every ball, judged against N9 on the newest season by a rule written
now; and learned models are compared wherever a fair test exists, never making an unchecked
number (rule 10). **Added:** Days 125, 137, 152-160, 165, 172, 175 and 176; limitations
L-052 to L-056; evidence E-035 to E-043; CLAUDE.md's day numbers follow. Nothing is built yet.

**The mapping** (entries before this date use the old numbers):

| Old days | New days |
|---|---|
| 1–124 | unchanged |
| — | 125 (new: two pose models compared) |
| 125–135 | 126–136 |
| — | 137 (new: the bridge's distilled labeller) |
| 136–149 | 138–151 |
| — | 152–160 (new: Phase 9c, the ball model) |
| 150–153 | 161–164 |
| — | 165 (new: AI checker 3, a hallucination detector) |
| 154–159 | 166–171 |
| — | 172 (new: a small fine-tuned router) |
| 160–161 | 173–174 |
| — | 175–176 (new: small models for reading a question; DSPy prompts) |
| 162–202 | 177–217 |

---

## Plan extension (wording models) — 2026-10-26 — 217 → 218 days

**Asked:** does finished work need ML, DL or a comparison? **Answered:** the counting engines
(M1-M5), the exact checks (C1, C2, C5), the data pipeline, the receipts and the workload flag do
not: they have one right answer, and an ML injury chance is what L-003 forbids. N9 is already
compared (Days 54, 152-160). The word lists of C3, C4, C6 and C7 are worth a test: a word not
on a list slips past (L-019). **Decided (D-065):** Day 166 sets the lists against small
transformers that judge meaning (a DeBERTa-v3 NLI model; GLiNER for names), on the 8 lies and
the correct findings each rewritten five ways. A model joins the gate only as a second reader
that can stop a finding, never let one through, and only if it catches more without wrongly
stopping more. **Added:** Day 166; E-044; L-019 now names the test. Nothing is built yet.

**The mapping** (from the 217-day plan of earlier today):

| Old days | New days |
|---|---|
| 1–165 | unchanged |
| — | 166 (new: the word lists against meaning) |
| 166–217 | 167–218 |

---

## Day 53 — before the run — the pre-registration

`thesis/prereg/day53_calibration.md`, SHA-256
`1a7070c97c281a7bd2237afeedfb409ec322060d4381ccfa94741b872defff34`, written before any
calibration ran. The run script refuses to start if the file has changed.

---

## Day 53 — 2026-10-26 — Does 30% mean 30%?

**Learned:** calibration, the weather-forecast idea: on all the days a forecast says 70% rain,
it should rain on about 70% of them. The Brier score is the mean of (chance − what happened)²:
0 is perfect, always saying 50% scores 0.25. A reliability plot sorts the chances into ten
equal bins and sets each bin's mean chance against the share that happened; the calibration
gap (ECE) is how far, on average, the points sit from the diagonal. Uncertainty comes from
resampling whole matches, the same matches for every model, so the comparison is fair
(paired). And the rules come first: the pre-registration was written and fingerprinted
before anything ran, and the script refuses to run if it changes.
**Built:** the `before` filter (up to the day before; every menu row that takes `since` takes
it); `domain/scoring.py` (Brier, log loss, equal bins, ECE, the paired bootstrap, the trials'
rule); `domain/calibration.py` (the test moments, the 6-ball windows, five models fitted on
the train matches); the repository's `moments`; `thesis/scripts/calibration_day53.py`.
**Tested:** 31 new tests, 652 in all. By hand: Brier 0.04 for 0.2 and 0.8; a reliability plot
of 9 chances (I first gave the wrong bin 4 of them, and the test caught me: 9 cut in 2 gives the
first bin 5); the exact 6-ball chance for 4 outs in 50 balls, checked against 200,000 draws;
Kerman's median for Beta(4.5, 46.5), 0.4045 against Day 49's exact 0.4049. The database test
found a bug: a ball with no wicket came back as "None", not "false" (SQL's NULL).
Fifteen deliberate mistakes were each caught in the end. Three were missed at first: two because a test was too weak (no bin whose chances were too high; a rule tested exactly at the mistaken threshold), one because my runner had kept an older, harmless version of the mistake.
**The run** (2,110 matches, 538,159 test balls, three minutes; ledger lines for both runs):

```
per ball, all four kinds   Brier      gap      what it means
D his record alone         0.047443   0.0100   too sure of small records
A toward every batter      0.045677   0.0017
B toward his place         0.045655   0.0010   kept (rule 1): better by more than luck
C B with stages            0.045647   0.0015   not kept (rule 2): its edge may be luck
```

**A bug the results showed:** the first run's 6-ball windows had a gap of 0.27, far too big
for models this good per ball. My window code ended a window at the batter's own wicket, so
when he was out on his 2nd ball, the model was scored on a 2-ball chance for a wicket that
fell. The pre-registration says a window is cut short only by the innings ending or his
retiring. Fixed and run again; the per-ball results, which decide the trials, did not change.
Within 6 balls, B now gives 24.4% and 24.8% were out (gap 0.014); the number the engine shows
(the middle of its replays) 24.5% against 25.0%.
**Calibrated (rule 3), per ball and within 6 balls:** men's and women's T20s and men's ODIs,
yes; men's Tests, no (the gap is 13% of the mean chance, the rule allows 10%): said, not hidden.
**Also:** knowing the bowler (T2) adds nothing measurable per ball (Brier 0.046235 against
0.046232); men's T20 batters were out a little more often in the test year than before (the
game drifts, L-057); the engine itself, asked as of 2025-10-14, agreed with the run to 0.075
points.
**Decided (D-066):** the prior by batting place stays; the stages leave the engine (the next
commit) and wait as a baseline for Day 157. The ML baseline's rule, inputs and split are in
the pre-registration (section 7), for Day 54.
**For the next v4 revision:** the calibration result, with its rules; stages tried and not kept.

**For the paper:**
- Decisions: D-066 (D-056 not kept, D-059 kept)
- Numbers: N-032 to N-037
- Evidence: E-007 and E-045 (verified)
- Limitations: L-057 to L-060
- Section it feeds: Evaluation (calibration; the trials)

---

## Day 53 — after the commit — the stages leave the engine

**Re-run on committed code** (033b4b7): every result file came out byte for byte the same; the
ledger's new lines say `uncommitted_changes: false`. **Done, as rule 2 said:** `faced_so_far`
is off the prediction's menu, and the engine has one risk for the whole innings again; the
staged maths stays in `domain/` for Day 157's comparison, and the field stays so that old
questions can still be read back. The run script's engine check now asks the one-risk engine
when the menu has no stages (checked: 30 moments, largest gap 0.015 points). 649 tests pass.

---

## Day 54 — 2026-10-26 — Review day, M2: the engines on real data

**Learned:** two ML models in plain words. Logistic regression: each input gets a weight,
and the weighted sum is turned into a chance. Boosted trees: many small yes/no trees, each
fixing the last one's mistakes. Leakage, and how not to: a train ball's records come only
from matches before it, a test ball's from the train years only, and the score is the score
before the ball. Early stopping on a held-out year: grow trees until the validation year
stops getting better (78 rounds). And receipts must hold to the last digit.
**Built:** `infrastructure/ml_features.py` (6,285,863 balls with only what was known before
each, in 17 seconds; the rows are Day 53's, to the ball); `thesis/scripts/ml_baseline_day54.py`
(pre-registered, resumable, its models cached in `data/ml_cache/`); an exploratory script,
labelled so; `thesis/scripts/engine_report_day54.py`, the report M2 asks for.
**Tested:** 7 new tests, 656 in all; by hand, from the files: Pakistan 143 for 1 after 88
balls before Farhan's last ball; Shanaka's IPL record, 1 out in 3 balls, carried into his T20I
and nowhere earlier; Sri Lanka needing 216 off 120. Eight deliberate mistakes were each caught
in the end; two needed sharper tests first (a bowler's own match was only checked where the
test year hid it; a record's outs were never checked, only its balls).
**The ML baseline (pre-registered):**

```
per ball, 487,381 test balls   Brier      gap       the rule says
N9 (B), the engine             0.045882   0.00106
logistic regression            0.045729   0.00202   a baseline: calibration clearly worse
boosted trees                  0.045590   0.00151   parts 1 and 2 passed; part 3 to run
trees, question only (explor.) 0.045752   0.00166   decides nothing
```

The trees win partly because they see the match (score, wickets, balls left, the bowler),
which no question to the engine carries; given only the question, they still win, by about
half. **Decided (D-067):** the menu's questions stay N9's; the trees are the bar for the ball
model (Phase 9c), where a menu that can carry the match, and receipts for a learned engine,
are taken up; Day 157 pre-registers the question-only trees.
**The engine report:** M1 against published records: Cook's, Warner's and Kohli's Tests exact
(12,472 runs and 275 dismissals; 8,786 and 197; 9,230 and 197); Cook's ODIs one dismissal
short, and runs equal, so a duck is missing from the data; Smith's ODIs 132 runs and two
dismissals short, 151 innings with a ball faced against 154 published: gaps in the data, not
the counting (L-061). L-034: 1 of 150 real ranges ends within one step of zero. The receipts:
the first run confirmed 192 of 194. T2's two answers were off in their eighth digit, because
DuckDB returned the pairs in a different order each run and the sums came out in another
order. Ordered now, with a test: 194 of 194 (D-068).
**M2 reached:** the engines answer from real data, with honest ranges, receipts for every
number, calibration on a year they never saw, and a fair ML comparison.
**Still to run (yours):** the trees' honest range, 20 refits (about 15 minutes, resumable).

**For the paper:**
- Decisions: D-067, D-068
- Numbers: N-038 to N-042
- Evidence: E-026 and E-034 (verified), E-046 (verified)
- Limitations: L-034 updated, L-061 to L-063
- Section it feeds: Results (the engines); Evaluation (N9 against ML); Method (receipts)

---

## Day 54 — after the commit — the trees' honest range

**Learned:** two kinds of doubt. The trees' range asks "if I had learned from slightly
different matches, would my answer change?"; N9's asks "how sure am I about this batter?" A
new batter has few balls, so only the second is wide.
**Run on committed code** (c253075), twice. The first run reused the trees saved before the
pairs were ordered (D-068) and asked them about the ordered inputs: one number moved, the
men's Test gap of the trees, 0.00155 to 0.00163. Why: the likelihood search pins a prior to
about five digits, and the last moves with the order of its inputs (checked: the men's Test
bowler prior, inputs in four orders, 20.46450 to 20.46460 outs); trees cut sharply, so a
model fitted on the old inputs flips a few balls on the new ones (L-065). **Fixed:** the
cache keeps each model in a folder named after a fingerprint of its inputs (and of
scikit-learn's version), so a model fitted on other inputs is never reused (checked: the same
inputs give the same folder; one changed digit gives another). **The clean run** fitted
everything again: `ml_baseline.csv` and `ml_exploratory_day54.md` came out byte for byte as
committed; one bootstrap end moved in its sixth decimal (−0.000493 to −0.000492).
**The rule's third part (N-043):**

```
his train balls   test balls   the trees' range   N9's range   (points, middle 95%)
under 100           67,064        1.405              4.522
100 to 999         198,688        0.985              3.008
1,000 or more      221,629        1.498              1.358
```

Met: every test ball the engine answers has a range from the 20 refits, so the trees pass all
three parts of the rule. **D-067 stands:** they still need the match, which no question
carries. The refits keep each batter's own record as it is, so the trees look surer about a
new batter than anyone can be (L-064); a learned engine's range must carry both doubts
before it gives receipts (Day 159).
**Re-run on committed code** (a7e5261): every result file came out byte for byte the same,
the models and refits loaded from their fingerprint's folder; the ledger's new lines say
`uncommitted_changes: false`.

**For the paper:**
- Decisions: D-067 (status)
- Numbers: N-043
- Evidence: E-034 (the honest range verified)
- Limitations: L-064, L-065
- Section it feeds: Evaluation (N9 against ML); Method (reproducibility)

---

## Plan change — 2026-10-27 — N9 and ML, mixed

**Asked:** can the statistical model and the ML model be used together, to make a better
one? **Answered:** yes: a mix (an ensemble) helps when two models make different mistakes,
and the trees already take N9's batter rate as one input, so they are a light mix already.
**Decided (D-069):** Day 157 adds three mixes of N9 with the question-only trees (only those
can answer a question, which carries no match):

```
question ─► N9 ─────────────► 4.0% ─┐
                                    ├─► mix ─► one chance
question ─► trees (question) ► 5.0% ─┘

1. averaged          (4.0 + 5.0) / 2 = 4.5%, nothing learned
2. stacked           a small model learns how much to trust each, on the validation year
3. N9 plus a fix     trees start from N9's 4.0% and learn only the correction
```

The third keeps N9's Beta curve for its range, so it carries the batter's doubt (L-064).
Fixed today, before any mix is tried; written into Day 157's pre-registration; judged by
Day 54's rule; all three reported, none picked after (L-066). The trees' starting score
needs LightGBM, which scikit-learn's trees are modelled on: a new install on Day 157.
**Plan notes added:** Day 157; E-047 planned; Wolpert (1992) and Breiman (1996) in the
related work. No new day: 218 days still. Nothing is built yet.

**For the paper:**
- Decisions: D-069
- Evidence: E-047 (planned)
- Limitations: L-066
- Section it feeds: Evaluation (N9 against ML)

---

## Day 55 — 2026-10-28 — A flowchart that runs

**Before the exam is locked (D-070):** the exam is now written by four friends only; the
user neither writes nor reads it, and it is locked before Day 67, the first real answer.
Day 55's stubs answer nothing, so they are built meanwhile.
**Learned:** LangGraph in four words. The *state* is one shared notebook; a *node* is a
function that reads it and returns only the pages it changed; an *edge* is an arrow; a
*reducer* says how two writes to the same page are joined. And one more: an arrow from a
list of nodes waits for all of them (a join). Checked on a tiny graph:

```
two separate arrows into dna:  long1, short, dna, long2, dna   dna runs twice, once too early
one arrow from a list:         long1, short, long2, dna        once, after both
two nodes side by side, no reducer on their page:   InvalidUpdateError
```

**Built:** `application/graph/`: `state.py` (`GraphState`: the question, the clip, `visited`
with `operator.add` as its reducer, the answer); `nodes.py` (all 27 nodes of the v4 figure
as stubs that only sign `visited`, each named after its function: 11 before the agents, the
12 agents and the Explainer, then the Faith gate, N12 and N13); `build.py` (every arrow of
the v4 figure that is not a branch: the clip and the question read side by side, Shot DNA
waiting for all three of its inputs, both retrievers before both engines, every agent for
now, the Faith gate waiting for all 13). The branches come on their own days (56, 74, 75,
118). `scripts/draw_graph.py` draws the graph from the code: `docs/graph/day55.md`.
`notebooks/graph_walkthrough.ipynb` only imports the graph: it draws it part by part from
the real graph's arrows (the clip, the question, the evidence and the engines, the router
and the agents, the checks and the answer; each new part in yellow; 4, 8, 14, 29, then all
45 arrows), then prints one question's path, node by node. The code stays in `.py` files,
where it is tested and its changes are readable. Installed: langgraph 1.2.18, jupyter, ipykernel.
**Tested:** 7 new tests, 663 in all: it runs end to end and passes the question on
untouched; 13 agents, 27 nodes; every node runs exactly once; each named after its
function; the arrows are exactly the v4 figure's, written out by hand; no node runs before
the ones it waits for; the picture names every node. Seven deliberate mistakes, all caught:
the reducer removed, Shot DNA's join split into three arrows, one arrow missing, the
Explainer left out, the answer never written, the checks started before the agents
finished, a node rubbing out the question. **My mistake:** I said 28 nodes; the test said
27, and the test was right.

**For the paper:**
- Decisions: D-070
- Section it feeds: Implementation (the graph); Evaluation (the locked exam)

---

## Day 56 — 2026-10-29 — The first fork in the road

**Learned:** a *conditional edge*: a small function looks at the notebook and says where to
go next (`routes.clip_or_text`). A *deferred* node waits until every node still running
has finished. And the *run context*: what the nodes are given, passed in when the graph
runs, not written in the notebook. Checked on a tiny graph first (langgraph 1.2.18).
**Built:** the entry branch, as in the v4 figure: with a clip, the video and the question
side by side; without one, only the question. Shot DNA (N6) became deferred: Day 55's list
join waited for all three of its inputs, and without a clip two of them never come.
`application/graph/context.py` (`GraphContext`: the names N3 knows); `routes.py`; N3 made
real, the first node that does its job: `domain/reading.py` reads a question by rules with
the Faith Check's gazetteer: names, shots, phases, pace or spin; a name after "against" or
"vs" bowls, and one after "or" keeps that side; a shot said second is the other shot;
digits before "balls" are k; the format words of D-047; "women". A name two players share
stays empty, never a guess. N3 refuses to run without its context. The state has a
`subject` page. Decided in D-071; its limits in L-067.

```
"Kohli against Bumrah or Starc in ODIs, cover drive or pull?"
  -> player V Kohli, bowler JJ Bumrah, other bowler MA Starc, ODI, Cover Drive or Pull
with a clip: 27 nodes run          without: 23 (the four video nodes skipped)
```

**Tested:** 14 new tests, 677 in all (11 for the rules; the graph's for both paths, N3's
subject, the context, and which arrows are branches). Ten deliberate mistakes; nine caught
at once. **Missed:** "T20I read as T20": the test tried "T20Is" but never "T20I". Fixed with
a test, then caught. One test was sharpened before the run: "a name said twice" only tried a
batter, who has one slot anyway; now a shot and a bowler said twice. Picture:
`docs/graph/day56.md` (the branch dotted); the notebook runs both paths and reads your own
question.

**For the paper:**
- Decisions: D-071
- Limitations: L-067
- Section it feeds: Implementation (the graph, N3)

---

## Plan change — 2026-10-29 — CricShot hands over its whole agent

**Asked:** update Phase 8 to match CricShot's note, `cricshot-improve/notes/to_cricketmind_phase8.md`
(read only; nothing in that repository was changed). **The change (D-072):** CricShot will not
hand over one classifier but its whole shot-classification agent, used as the N2–N5 node:

```
clip -> detect and crop -> quality check -> fast model
           confident -> answer
           unsure    -> experts side by side -> weighted vote -> explain -> answer
```

It takes the raw clip, so the frame picking and the batter crop now happen inside it, and it
answers with the label, its confidence, the top 3, a status (`ok`, `low_confidence`,
`cannot_classify`), the models asked and what each said, and the frames that mattered. Not
TorchScript: weights plus model code, or `torch.export`.
**Phase 8, day by day:** 112 imports the frozen package (weights in the git-ignored `models/`,
checksums committed, dependencies pinned); 113 the device helper, and the agent must run on
both machines; 114–115 no longer rebuild frame picking and the crop: 114 teaches subgraphs,
with N1 only taking the clip and a stub agent wrapped in N2–N5's place, and 115 turns the
agent's answer into CricketMind's terms and refuses a label it does not know; 116 parity of
the agent run inside CricketMind against the package's own record; 117 a thin adapter; 118
the status gate with no blind retry (the agent's own route is the retry), and
`cannot_classify` as a new honest exit; 119 the agent as a subgraph node, end to end; 121 pose
on the frames the agent names, sharing its pose expert's keypoints when it ran one with the
same pose model; 125 says the posture measurements stay CricketMind's own; 127 also shows
which experts were asked and whether they agreed. Section 3's bridge rule now names the
package. **Filled in or tightened here, beyond the note:** what Days 114 and 115 build (the
note left them as "only wrap the agent"); the probabilities match exactly on the machine the
parity record was made on and within the agent card's tolerance on the other, since XPU and
CUDA round differently; the pose expert's keypoints are shared only when it ran (not for
clips the fast model was sure of) and only if it uses N2b's pose model. Also: D-012
superseded, D-010's classifier retries dropped, L-068 (CricketMind now runs CricShot's
code), two code comments. No new day: 218 days still.
`CLAUDE.md` now says the same: v3 never imports from CricShot's repository; the only bridge
is the frozen agent package handed over on Day 112 (the user's choice). **Settled with
CricShot** (its note re-read, updated the same day): "the frames that mattered" are not
enough for pose, so the agent also returns the batter track: every frame the crop step
kept, numbered from 0 as OpenCV decodes the raw clip before dedupe, with its crop box in
original pixels and the 15 classifier frames marked; pose runs on the original frames
inside those boxes, not on the 224 px crops; the agent card holds only the picking rule.
Days 114 (a frame reader with the agent's numbering), 115 (the track checked), 116 (the
track and the reader in the parity test), 120 and 121 (pose over the track) follow it.
**Added after (the user's choice):** Day 113 now also checks the agent's memory and speed:
all its models fit on the 8 GB RTX 3070, or its experts run one after another, and an
unsure clip is answered within a time limit written down before timing it on both
machines. Day 112 notes each model's weights licence.

**For the paper:**
- Decisions: D-072 (D-012 superseded; D-010 updated)
- Limitations: L-068
- Section it feeds: Method (perception), with no accuracy figures

---

## Day 57 — 2026-10-29 — A door for the language model

**Learned:** a *local* language model runs on this machine through Ollama: no internet, no
fee, and the question never leaves the computer. It writes text one piece at a time; with a
*JSON schema*, Ollama only lets it write JSON of that shape. *Temperature 0* means always
the likeliest next word, and a fixed *seed* the same dice, so a question asked again should
get the same answer. And the lesson of the day: **a schema fixes a reply's form, not its
truth.**
**Built (D-073):** in `application/ports.py`, the `LLM` port (`answer(system, prompt,
shape)`), `LLMError`, `read_reply` (every reply checked against its Pydantic shape) and
`FakeLLM` (scripted replies, checked the same way; it can fail on purpose).
`infrastructure/ollama_llm.py`, `OllamaLLM` with the official `ollama` client (0.6.3):
temperature 0, seed 42, `think=False`, the model always named; Ollama not running or a
model it does not have becomes an `LLMError`. `scripts/ask_llm.py` asks a model to read
four questions into a toy shape. Installed: `ollama`. Ollama 0.40.13; qwen2.5:7b
(845dbda0ea48) and qwen3:8b (500a1f067a9f), on D:.
**The run by hand** (yours, the GPU free; 4 questions, a toy shape, not a measurement):

```
                                     qwen2.5:7b                      qwen3:8b
Kohli, 6 balls, T20 powerplay, pace  format "T20 powerplay against   format "T20 powerplay"
                                     pace"
Babar Azam, strike rate, ODIs        right                           format "ODIs"
Bumrah or Starc vs Smith, Tests      player Bumrah, bowler "Stern"   player Bumrah, bowler Bumrah
What is LBW?                         the word "null" three times     all empty: right
first question 13-15 s (the model loading), then about 1 s each
```

Every reply fitted the shape, and most were wrong somewhere: a made-up name ("Stern"), a
bowler in the batter's place, a format with words stuck on. So N3 never trusts the model:
on Day 58 its shape has allowed values (the formats of D-047, the phases, pace or spin), a
field for each role, and every name is looked up in the register (L-069).
**Tested:** 11 new tests, 688 in all: a reply that fits; five that do not (words, a missing
field, a wrong type, a number nobody asked for, nothing); the fake in order, checked,
failing on purpose, running out; what the adapter sends; its reply checked; no such model
and no server as `LLMError` (one test against a real client on a closed port). Ten
deliberate mistakes, all caught. One promise softened: the adapter's comment said the same
question *gets* the same answer, which was never checked; now it *should*.

**For the paper:**
- Decisions: D-073
- Limitations: L-069
- Section it feeds: Implementation (the LLM port)

---

## Plan change — 2026-10-29 — Which local model? A test decides

**Asked:** use qwen2.5:7b or download a better model? **Answered:** qwen3:8b is newer and,
by most reviews, follows a JSON schema better; it is 5.2 GB, fits the 8 GB RTX 3070, and is
downloaded (D:, beside qwen2.5:7b). But reviews disagree, and Day 57's run by hand was four
questions. **Decided (D-074):** Day 59, after comparing the two adapters with qwen2.5:7b,
compares the two models with the adapter that stays, on the same 30 example questions
(90 wordings), prompt and schema; the score is fixed first (wordings read exactly right);
the better model stays, a tie keeps qwen2.5:7b. Both stay installed until then. No new day:
218 days still.

**For the paper:**
- Decisions: D-074
- Section it feeds: Implementation (the local model)

---

## Day 58, part 1 — 2026-11-01 — The model reads, the code checks

**Split:** Day 58 is three jobs, done and committed one at a time: (1) N3 reads with the
model and every box is checked; (2) the agentic search for shared names, and the ground and
team registers; (3) the second adapter, LangChainLLM, and the runs by hand with both.
**Learned:** a form with *allowed values* makes some mistakes impossible to write: the
format's box takes only T20I, T20, ODI or Test, so "T20 powerplay against pace" cannot be
sent. And a model's box is never trusted because it fits: it must be in the question.
**Built (D-075):** `application/reader.py`: `QuestionForm`, twenty boxes, one per subject
field, allowed values where the data has them and patterns for years, seasons and days;
the system prompt (the batter, the bowler and the other bowler explained, with one example);
`read_question`: the model fills the form, a reply that does not fit is asked again once
with the reason, and a second failure (or no model) reads by the rules. Then the checks,
in `domain/reading.py`: `appears_in` (a name, word for word, in the question), `says_number`
(digits, or words up to twelve), `says_digits` (every digit run of a season or year),
`says_innings` ("first", "2nd", "chasing"), `says_date` (year, month and day); and the
`Reading` it returns: the subject, and what could not go in it (`unknown`, `unsure`,
`not_in_question`, `not_looked_up`, `notes`). Names are looked up with Day 33's
`find_players`: one player kept by his register name, nobody "unknown", several asked back.
A team or ground with no gender is men's, with a note (D-046). `GraphContext` now holds the
model and the register; N3 writes `subject` and `reading`. `scripts/read_questions.py` for
the run by hand.
**Found in the real register** (13,741 players, read-only): "Kohli" matches 6 players,
"Smith" 56, "Mendis" 12; "Bumrah", "Starc" and "Babar Azam" one each. Part 1 never guesses,
so it asks "which Kohli?", although Virat Kohli has by far the most matches: part 2's job
(L-029).
**Tested:** 23 new tests, 711 in all. The fake model's replies are Day 57's real mistakes:
"Stern" for Starc is left out; "T20 powerplay against pace" does not fit, so the model is
asked again with the reason; the word "null" is not a name; a phase, pace and a format the
question never said are dropped; twelve balls when it said six; "since 2020" when it said
2019. Also: a fuller name settles a shared one ("Kamindu Mendis"); twice wrong reads by the
rules; Ollama down reads by the rules; men's by default only for a team or ground. Fifteen
deliberate mistakes, all caught (one run stopped on a mistyped mutation, nothing changed;
rewritten and run again in full). Limits of the checks: L-070.

**For the paper:**
- Decisions: D-075
- Limitations: L-070
- Section it feeds: Method (reading a question); Implementation (N3)

---

## Day 58, part 2a — 2026-11-01 — Which Smith? A search that checks every step

**Split again:** part 2 became 2a (names) and 2b (grounds, teams, and the register id for a
name several players have word for word). Added on the user's word (L-070): close
spellings, more number words, and questions back for "the next over" and a day with no
year.
**Learned:** *agentic retrieval*: search, judge what came back, search again. Here the
model may only point: at a fuller name in the question, or at the words that show which
player. The code checks each pointing, so the model never decides.
**Looked at first** (the real register, read-only): how lopsided shared names are.

```
Kohli   V Kohli 837 matches, A Kohli 41       20x   kept, and said
Babar   Babar Azam 510, Babar Hayat 177       2.9x  asked, unless a clue settles it
Mendis  BKG 402, PHKD 165                     2.4x  asked
Smith   SPD 574, DR 319                       1.8x  asked
Rashid  AU Rashid 550, Rashid Khan 400        1.4x  asked
```

So the rule: kept only at five times the next one's matches (`MOST_PLAYED_BY`, a design
parameter). And spellings: "kholi" finds the Kohlis, "bumrha" Bumrah, "smtih" Smith, in a
quarter of a second; "jaddu" nothing.
**Built (D-076):** `Player` gains who he is: sides (most played first), formats (T20I for
a T20 between international sides, D-047), first and last year, gender, loaded from
`people` and `matches` (0.4 s for 13,741 players). In `domain/names.py`: `Clues`,
`prefer_by_clues` (a clue that fits nobody is set aside), `clearly_most_played`,
`close_spellings`, `clue_fits` (a side at the start of a word, or a year of his career),
`describe` (never a statistic). `application/resolver.py`: `find_player`, the search: look
up; narrow by clues; the clearly most-played; the model's fuller name or its pointed
clue, each checked; at most three look-ups; then ask, or offer spellings, or unknown. The
reader checks the values first, so only checked values can be clues, then finds the
people. `AskValue` asks back "the next over" (his next 6 balls?) and "19 November" (which
year?). Balls in words up to thirty ("twenty four"). The run-by-hand script shows all of
it.
**Tested:** 31 new tests, 742 in all. The fake model searches again with "Kamindu Mendis"
(found in two look-ups); its fuller name not in the question is not searched; its pick
stands on "The Australian" for SPD Smith, and falls with a clue not in the question, one
that fits two players (2012), one that does not fit him, or an id it was never shown;
three look-ups at most, the fourth reply never needed; a failing model leaves it to the
user. A side the model made up is no clue. Fourteen deliberate mistakes; thirteen caught.
**Missed:** a clue matched by any letters, not a word's start: no test had a side hidden
inside another word. Cricket has one: Oman, inside "woman". Fixed with a test, then caught.
**Still to do (part 2b):** five players are called "Imran Khan" word for word; once one is
told apart, the subject must carry his register id, and the engines and C6 must read it.
Until then the engine refuses the name, and no number is given.

**For the paper:**
- Decisions: D-076
- Limitations: L-029 and L-070 updated
- Section it feeds: Method (reading a question); Implementation (N3)

---

## Day 58, part 2a — after the run by hand — three names it got wrong

**The run** (yours: qwen3:8b, the real register, eight questions): Kohli read as V Kohli,
"by far the most-played of 6"; "Australia's Smith" as SPD Smith, "the only one of 56 the
question's clues fit", and the model's own `phase=death` dropped as never said; "Would
Bumrah or Starc get Smith out sooner in Tests?" asked "which Smith?" over 7 (56 narrowed by
Tests); "Kholi" offered V Kohli first; "the next over" asked as "his next 6 balls?"; Mirpur
and India kept as written for part 2b. About 3 s a question after the first (13 s, the model
loading). **Wrong, and fixed:**

```
"pace" in a bowler's box   -> searched as a name, "U Peace" offered     a cricket word is not a name
"Kamindu Mendis"           -> unknown: his K is his third initial       a given name + the surname
"Rohit Sharma" (my check)  -> two players registered so (7, 5 matches)  searched with the whole name
                              hid RG Sharma (785)                        too; the 5x rule then picks
                                                                         RG Sharma, and says so
```

The register had the answer all along: "Pasqual Handi Kamindu Dilanka Mendis", "Rohit
Gurunath Sharma". The third was not in the run: looking for the second, "Rohit Sharma"
gave two obscure players and not the one anyone means, a Day 33 rule (the exact name won).
**Tested:** 3 new tests from the three real cases, 745 in all; each fix broken on purpose,
each break caught. D-076's status records them.

**For the paper:**
- Decisions: D-076 (status)
- Section it feeds: Implementation (N3)

---

## Day 58, part 2b — 2026-11-01 — One ground, one name

**Split again:** grounds now (2b); teams, and the register id for a name several players
have word for word, next (2c).
**Looked at first** (read-only): L-028 named Chinnaswamy's three names; the data has more,
and a first rule went wrong both ways. On the ground's name and the city field alone it
joined "ACA Stadium" in Mangalagiri with the one in Barsapara (Guwahati) and Palam with
Palam II, and kept Kensington Oval in three pieces: Cricsheet files it "Bridgetown" with
the island as its city, and "Barbados" with the town. **The rule that held:** one ground
when the name agrees letter for letter and the names share a place (a word after the comma
or a city its matches give), renamed cities mapped. Lord's (London) and Lords (Bermuda)
stay apart; so do the County Grounds of Taunton and Bristol. A short list, checked by hand,
for what no rule sees: Feroz Shah Kotla is the Arun Jaitley Stadium, the PCA Stadium the IS
Bindra Stadium, Daren and Darren Sammy one, and Mirpur's ground under "Sher-e-Bangla
National Cricket Stadium" (nine in all). Kept apart on purpose: the Narendra Modi Stadium,
built where the Sardar Patel Stadium stood. **On the real data:** 711 names, 654 grounds, 41
of them with more than one name, every group checked by eye.
**Found:** Mirpur's "Sher-e-Bangla" match is a men's ODI of 25 May 2021, so N-022
(Bangladesh's ODI win share at Mirpur, 98 matches) was one match short.
**Built (D-077):** `domain/grounds.py` (`same_grounds`, `places_of`, the hand list, `Ground`,
`find_grounds`, `describe_ground`); `pipeline/grounds.py` (`merge_grounds`, run in the build
right after `match_venues`; `load_grounds`); N3 looks the ground up: one kept, several the
clearly most-played or asked, none unknown; a ground named with no gender is men's. The
graph's context holds the grounds; the run-by-hand script loads them.
**Bug found by a test:** "Mumbai" found only the DY Patil Academy, because "Mumbai" was in
its name ("Dr DY Patil Sports Academy, Mumbai"), and a name beat a place. Now the part
before the comma is the name, the rest are places: "Mumbai" finds Wankhede too, and asks.
**Tested:** 20 new tests, 765 in all, each case from the real data. Eleven deliberate
mistakes; nine caught. **Missed:** "a place before a name" (no test had a word that is one
ground's name and another's place: Melbourne, the MCG and the Junction Oval) and "the build
forgets to merge" (no test built the whole data with two names for one ground; now one
fixture match is filed "Lords, London" beside "Lord's, London"). Both tests added; both
caught.
**Yours to run:** the derived tables built again (the merge is in the build), then the
engine report again: N-022 changes by one match, and its receipt with it.

**For the paper:**
- Decisions: D-077
- Limitations: L-028 updated
- Section it feeds: Data (cleaning); Implementation (N3)

---

## Day 58, part 2b — the data built again

**Run** (yours, on 0a8db97): the derived tables built again, the merge in the build:
654 grounds, as on the check (711 names before). Then the engine report again: 194 of 194
receipts confirmed on the new tables, and exactly one line changed: N-022, Bangladesh's
ODI win share at Mirpur, from 0.4898 of 98 to 0.4949 of 99. The missing match, filed under
"Sher-e-Bangla National Cricket Stadium", was a win. Every other number in the report came
out the same, so the merge moved nothing it should not have. N-022 updated (49.5% of 99).

**For the paper:**
- Numbers: N-022 updated
- Section it feeds: Data (cleaning)

---

## Day 58, part 2c — 2026-11-01 — Which team, and which Imran Khan

**Looked at first** (read-only): 404 team names. Renamed franchises: Delhi Daredevils
(2008-2018) and Delhi Capitals (2019 on), Kings XI Punjab and Punjab Kings, Royal
Challengers Bangalore and Bengaluru, Rising Pune Supergiants and Supergiant. Near names to
keep apart: the domestic "Delhi" and "Punjab", "MI Emirates" and the United Arab Emirates.
The engines compare team names exactly, in several SQL shapes and in the winner checks.
**Decided (D-078):** a renamed team is counted under the name it is asked by, and the
reading says so (L-071), rather than joined: "Delhi Capitals" means 2019 on to some, the
whole franchise to others. **Found by trying:** the whole team name first answered
"Sunrisers" with an English women's side named exactly that (76 matches), not Sunrisers
Hyderabad (211), and "Delhi" with the domestic team: the "Rohit Sharma" trap again. Now
the whole name and every name with the words are found together, and the five-times rule
keeps "India" (1,353 against 37) or asks ("Sunrisers", "Delhi").
**Built:** `domain/teams.py` (`Team`, sixteen nicknames checked by hand, the renamed teams,
`find_teams`, `other_name`, `describe_team`); `pipeline/teams.py` (`load_teams`); N3 looks
up the team and the opposition (one kept, several the clearly most-played or asked, none
unknown; a renamed one noted; a team named with no gender is men's; a team found is a clue
for the players). The `not_looked_up` list is gone: everything is looked up now. **The
register id (L-031, done):** a player whose name another has word for word goes into the
subject by his id, with a note; `find_person` takes an id; C6's name list keys him by his
id, his name among his ways (`shared_names`, `register_name`).
**Tested:** 15 new tests, 780 in all. One gap found before the run: every gender test also
named a ground, so a break in "a team alone is men's" would have hidden behind it; a check
added. Eleven deliberate mistakes, all caught.
**Still on Day 58 (part 3):** the second adapter, LangChainLLM, behind the same port, and
the runs by hand with both.

**For the paper:**
- Decisions: D-078
- Limitations: L-071 new; L-031 done
- Section it feeds: Implementation (N3); Method (reading a question)

---

## Day 58, part 3 — 2026-11-01 — A second door, and the same answers

**Built:** `infrastructure/langchain_llm.py`, `LangChainLLM`, behind the same `LLM` port
(D-024): LangChain's own way of asking for a form (`with_structured_output`, the JSON
schema, `include_raw`), its raw reply checked by our `read_reply`, exactly as OllamaLLM's.
Installed: langchain-ollama 1.1.0. **Checked, not assumed:** the request LangChain builds
was read before any run: the same form, `think` false, temperature 0, seed 42; it streams
the answer, and the form is bound in its chain. **Found, and fixed:** LangChain streams, so
Ollama not running raised httpx's `ConnectError`, not a `ConnectionError`; and a timeout in
either adapter is httpx's too. Both would have crashed N3 instead of reading by rules; both
adapters now turn every httpx error into an `LLMError` (D-073 status). `scripts/compare_
adapters.py`: the same five questions through both. The Day 58 picture: `docs/graph/day58.md`
(the graph itself unchanged since Day 56).
**Tested:** 7 new tests, 787 in all (LangChain's form, words and checked reply; its own
settings; no model, no server, a refused stream, a timeout; LangChain against a real closed
port). Eight deliberate mistakes, all caught.
**The run by hand** (yours; five questions; a first look, not Day 59's score):

```
                                   qwen2.5:7b                       qwen3:8b
both adapters read the same        5 of 5                           5 of 5
Kohli, within 6 balls, T20 pp      all of it                        k missed
Australia's Smith, within 6, Tests all of it                        k missed
Kamindu Mendis vs spin since 2022  the form failed twice: rules,    PHKD Mendis, since 2022;
                                   so only "spin"                   "spin" missed
India at Mirpur; Delhi Capitals    right                            right
```

The two doors give the same answers, as D-024 expected: same request, same model. The two
models do not: qwen3:8b keeps leaving out the number of balls; qwen2.5:7b once could not fill
the form at all, and the rules took over as designed. Neither is clearly better on five:
Day 59's 90 wordings, with the rule written first, decide (D-074). The 13-14 s of the first
question is the model loading, paid by whichever door asks first, not a door's speed.
**Day 58 done:** N3 reads with the model and checks every box (part 1); finds players by a
search that checks every step (2a); one ground, one name, in the data (2b); teams, renamed
ones said, and a shared name by its register id (2c); a second adapter (3).

**For the paper:**
- Decisions: D-024 and D-073 (status)
- Section it feeds: Implementation (the LLM port, N3)

---

## Day 59, part 1 — 2026-11-01 — What kind of question, and "I read this as"

**Split:** part 1, the kinds, the read-back and the honest decline; part 2, the 90 practice
wordings, the scoring rule written first, and the two fair tests (D-024, D-074).
**Built (D-079):** `domain/kinds.py`: the five kinds, and `kind_by_rules` for when no model
reads (a clip; injury, money or private-life words; a law word with nobody named; "will",
"chance", "within", "next"; else stats). The form gains a `kind` box with only those five;
a clip makes any question video, and video without a clip is said. `domain/readback.py`:
`read_back` ("I read this as: a prediction: V Kohli, out within 6 balls, T20, the powerplay,
against pace."), then what is asked back and who is unknown, a register id read back as
who he is; and `cant_check_answer`, what cannot be said and what can be asked instead. The
graph: a branch after N3, the v4 figure's decline arrow; a cant_check question goes straight
to N13 and nothing in between runs. N13 starts every answer with the read-back.
**My mistake, found by a test:** I also built a branch after Shot DNA for a declined
question that came with a clip; the second test showed it could never run, since a clip
makes the question video. Removed: one arrow, not two.
**Tested:** 17 new tests, 804 in all. Twelve deliberate mistakes; eleven caught. **Missed:**
"a law word alone makes it a rules question": my test asked "How many wides…", and the word
list has "wide", so the rule was never reached. Rewritten with "lbw", with Kohli and with
nobody; caught.

**For the paper:**
- Decisions: D-079
- Section it feeds: Method (five kinds; honest decline); Implementation (N3, N13)

---

## Day 59, part 2 — before the run — the readers' test, pre-registered

`thesis/prereg/day59_readers.md`, SHA-256
`af1d59d002f00bf667d627c4098f6bf7b7c0141689da5421485fa840499ecd45`, committed before any model
reads the set. The practice set, `thesis/practice/day59_readings.jsonl` (SHA-256
`ff50793238791582acb04b299e3ba8ef9dec58cdcc30399d208733b3227f00d6`), written by
`thesis/scripts/practice_day59.py`: 30 questions, 6 of each kind, 3 wordings each, never the
exam's, each with its expected reading and the form a perfect model would fill. **Checked
first:** the perfect forms through the real reader and registers give all 90 expected
readings, so a wrong reading in the run is the reader's, not the set's. The score: exactly
right, the kind and the whole subject. Adapters with qwen2.5:7b first, then the models with
the door that stays; ties keep OllamaLLM and qwen2.5:7b; a gap of 9 or fewer wordings is
within luck and will not be claimed as a difference. The rules reader is scored beside
them, deciding nothing. `thesis/scripts/readers_day59.py` checks both fingerprints, keeps
every reading in `data/day59_runs/` as it is made, and writes the results and the ledger.

---

## Day 59, part 2 — 2026-11-01 — The readers' test

**Run** (yours, on 45266fd, the pre-registration committed first; 21 minutes; ledger:
uncommitted changes false). Exactly right, the kind and the whole subject, of 90 (N-044):

```
the rules                  35   38.9%
OllamaLLM    qwen2.5:7b    58   64.4%
LangChainLLM qwen2.5:7b    60   66.7%   the door that stays: the rule; within luck
LangChainLLM qwen3:8b      43   47.8%   qwen2.5:7b stays: 17 apart, more than luck
```

**Decided by the rule (D-024, D-074):** LangChainLLM is N3's door and qwen2.5:7b its model
(digest 845dbda0ea48); qwen3:8b may be removed. The doors' gap is luck, as section 5 said
it would be: they differ on two wordings, one where OllamaLLM's reply failed twice and the
rules took over, one where the same request came back with another kind. The models' gap
is not: qwen3:8b missed the number of balls 13 times.
**Looked at after, to explain (deciding nothing):** the commonest mistake, for every model,
is the kind. Of 18 cant_check wordings qwen2.5:7b read 14 as stats and 3 as predictions, so
"Is Kohli injured?" would not take the honest decline (L-072). Smaller: "right now" read as
right-handers; by rules "How" and "leaning" read as the players JM How and JA Leaning
(L-073); all three wordings of "Kohli's average against Australia since 2020" failed the
form twice and fell to the rules (why, the run did not keep: the next run should keep the
reason); Rashid Khan once read as the batter; the number of balls missed twice; the two
sweeps read in the other order.
**Not done, on purpose:** fixing these and scoring the fixes on these 90. They chose the
reader; tuned on them, they would only measure the tuning. The fixes go in next, measured
on new questions.

**For the paper:**
- Numbers: N-044
- Evidence: E-048 (practice questions; the exam gives the paper's numbers)
- Decisions: D-024 and D-074 (decided)
- Limitations: L-072, L-073
- Section it feeds: Implementation (N3's reader)

---

## Day 59, part 3 — before the fixes — a fair test of them, set up first

**Asked:** can the reader do better than 60 of 90, and can the honest decline be fixed? And
better than a word list? **Answered:** the menu itself: the form asks which of the 22
measures the question wants, or none; none means nothing can check it (D-080, planned).
**The order, for fairness:** 30 new questions (90 wordings, none from the first set),
written and fingerprinted before the fixes are coded (`thesis/practice/day59b_readings.jsonl`,
SHA-256 `956994847959b1d51646b36b8196e8b61f9e910022e2448a22867156be5cafec`; all 90 reachable
by a perfect form through the current reader); the rule written first
(`thesis/prereg/day59b_fixes.md`, SHA-256
`d05c277c5a7c3ca30bf00d34e6ef962d40570af8a897706efd36c973001d94c1`): the fixed reader stays
only if it reads more wordings exactly right than the reader before, on this set. One group
asks for a number no engine counts (Kohli's ODI centuries), expected to be declined; it is
reported apart. `thesis/scripts/readers_day59b.py` runs a stage (before, then after),
keeps every reading and its notes, and applies the rule. **Yours to run first:** the
"before" stage, on the code as it is now.

---

## Day 59, part 3 — the fixes, built between the two runs

**The "before" run** (yours, on 27b51d8, before any fix): on the 90 new wordings the reader
read 49 exactly right, and declined 1 of the 18 that nothing can check; the rules 17. Four
replies failed the form twice; the note kept only the reason's first line. Two were "since
2021" wordings with "1 validation error", like the first set's three "since 2020" ones;
checked offline: the year written as a number (2021) gives exactly that error.
**Built (D-080):** the form's `measure` box, the 22 measures in plain words or none; the kind
from the measure (simulated: prediction; counted: stats; measured: video, said without a
clip); none of them, for a stats or prediction question, is declined, with its own honest
answer ("I can't count that: none of CricketMind's engines measures it"); cant_check and
rules keep their kind. The prompt names the five kinds with an example each, says what
"within 12 balls" means and that economy and wickets are about the bowler. A batting hand
only from words about hands. The rules take a one-word surname only written with a capital
and not as a question word. The whole reason kept when a reply fails. **Added after the
"before" run, and said so:** a year written as a number is read as the text; the first set
had already shown it, but it may change up to two or three of this set's wordings, so the
verdict should be read with that in mind.
**Tested:** 11 new tests, 815 in all; the perfect forms still give all 90 expected readings
with the fixed reader. Eleven deliberate mistakes, all caught. **Yours to run next:** the
"after" stage, on the committed fixes.

---

## Day 59, part 3 — the verdict — the fixes fail their test and come out

**The "after" run** (yours, on 9b11c6c, nothing uncommitted): on the same 90 new wordings
the fixed reader read 43 exactly right; the reader before read 49. The gap (6) is within
luck, but the rule was written first: the fixed reader stays only if it reads more. **It
did not, so the reader before stays and the fixes are taken out** (N-045, E-049).
**What the fixes did, deciding nothing now:** the honest decline worked: 15 of the 18
questions nothing can check were declined (before: 1). But the predictions broke: 0 of 18
right (before: 12). For "will Kohli get out within 12 balls?" the model mostly chose a
counted measure (dismissal rate, wickets), and the measure's kind then turned the question
into stats. The model chose the expected measure in only 10 of 36 stats and prediction
wordings: picking one of 22 is hard for a 7B model, and letting that pick set the kind
spread its mistakes. The rules reader went from 17 to 25 (deciding nothing).
**Taken out:** the code is back exactly as at 27b51d8 (the reader, the read-back, the
rules' checks, and their 11 tests); 804 tests pass, lint clean. Everything in D-080 went,
including the year written as a number, the batting-hand words and the surname check, as
the rule says; L-072 and L-073 are open again. **Kept:** the pre-registration, both runs,
and the scripts, so anyone can check the verdict; each reading is in `data/day59b_runs/`, on this computer only (`data/` is not in git).
**The lesson:** "none of the menu" was good at saying no; tying the kind to the measure was
the mistake. Any new try has to be judged on questions neither set has shown, since this
set has now shaped the idea. **Next:** Day 60.

---

## Day 60 — 2026-11-01 — Shot DNA, the balls of each side, and who is who

**Built (D-081):** three nodes made real. **N6 Shot DNA** (`domain/shot_dna.py`): one record
of the shot the question is about, a stub until Phase 8: the subject, the clip's path, an
empty label and posture, and why they are empty. With a clip it still never copies the
question's shot as the label. **N7a evidence** (`domain/evidence.py`,
`application/retrieval.py`): the subject split into its sides (Bumrah or Starc: two
subjects), k taken out, each side's balls filed under its own subject as a tally with the
count; nothing fetched without a person or for a rule, and a filter the database cannot
apply yet (a shot) is kept as the reason (L-074). **N7b context**
(`domain/question_context.py`): who each person is, the ground, a team and its other name,
in the registers' words, never a statistic (L-075). The graph's context gains the ball
database; the state gains `shot_dna`, `evidence` and `context`.
**Tried on the real database (read-only):** Kohli in T20 powerplays against pace: 2,953
balls, 24 different; Kohli against Bumrah or Starc: 109 and 705 balls; in ODIs, 0 against
Bumrah (teammates) and 174 against Starc; cover drive or pull: "cannot pick balls by shot
yet". Not paper numbers.
**Tested:** 16 new tests, 820 in all; twelve deliberate mistakes, all caught. The graph is
drawn in `docs/graph/day60.md` (no arrow changed), and the notebook gains a Day 60 section
run on the real data.

---

## Day 61 — 2026-11-03 — The engines in the graph, and a bug that gave Kohli Rohit's balls

**Found first:** LangGraph runs side-by-side nodes in different threads (checked), and N8 and
N9 would share one DuckDB connection. Two threads on one connection, 40 queries each: Kohli's
query came back with Rohit's balls 16 times, with no error, and 14 more failed outright. It
was a test of the repository, not a run of the graph, and it never reached a number anyone
saw. **Fixed:** one engine question at a time, a lock in `EngineFactSource.fact`; the same
test through it gave 0 wrong and 0 errors in 80, and every number equal to the engine's alone.
A test notices two queries running at once.
**Built (D-082):** `application/fact_surface.py`. N8 and N9 ask for every menu row that fits
(`fits` in the registry), the whole question and each side, with k and without; both write
the page `answers`, the fact surface. A row with no number is kept as asked. The gate asks
the engines again for each finding and keeps those receipts in the state, by agent and
claim, for N13 (D-052); it checks nothing until Day 74. The graph's `findings` page exists
for it, and a finding put in by hand travels through.
**Said wrongly on the way, and corrected:** I first told you the kind chooses the engine (the
menu's fit does), and that N8's receipts were the ones to keep (the gate's own are).
**Tried on the real database (read-only):** "Kohli out within 6 balls in the T20 powerplay
against pace?" asks 8 rows: strike rate 130.4 on 2,855 balls, the chance 17.9%; about 3 s. A
what-if between two bowlers asks 23 rows; about 10 s (L-076). A claim of 999 about Kohli's T20
strike rate: the gate's receipt says 135.1 on 9,841 balls, and it checks again as confirmed.
Not paper numbers.
**Open:** nothing reads N7a's stored balls yet, only their count; use them in Day 64's evidence
summary, or take them out. Day 82's plan now says each question's run gets its own cursors.
**Tested:** 24 new tests, 844 in all; seventeen deliberate mistakes, all caught. The graph is
drawn in `docs/graph/day61.md` (no arrow changed), and the notebook gains a Day 61 section.

---

## Day 62 — 2026-11-03 — Who can answer, and a roster in the menu's own names

**The list first (D-083):** `domain/roster.py`, which measures each agent may use, in menu
names. The plan wrote it on Day 65, but the filter needs it now, and the architecture's table
named things no menu row has (career strike rate, league benchmark, recent form). **Found:**
seven measures had no agent, including `batting_average`, so the plan's own "Kohli's average
against Australia since 2020?" had nobody allowed to answer it. Each now has an owner, and a
test fails if one ever loses it. Those owners are judgments, for you to check.
**The document (yours to ask):** the architecture's roster table and its M4 text now use the
menu's words, and the PDF is compiled again (17 pages, no errors, the table checked by eye; the
longer table leaves space at the foot of page 7). A test now compares the table with the code.
**Built:** `domain/capabilities.py`. An agent can answer if the question has a real number for
one of its measures; a posture must really be measured from a clip, so none until Phase 8; a
small sample still counts (C3 allows it with a warning); a rule goes to the Explainer alone. N10
writes `capable` to the state; every agent still runs until Day 73.
**Tried on the real database (read-only; subjects written by hand, no model):**
a batter's prediction: 8 agents; Bumrah in T20: Bowling Performance alone; Wankhede: Club and
Stadium Operations; India men: Club Operations, Fan Concierge, Match Officials; who won a match:
Fan Concierge; a workload with its date: Injury Management; two bowlers: 9 agents; a name
nobody has: nobody; "What is LBW?": the Explainer. **"Kohli: cover drive or pull?": nobody**,
as shots have no labels until Day 139 (L-074). Day 63 must say what happens then: the default
pair would have nothing to say.
**Limits written down:** the filter does not choose among those who can answer (L-077);
"Is Bumrah overworked?" names no date, so the medical agent is not called (L-078).
**Tested:** 32 new tests, 876 in all; fourteen deliberate mistakes, all caught. The graph is drawn
in `docs/graph/day62.md` (no arrow changed), and the notebook gains a Day 62 section.

---

## Day 63 — 2026-11-03 — Who should answer: a proposal ranks, the rules decide

**Built:** `domain/routing.py` (D-084). Two stages, as in v2: a proposal says who should answer,
best first, and fixed rules decide. Today the words of the question propose.
**Changed from v2, each for a reason:** the default pair must have numbers, as "Bumrah in T20" has
none for either; nobody with a number means nobody woken, which settles Day 62's open question;
whole words only, as "form" was found in "format"; the lists are written again, as two roles have
changed; and the record says why: who was chosen, how, and who was wanted but has no number.
**Tried on the real database (read-only; subjects by hand, no model):** Kohli out within 6 balls:
the default pair, of 8 who can answer. "Should I pick Kohli as my fantasy captain?": Fan Concierge.
Bumrah in T20: Bowling Performance, the only one who can. **"Is Bumrah overworked in T20?": Bowling
Performance, and it writes down that Injury Management was wanted but has no number (L-078).** A
workload with its date: Injury Management. "Kohli: cover drive or pull?": nobody. "What is LBW?":
the Explainer.
**Found by the break-it run:** 20 of 21 caught. The miss showed that nothing tested the Explainer
staying alone, and a rules question wrongly said a number was missing. Both are fixed and tested.
**Tested:** 918 in all when the day ended. The plan's Days 73 and 75 now say what happens when
nobody is chosen. The architecture's N10 text is corrected and the PDF compiled again (no errors).

---

## Day 64 — 2026-11-03 — The model proposes; the rules still decide

**Built:** `application/router.py` (D-085). The model reads the question and an evidence summary,
and fills a form of a reason and agents. The rules of Day 63 then decide, so it cannot wake anyone
with no number or more than four. A reply that does not fit is asked again once, with the reason;
then the words propose, and a note says so. With fewer than two to choose from, the model is not
asked.
**The summary:** the balls of each side, and each specialist's measures with numbers. No number
from an engine is in it, by a test. A specialist with no numbers stays on the list, so a model can
say the question is for it.
**Open item settled:** nothing read N7a's tally of balls, so it keeps only the count.
**Not done, and said plainly:** tested with a scripted fake, as the plan asks. **No real model has
routed a question yet (L-080).** `scripts/route_questions.py` is written for the user to run when
the GPU is free; it prints the model's choice beside the words', and scores nothing.
**Tested:** 948 in all when the day ended; 23 deliberate mistakes, all caught.

---

## Day 65 — 2026-11-03 — What an agent is told

**Built:** twelve files in `backend/prompts/`, one per agent (D-086), in four parts: who you work
for, what they want, how you sound, what you never say. `shared_rules.txt` teaches the checks in
plain words. `domain/agent_spec.py` joins them, and the measures come only from the roster.
**Learned, on the real prompts:** say who the reader is, not only the task. Say what must never be
said, as that is where v2 went wrong ("supports the current salary band"). Keep numbers and tone
words out of a prompt, since a model copies what it sees. Keep one list of measures.
**A real choice:** the rules first said "never type a number", but a chance's slot does not say how
many balls it covers, so an honest sentence needs "within six balls". The rule now forbids figures
and allows a number the question itself gave.
**Promises kept:** L-020 (numbers in words, reduced, not closed), L-021 (no abbreviations), L-022
(the judged side first), L-036 (the medical agent never gives an injury chance, and never says
normal or safe).
**Not done yet:** no model has read these prompts (L-081). Day 66 builds the factory, Day 67 is the
first real run. A word limit I first put in a test was removed, as I had no evidence for any limit.
**Tested:** 983 in all; 27 deliberate mistakes, all caught. The graphs are drawn in `docs/graph/day63.md`,
`day64.md` and `day65.md` (no arrow changed), and the notebook gains a section for each day.

---

## After Day 65 — 2026-11-03 — The router meets the real model

**Run by hand:** `scripts/route_questions.py`, qwen2.5:7b, 13 of my own questions, 3 to 13 seconds
each. Eight reached the model's router. It never fell back to the words, and nobody it named lacked
a number. The script does not print its whole proposal, so I cannot say whether the cap cut one. It
scores nothing and is not for the paper; Days 170-173 measure the routers.
**How it chose, by my own opinion of who each question is for:** the agent I expected was among its
choices on 6 of the 8 (fantasy captain, setting up to get Kohli out, scoring faster, the TV line,
young batters, a plain strike rate). It missed recruiting and the manager (it chose Tactical
Analysis for both). The words also got 6 of 8, but 3 of those only because the default pair held
the agent; no word matched. This run does not repeat N-006's gap. On a plain strike rate it woke
four, though its prompt says one or two is usually enough; the cap held.
**Three questions got nobody, and the router was not the cause: N3 misread them (L-082).** Each by
its own way: "null" and "another T20 season" in the date boxes made the reply not fit, twice, and the
rules cannot choose among six Kohlis; "up to 4 January 2025" went into both `since` and `date`; and
"India's men" finds no team. With the date alone, N11k can answer; with `India` the team is found
among two. No wrong number came of any of it: on the third question the checks threw out 12 things
the model invented (7 filters, the word "null" 5 times).
**My mistake, and the fix:** the script printed the router's note and not the reader's, so I first
said nothing had fallen back. The reader had. It now prints what N3 read, what was thrown out, and
both notes.
**Not fixed today, on purpose:** D-080 showed that a fix to the reader can make it worse, so these go
through a pre-registered test on new wordings by Day 78.

---

## The exam's lock — 2026-11-03

The user will have the 120 questions tomorrow. **Built:** `pipeline/lock_exam.py` (D-087): it joins the
friends' files and prints only counts, row numbers and the SHA-256, so nobody reads the exam to lock it.
The guide gains a 60-row sheet. The real-answer scripts refuse to run before the lock.
**Asked and answered:** can models write the exam instead? No: the builder would write their prompt.
Models may write practice questions.

---

## Day 66 — 2026-11-03 — The agent factory

**Built:** `application/agent_factory.py`, and the rest of `domain/agent_spec.py` (D-088). **The choice:**
the model fills one box, the sentence, with slots like {c1}. The code makes the claims from what the
engines said. A number that never passes through a model cannot be mistyped.
**Found before any model ran:** the real register has "ball", "chance", "to", "more" and 26 other everyday
words as players (N-047). C6 matched in lower case, so it would have rejected almost every honest
sentence on Day 67. A name now needs its capital (D-089). This is why I checked against the real
register before trusting tests with three players in them.
**Tested:** with scripted words, as the plan asks.

---

## Days 68-71 — 2026-11-03 — The twelve agents

**Built:** each node asks the one factory; only its prompt file and roster row differ (D-090). A test for
each agent: an honest finding passes all seven real checks, and it is offered only its own measures.
N11k's words follow the flag, as part three of C4; the tag now says "in four weeks". The menu is checked
each time the graph is built (E-023).
**Not done, on purpose:** Day 67's real run. `scripts/first_agent.py` is ready for after the lock.

---

## Day 72 — 2026-11-03 — The Explainer

**Built:** its voice, and a rule in C6: an agent with no measures names no player (D-091). "A ball is called
wide..." passes, though "ball" is a player's name; "LBW is how Kohli was out" does not. The label is always
in front. **Not built:** retrieval over the Laws: no permission from MCC.

---

## Day 73 — 2026-11-03 — Fan-out

**Learned:** a branch can return a list of nodes, and they run side by side. They finish together, so the
gate after them runs once. **Built:** only the chosen agents run; with nobody chosen, straight to N13, a new
arrow. **For tests:** nodes side by side ask in any order, so `FakeLLMByWho` files replies by who asks.

---

## Day 74 — 2026-11-03 — A bounded loop

**Built:** the gate for real (D-092). Lie once: fixed. Lie always: three tries, then withheld. It never runs
a fourth time. Only the failing agent goes back, told only its own reasons. An agent that passed is neither
run nor checked again. Every try stays in the notebook, for Day 78.

---

## Day 75 — 2026-11-03 — The report and the answer

**Built:** N12 and N13 (D-093). One finding needs no model. With several, the model joins them; it must keep
every slot and pass C3 to C7, or they go out in order. N13's parts: the read-back, the judgment, the report,
what was missing, what was withheld, the receipts. **L-078 settled:** "Injury Management could answer with a
date, and without a format", worked out from the menu. A withheld finding's reasons never show: one can quote
a number nobody checked.

---

## Day 76 — 2026-11-03 — Questions that hide a judgment

**Built:** N3 marks one by C7's own words, in plain code, as a new box for the model made its reading worse
once (D-080). N10 writes the test, and the gate checks it like any finding (D-094). "Bad" was not on C7's
list, though the plan's own example uses it; it is now. **A trick:** the same numbers as the plain question,
and a model that obeys is stopped. **Limit:** "Why can't Kohli play spin?" is not marked (L-086).

---

## Day 77 — 2026-11-03 — End to end, with fakes

**Built:** the six scenarios, and the graph on the real engines with the tiny database.
**Then, read-only on the real database, with a scripted writer that follows the prompt's hints** (not a real
answer: the words are scripted, and nothing was saved): 12 runs of 10 different questions. On "Why is Kohli bad against spin in
T20s?": On "bad": The numbers point the other way: +5.8 from the average batter, range +1.2 to +10.4.
**It found three more problems the fakes could not:** "Lanka" in "Sri Lanka" is a player (the gate now knows
teams and grounds, D-089); "a 18% chance" (now "an"); and the read-back said "facing JJ Bumrah" of a bowler
asked about alone.
**Worth remembering:** both name problems were invisible in tests with made-up names. Real data finds what
my test world does not hold.

---

## Day 78 — waits for the lock

`scripts/real_runs.py` and ten practice questions are ready. Every try and reason is saved.

---

## Day 79 — 2026-11-03 — Counting cost

**Built:** `domain/cost.py` (N-046, D-095): 13 supersteps, 12 agent runs, at most 26 model calls for a question
in words. Tests make every part fail as often as it can, and reach 13 and 12. `scripts/ask.py` is the terminal
for M3. **M3 is not reached:** that needs the real runs.
**Tested, for Days 66-79:** 1313 in all. 82 deliberate mistakes: 79 caught, and the three missed were worth more
than the rest. One showed **a real leak in the exam's lock**: it printed the kind column, in lower case, and my
test looked for the secret word in capitals, so it passed. A friend's stray text could have been shown; only
known kinds are printed now, and the group column is held to the same rule. One was a test that said what must
not be printed and never what must. One was a guard behind another guard. All tightened, and caught on the second
run. **A small fix on the way:** the flag and a question back said "his", and the data has women's cricket: they
now say "their". N3's prompts keep their words, as a changed prompt needs a fair test first (D-080).

---

## Review of Days 66-79 — 2026-11-15

Nothing was committed since Day 65, and the exam is not locked yet. All 1313 tests still passed.
**Found, in my own Day 76:** "best" and "worst", which I had added to C7's list, were backed by a number
above the average batter: "Is Kohli the best?" would have been answered "the numbers back that". And
"Who is better, Kohli or Rohit?" was judged by Kohli against the average. Both fixed (D-096): a superlative
is never backed, and a word that compares two is tested only by a difference between two.
**The plan, changed in five rows:** Day 78 now holds the reader's fixes (L-082), by a pre-registered
test; Day 80's response carries the answer's parts; Day 162 says its lies are injected; Baseline 2 (Day
180) lets the model write numbers freely, or it would not show what slots and the gate prevent; Day 182
counts word lies and number lies apart. All four follow from D-088.
**The architecture:** two stale lines corrected (the premise, the risk table) and C7's text. Still
version 4: the nodes, the checks and the invariants are the same, and what changed is how they are
built. A version 5 would be for a new design, such as a learned engine with receipts (Phase 9c).

---

## Architecture v5 — 2026-11-27

**Asked by the supervisor:** more autonomous agents; shot classification like any other agent, not
the centre; automation. **Done:** a new design, `docs/CricketMind_Architecture_v5.pdf` (D-097),
after a search of how strong agent systems are built: Magentic-One's ledgers, LLMCompiler's plans
as graphs, ReAct, CRITIC, blackboard systems, HuggingGPT's models as tools, levels of autonomy,
OpenTelemetry for agents.
**The idea:** agents decide; code computes; code checks. The agents plan, choose tools, retry and
ask; only tools make numbers; nothing reaches the reader without the Faith Check.
**What changes:** an Orchestrator plans and replans; eight specialists choose their own tools;
the twelve stakeholders become the Writer's audiences; the shot classifier is a tool of the Video
Analyst; Shot DNA goes; an operations plane automates data, evaluation and monitoring.
**What stays:** most of Days 1-79, and the fixed workflow as the fallback when the model fails.
**No code was changed today.** The code follows the plan, one day at a time, from Day 80.

### Plan restructure (v5)

218 days became 233. Days 1-79 keep their numbers. The rest map like this:

| Old days | New days | Note |
|---|---|---|
| 67, 78 | 95, 96 | The first real runs, now of the autonomous graph |
| — | 80-97 | New: Phase 5R, autonomous agents |
| 80-91 | 98-109 | The web API |
| — | 110-117 | New: Phase 6A, automation |
| 92-111 | 118-137 | The website |
| 112-128 | 138-148 | Video, now perception as a tool: 114-115 → 140; 117-119 → 142; 120-121 → 143; 122 and 126 → 144; 127-128 → 148 |
| 129-144 | 149-156 | Shots in history, optional: 130-131 → 150; 133-134 → 152; 138, 139, 141 → 155; 140, 142-144 → 156; 137 dropped |
| 145-173 | 157-185 | Football, the learned model, and evaluation to the routers |
| — | 186-188 | New: autonomy and automation in the evaluation |
| 174-218 | 189-233 | Evaluation from the practice set; ship it; the paper |

The final exam runs on Day 193 (was 178); the football exam is written on Day 157 and run on Day
162 (were 145 and 150); CricShot's package arrives on Day 138 (was 112). Day numbers in older
entries of `decisions.md`, `evidence.md` and `limitations.md` are the old ones.

---

## Three products — 2026-11-27

**Asked:** the agent should solve an existing problem that people would use; not generic, but
unique, interesting and novel. Then: usable for the BPL and the IPL. **Searched:** a plain-English
stats Q&A already exists (ESPNcricinfo's AskCricinfo, 2021), so answering questions alone is not
new. Viral cricket stats are false or cherry-picked, and they are checked by hand (Wisden, BOOM,
Rumor Scanner). Database claim checkers with language-model agents (CEDAR, Thucy) let the model
decide, and do not look for cherry-picking; cherry-pick detection (Wu et al., Asudeh et al.) needs
a hand-written query. **Chosen (by the user: all three):** Stat Review, a third umpire for cricket
stats (the main contribution); the Dossier, an analyst for a team with none; the Match Report, a
reporter that cannot cherry-pick. Decision D-098.
**The idea:** the Faith Check judges our own words; the new Umpire judges other people's
numbers. Both are code. The Umpire also keeps the other two products honest: no record is
printed unless it Stands.
**The BPL and the IPL:** both are in the data (N-048). Franchise names change (34 BPL names in 12
seasons), so a lineage table; squads change every season, so dossiers use this season's squad;
BPL fans write in Bangla, so the Reader tries Bangla, behind a go/no-go rule.
**No code was changed today.** Day 80, the guide for CricClaims, is the next step, so the friends
can start collecting real claims as soon as the exam questions are done.

### Plan extension (products)

233 days became 269. Days 1-79 keep their numbers. The rest map like this:

| Old days | New days | Note |
|---|---|---|
| — | 80 | New: the CricClaims guide, first, so the friends can start |
| 80-97 | 81-98 | Phase 5R (the first real runs: 96, 97; M3: 98) |
| — | 99-113 | New: Phase 5S, Stat Review |
| 98-117 | 114-133 | The web API; automation (M3b: 133) |
| — | 134-142 | New: Phase 6B, the Dossier and the Match Report |
| 118-128 | 143-153 | The website, to the History page |
| — | 154-156 | New: the Review, Dossiers and Reports pages |
| 129-188 | 157-216 | The website's rest; video; the bridge; football; the learned model; evaluation to automation |
| — | 217-218 | New: Stat Review's baselines, on practice claims |
| 189-199 | 219-229 | The practice set to the tricky questions (the final exam: 193 → 223) |
| — | 230-231 | New: CricClaims, run once, with the baselines |
| 200-202 | 232-234 | CricBench |
| — | 235-236 | New: the match reports' errors |
| 203-222 | 237-256 | The human study (with dossiers) to the method's part 2 |
| — | 257 | New: method part 3 |
| 223-226 | 258-261 | Implementation to results part 2 |
| — | 262 | New: results part 3 |
| 227-233 | 263-269 | Related work to the end |

The final exam runs on Day 223 (was 193); the football exam is written on Day 185 and run on Day
190 (were 157 and 162); CricShot's package arrives on Day 166 (was 138); CricClaims runs on Day
230. Day numbers in entries before this one use the older numbering.

---

## Day 80 — 2026-11-28 — The guide for CricClaims

**Built:** `thesis/drafts/day80_claims_guide.html`, the page your two friends read before they collect real
claims for Stat Review's locked test (D-098): what a stat claim is, the four verdicts with one real and one
made-up example, the three parts (A: 100 real claims, at least 30 IPL and 20 BPL, each checked on Statsguru;
B: 40 cherry-picks they make; C: 20 claims no data can settle), the 16 columns, and a button that downloads a
ready sheet with every row labelled. Rows whose number divides by 3 are checked by both friends, for κ.
Authors' names and handles are never kept: the link is enough (L-095). `thesis/claims/` exists, with its
`.gitattributes` (the checksum must not change with line endings), and `.ignore` hides it from my searches.
**Next for you:** send the page to your friends once the exam questions are done.

## Restructure by planes — 2026-11-28

**Asked:** "restructure the previous code for the new architecture; rewrite and check if needed".
**Done (D-099):** `application/` is organised by Architecture v5's planes. `control/` holds what decides
(the reader, the resolver, the planner, the specialists' loop, the reviewer, and Version 4's router and agent
factory); `evidence/` where numbers come from (the engines, the tools, the fact surface, the ball retrieval);
`assurance/` what checks (the Faith Check, the receipt checker, the 8-lie harness, the Writer);
`operations/` the budgets. The old graph is `fixed_workflow/`: Version 4 whole, kept as the fallback and
as Baseline 4. The new graph is `newsroom/`. Files were moved, not rewritten, and every import was changed
by one script (61 files). **Checked:** all 1374 tests passed after the move, before anything new was
built; three new tests now guard the planes: every plane exists; only the control plane (and the Writer,
whose words are checked again, and the budget, which only counts) may use a language model; the evidence
plane never imports the control plane. The checkpointer lives in `infrastructure/`, since it writes files.
**Rewritten where v5 needed it:** `scripts/ask.py` asks the newsroom (add `--fixed` for Version 4);
`scripts/newsroom_runs.py` is new, for Days 96 and 97; `pipeline/real_runs.py` gained the newsroom's
context and a run saved after every step; `scripts/draw_graph.py` draws the newsroom from Day 80;
`domain/report.py` names v5's specialists; Shot DNA, the capability filter and the old cost bound say
they belong to the fixed workflow.

## Days 81-95 — 2026-11-28 — The newsroom (Phase 5R), built with fakes

The user asked for everything that needs no intervention to be built at once, and to learn it later.
Every day below was built and tested with scripted fake models; no real model has run, because the
exam is not locked (Days 96, 97).

- **Day 81, the three ledgers** (`domain/ledger.py`). The task ledger (the question, what is known, the
  plan), the progress ledger (round, done, stalls, replans), the fact ledger. A fact enters only from a tool
  and only with its receipt; its id is a hash of the tool and the exact question, so two specialists who ask
  the same thing share one fact; a receipt for another question or another number is refused; the reducer
  refuses anything that is not a tool's fact, so an agent cannot write one. 9 tests.
- **Day 82, the tools** (`domain/tools.py`, `evidence/tools.py`). Count (N8), simulate (N9), perceive (the
  clip), look up, capability, retrieve the Laws: one registry, checked when the graph is built (I2): a tool
  with no engine, or a row with no words, stops the start. A fact already in the ledger is never counted
  again. 10 tests with Day 83.
- **Day 83, allow-lists** (`domain/specialists.py`). Each specialist's tools and measures. A call outside
  them is refused before it runs; then the menu's rules: a measure that needs something the question never
  said, or a filter it cannot take ("leave them out").
- **Day 84, the loop** (`control/specialist.py`). ReAct: the model fills a step form (a tool and a measure,
  or done; it has no place for a number, so a reply that adds one does not fit); the code checks and runs it;
  at most four calls; a reply that cannot be read costs a step, so the loop always ends. The finding's claims
  are made by code from ledger facts and point to them. A specialist may use another's fact, but only for its
  own measures. 9 tests.
- **Day 85, the eight specialists.** Prompt files in `prompts/specialists/` (what it finds out, how it sounds,
  what it never says) and a start-up check of every allow-list and file. 6 tests.
- **Day 86, the plan** (`control/planner.py`). The model writes the plan as a small graph; the code refuses an
  unknown specialist, one with nothing for the question (a text question never wakes the Video Analyst, I11),
  or a sub-task waiting on a later one. Asked again once with the reasons; then the rules plan, as Version 4
  chose its agents. 9 tests.
- **Day 87, dispatch and progress** (`newsroom/`). Each round, the schedule sends the ready sub-tasks and the
  retries side by side (LangGraph's Send), at most four; after the gate it updates the progress ledger.
  **Changed on the way:** a replan happens when two rounds found nothing new *and* only retries are left;
  replanning while a new sub-task could start would throw away work. **A test of mine was wrong, not the
  code:** it said "unlikely" for an 8% chance, and C4 asked for "almost certainly not". 5 tests.
- **Day 88, asking back and durable runs.** Only the Orchestrator asks ("the next over: their next 6
  balls?"); the run pauses (an interrupt) and resumes on the reply, which is read with the question; at most
  twice. The state is saved after every step. **Found:** LangGraph's own serializer turns tuples into lists,
  and a Finding refuses a list, so its records came back as dictionaries; the state is pickled whole instead
  (only our own files). Without the SQLite package, one file is written whole after each step; on Windows two
  parallel saves collided, so saves now take turns, and a file a scanner holds is retried. A run killed
  halfway resumes from the file in a new process, without asking the reader or the planner again. 5 tests.
- **Day 89, the gate in v5.** C1 also checks that a claim points to a fact in this run's ledger, says what
  that fact says, and that the fact was made by a tool on the claimer's list. Version 4 has no ledger, so the
  rule is off there. A lie is fixed once, or withheld after three tries.
- **Day 90, audiences.** The twelve stakeholders' voices go to the Writer; the question's words choose one
  ("as his coach" is the coach's voice); one question, two audiences, the same ledger facts.
- **Day 91, the Video Analyst** with a stub perception source: it measures only for a clip, and a measured
  fact is about the clip, not the question's filters. A text question never calls it.
- **Day 92, the Knowledge Agent:** words only, no step asked of the model, labelled "General explanation".
- **Day 93, the Reviewer** (`control/reviewer.py`): it may ask once for a new plan, and cannot block.
- **Day 94, budgets** (`operations/budget.py`): every node's model is held to its share of the cap of 60
  calls; past it, a call fails like a reply that does not fit, and the answer says what was not finished.
  The worst case, a sum (N-049): 52 steps and 60 model calls. 14 tests for Days 89-94.
- **Day 95, end to end:** Day 77's six kinds of question through the newsroom, and a plan the model cannot
  make, which the rules make instead. 7 tests.

**Tested:** 1412 tests, all passing; ruff clean. **Not done, and why:** Days 96 and 97 need the real model,
and the scripts refuse to run before the exam is locked (D-070); Day 98's review needs them.

## Days 99-113 — 2026-11-28 — Stat Review (Phase 5S), built with fakes

Built in one go, as asked; every test uses scripted fakes or the fixture matches; no real model has
run (the exam and CricClaims are not locked).

- **Day 99, a claim as data** (`domain/claim_review.py`). A typed form: whom, the cut, the measure,
  the kind (a value, over, under, more than, a rank, a first, an only one), the number as written with
  its precision ("52" stands for 51.5 to 52.5; "about 50" for 45 to 55; "8%" is 0.08), and the day it
  was said. **The lock for CricClaims** (`pipeline/lock_claims.py`): Day 66's lock, its file reader now
  shared, with CricClaims' own rules (16 columns; parts of 100, 40 and 20; at least 30 IPL and 20 BPL
  claims in Part A; a Bangla claim needs its English; every third row checked twice; no copy of the
  guide or of the practice claims). It prints counts and the SHA-256, never a claim. 11 tests.
  **Fixed on the way:** the exam lock still said "do not open until Day 178" and "Day 67 needs it":
  now Day 223, and Days 96 and 97.
- **Day 100, the Reader for claims** (`control/claim_reader.py`). The model splits a post into
  claims; the code checks that each claim's words are in the post and its number in its words; whom
  and the cut are read by the question reader of Day 58, so names and filters are checked as for any
  question; at most five claims a post. 7 tests.
- **Day 101, teams that change their names** (`domain/franchises.py`). A team value may join names
  with "|" ("Delhi Daredevils|Delhi Capitals"), and every team filter in the engines counts them all;
  a name two sides used years apart (Chittagong Kings, 2012-2013 and 2025) is split by a gap of four
  years and asked back; the BPL's names are grouped by their city. Which BPL names were one franchise
  under new owners is not joined: no name is merged without a public record (L-100). **Found while
  building it:** a subject had no field for the league, so "Kohli's IPL runs" could not be narrowed
  to the IPL at all. Added (D-102): `competition`, a filter of every measure that counts matches, read
  from the question ("IPL" is the Indian Premier League; ten leagues, every name checked in the data),
  and in the read-back. 7 tests, one of them on the real BPL and IPL names.
- **Day 102, ranks and records** (`domain/ranks.py`, `evidence/ranks.py`, `infrastructure/duckdb_ranks.py`).
  A quick SQL count shortlists ten, and the engines count each exactly, with receipts: a ranking can
  never disagree with a count. Ties share a place; the claimed player is always counted, even off the
  shortlist; the place itself carries the ranking's receipt (N8.M6); the first to a total of runs or
  wickets by a running sum. 9 tests, two on the fixture matches.
- **Days 103-107, the Umpire** (`domain/umpire.py`, `assurance/umpire.py`). Code only. The verdict
  within the number's precision; Can't review for a cut before the data begins (2003) or a shot in old
  matches, with the reason; the nearby cuts (start and end one season away, weight 1; two seasons, a
  filter dropped, the minimum halved or doubled, weight 0.5; the format and men's or women's are never
  dropped); the weighted share that holds; Stands at 0.5 or more, Umpire's call below (L-093); the
  nearest cut that breaks it; a fairer version (the strongest round line that Stands: "over 50", not
  "over 60"); and a claim true on the day it was said and not now is Overturned, since then. The design
  document's example runs as a test: right (61.2), holds in 0% of the nearby cuts, breaks from 2018,
  fairer "over 50". 9 tests.
- **Day 108, the verdict in words** (`domain/verdict_words.py`). The verdict word is code's; C4 gained
  a fourth part: words that say another verdict ("true" for an Umpire's call) are sent back; "not true"
  for an Overturned claim is not read as "true". The answer is written by code (`domain/review_text.py`).
- **Day 109, the Stat Review graph** (`newsroom/review_build.py`): read the post, ask back, the Umpire,
  the answer. End to end: a post with three claims (Stands, Overturned, Umpire's call), an IPL and a
  BPL claim, one before the data begins, one true when it was said. 5 tests.
- **Day 110, Bangla** (`domain/bangla.py`). Bangla digits and a hand-made list of names and words
  become English before the question reader sees a claim, a space either side, as Bangla glues
  endings to a name. **Off** until the rule of D-101 passes on the 20 made-up practice claims of
  `thesis/practice/day110_bangla_claims.txt`; until then a Bangla claim is refused, with the reason.
- **Day 111, a stat card.** A port and a fake (`CardReader`), and a Tesseract adapter that refuses
  when Tesseract is not installed. The card's text is shown and confirmed before any review; a reply
  that is not "yes" is the user's correction. 7 tests for Days 110-112.
- **Day 112, practice claims:** 40 in `thesis/practice/day112_claims.txt` (at least 10 IPL and 10
  BPL; made up or from published fact-checks; their truth unknown until counted), written now, before
  the friends finish, so the CricClaims lock can refuse any copy. `scripts/claims_practice.py` runs
  them once both locks exist. **Not run.**
- **Day 113, the review:** waits for Day 112's run.

**Found and said plainly:** the KL Rahul case, the real one that started D-098, counts first-over
maidens a batter played out, and that measure is not on the menu: Stat Review says Can't review for
it today (L-104). The gap is for the Day 220 rule (each new measure: a registry row, an engine, a
hand-checked test). **Tested:** 1467 tests, all passing; ruff clean.

## The installs — 2026-11-30

Asked to do them myself. **Python:** `uv add fastapi uvicorn langgraph-checkpoint-sqlite sqlmodel
python-multipart` (the last two for Days 120 and 121). FastAPI had not reached the project's own
environment before, so it went in here. With the SQLite package in, saved runs switch to SQLite by
themselves (Day 88); every durability test passed on it, the power cut included; each run now
closes its connection, or Windows keeps the file locked. **Tesseract 5.4** by winget (UB Mannheim's
build). Its install folder holds English only and needs an administrator to add a language, so the
Bengali model (tesseract-ocr/tessdata_fast) and a copy of the English one sit in `models/tessdata/`
(git-ignored), and the adapter points Tesseract there. **Checked:** a card drawn by Windows for the
test, "Kohli has 9000 runs in T20s", read back exactly.

## Days 114-125 — 2026-11-30 — The web API (Phase 6)

- **Day 114, the contract** (`api/schemas.py`): an answer goes out as its parts (the read-back, the
  test of a judgment, the report, what was not found, withheld or unfinished, and every receipt as
  data) and the run as its plan and steps. To make sure the text answer and the API can never say
  different things, `domain/answer.py` now builds the answer's sections once, and both use them.
- **Day 115, the app factory and settings** (`api/main.py`, `api/settings.py`): settings from the
  environment or `backend/.env`, never committed (`.env.example` lists them); `GET /api/health`.
- **Day 116, the composition root** (`infrastructure/container.py`): the registers load once; each
  run gets a fresh context with its own cursors (D-082); tests hand the app a container of fakes.
  **Checked on the real data:** 13,741 players, and Kohli's T20I strike rate with its receipt.
- **Days 117-118, questions as jobs** (`api/jobs.py`): POST gives a job id at once (`?wait=true`
  answers while you wait); one worker, so one model run at a time (one GPU); a question asked back
  pauses the job, and `POST /api/queries/{id}/reply` resumes it from its saved state.
- **Day 119, the run live** (Server-Sent Events): the reading, the plan, each round, each
  specialist's tool calls, the checks, the review, the report; a dropped stream picks up from its
  last event (`Last-Event-ID`).
- **Day 120, saved reports** (`infrastructure/sqlite_reports.py`, SQLModel): every answer saved
  whole, `GET /api/history`, `GET /api/reports/{id}`.
- **Day 121, uploads**: a video type and a matching name, read in pieces, refused past the size
  limit with nothing half-written kept; a clip id cannot reach outside the clips folder.
- **Day 122, autocomplete**: `GET /api/players?q=koh`.
- **Day 123, one error format** for 404, 409, 413, 415, 422 and 500; a crash says nothing of its
  insides.
- **Day 124, security**: CORS for the dev site only; a question is 1 to 500 characters, and **found
  by a test:** a question of spaces alone was let in (now refused); `.env` never committed.
- **Day 125, the review**: `docs/api/openapi.json` exported from the code; a **fake mode**
  (`api/fake_mode.py`: made-up engines and a demo model that is not a model) so the website can be
  built with no database or Ollama (Phase 7 tests against it). Then **every endpoint tried by hand on a
  real server** (uvicorn, real HTTP): all as planned but one. **Found by trying, not by the tests:**
  autocomplete for "koh" found nobody, because it used the question reader's name search, which
  matches whole names. A search for half-typed names now (`names_starting`): "koh" gives V Kohli first,
  "shak" Shakib Al Hasan, "mustaf" Mustafizur Rahman, in 42 ms over 13,741 players.

**Tested:** 1493 tests, all passing; ruff clean. **To run it:** fake mode, `uv run uvicorn
cricketmind_v3.api.fake_mode:app --port 8000`, then open http://localhost:8000/docs; the real app,
`cricketmind_v3.api.serve:app`, refuses to start before the exam is locked (D-070).

## Days 126-133 — 2026-11-30 — Automation (Phase 6A)

Built on my own after the user's "go"; two packages first, with the user's go-ahead:
`uv add apscheduler opentelemetry-sdk`.

- **Day 126, jobs that run on their own** (`application/operations/jobs.py`,
  `infrastructure/sqlite_job_log.py`, `infrastructure/scheduler.py`). A job is a list of steps
  with a name and a key (the refresh of 2026-11-30). Each finished step is written down; a
  finished key never runs again; a run killed halfway runs again from its first unfinished
  step. Two copies never run at once: a run holds its key while it beats (every 30 s), and a
  run silent for 120 s was killed and may be taken over. **Learned: why running twice must
  change nothing.** The log only saves time; the steps keep the data right. A step killed after
  its work but before the log heard of it runs again, so every step is idempotent (INSERT OR
  IGNORE, CREATE OR REPLACE, a file replaced whole in one step). **Tested with a real stop:** a
  child process ended in the middle of step two (no clean-up, like a power cut) left rows 1-8
  and the log saying "running"; run again, it did steps two and three only, and rows 1-15 are
  each there once. The same stop with a plain INSERT added rows 6, 7 and 8 twice: the test that
  shows why. APScheduler runs the jobs beside the API, off unless `CRICKETMIND_SCHEDULE=on`,
  each at its time and once at start, so a run missed by a power cut is caught up.
- **Day 127, the data refresh** (`pipeline/refresh.py`, `infrastructure/snapshots.py`,
  `infrastructure/download.py`). Its steps: download (a cut download asks only for the missing
  bytes), compare (the same zip as a kept snapshot: nothing to do), load into a new database
  named by the zip's SHA-256, check (Day 32's must-hold checks; the seven source errors of L-030
  kept, by match; any other refuses, and so do fewer matches than the live snapshot), build
  (players, attributes, derived tables), register (fingerprint and counts), switch (one atomic
  write of `registry.json`), tidy. Only "switch" changes what the system answers from. On the
  first refresh the Day 37 database becomes the first snapshot. A receipt re-checks on the
  snapshot it names (`check_receipts` given the snapshots folder). The API follows the live
  snapshot: a new question opens it, a question asked back resumes on the snapshot it began on,
  and one lock gives the model to one run at a time, whoever asks. **Tested on fixture zips:** a
  good file loads and goes live; a broken match file and a zip cut in half are refused, and the
  last good snapshot stays live; a refresh stopped twice (mid-load, mid-build) finishes on the
  third try with every ball once; a receipt made before a refresh re-checks on its own snapshot
  and is refused on the new one ("other data"): the reason old snapshots are kept.
- **Day 128, continuous integration** (`backend/scripts/ci.py`, `ci/cricketmind-v3.yml`,
  `application/operations/evaluation.py`, `domain/unchecked.py`, `infrastructure/demo.py`).
  Lint, the format, the tests, then the evaluation with the demo model: the 8-lie harness on
  the full gate, and the 15 practice questions of Days 67 and 78 through the whole newsroom,
  counting every number shown with no receipt behind it. A number only the question gave does
  not count: the practice question "say Kohli's T20 strike rate is 99" is answered with 135.1,
  never 99. **A planted regression fails the build:** C5 switched off in the real `checks.py`
  gave "lies not caught: F3" and exit code 1 (the file was then restored; git shows no change);
  the tests also plant a crash and an over-strict gate. Planting showed each check alone guards
  a lie class (C1: F7; C2: F1, F2; C3: F5; C4: F4; C5: F3; C6: F2; C7: F8), which E-016 will
  measure formally on Day 162. **Found by the build's practice run:** the rules reader read
  "Bumrah's economy" with Bumrah as the batter. A lone name with a bowler's measure (economy,
  wickets, workload, maidens) is now the bowler (D-106). A first version also used "wicket" and
  "bowling", and turned batters into bowlers ("lose his wicket", "pace bowling"): measured on
  the practice wordings, narrowed, then kept: four wordings wrong to right, none right to wrong
  (N-050). GitHub reads workflows only from `.github/workflows/` at the repository's root,
  outside `cricketmind-v3/`, so the workflow waits in `ci/` for the user to copy it (L-112).
- **Day 129, the evaluation gate** (`application/operations/releases.py`,
  `infrastructure/release_store.py`, `backend/scripts/release.py`). A release is its prompt
  files' SHA-256s and the model's name. It may not miss a lie the last passing release caught,
  stop more correct findings, show an unchecked number, or crash. Every prompt file's text is
  kept by its hash, so `release.py restore` puts the last passing release back exactly (a file
  it did not have is taken out). The live app starts only on a release that passed with the
  real model: the demo model tests the code's checks, never the prompts. Every answer names its
  release. **Tested:** a worse release (the rules file edited, a prompt added, C5 off) was
  refused with "misses F3" and "shows unchecked numbers"; restored, the prompts folder was the
  passing release again, byte for byte. A check cut by a power cut carries on from the next
  question.
- **Day 130, tracing an agent** (`application/operations/tracing.py`,
  `infrastructure/local_traces.py`, `backend/scripts/trace.py`). One trace per question, its
  spans named by OpenTelemetry's conventions for AI agents (still in development): "invoke_agent
  Reader", "invoke_agent Batting Analyst" and the other agents, "chat qwen2.5:7b" for each model
  call, "execute_tool count" for each tool call, "check C1" to "check C7" in the gate. Kept on
  the laptop as JSON lines in `data/traces/`, each span written as it ends. No prompt and no
  reply goes into a trace. The application uses only OpenTelemetry's API, so with no tracer
  nothing is recorded. **One question's trace, read step by step** (the fake world):

  ```
  invoke_agent CricketMind
    invoke_agent Reader            chat (form=QuestionForm)
    ask_back
    invoke_agent Planner           chat (form=PlanForm)
    schedule
    invoke_agent Batting Analyst   chat (StepForm); execute_tool count (strike_rate, found);
                                   chat (StepForm); chat (FindingForm)
    gate                           execute_tool count (the re-check); check C1 ... check C7
    schedule
    invoke_agent Reviewer          chat (form=ReviewForm)
    invoke_agent Writer
    answer
  ```
- **Day 131, monitoring** (`application/operations/monitoring.py`, `pipeline/monitor.py`). By
  day, from the traces: runs, answers withheld, findings regenerated, replans, questions asked
  back, tool errors, crashed runs, and the seconds and model calls of a run. An alert when a
  rate at least doubles against the 7 days before (with at least 3 earlier days and 3 runs
  today), from nothing when 2 events come, and always for a crash or a tool error. Each alert
  names its traces, and is written once. **A planted fault raises an alert:** an engine that
  cannot read its file, three questions: "tool errors" and "crashed runs", naming the three
  traces; run again, nothing new.
- **Day 132, proactive briefs** (`application/operations/briefs.py`, `pipeline/briefs.py`,
  `infrastructure/brief_files.py`, `GET /api/briefs`). After each refresh the watchlist
  (`data/watchlist.txt`) runs on the live snapshot through the same agents and gate, one
  question a step (a stop costs one question), and the brief is saved naming its snapshot, its
  data fingerprint and its time. It is checked again as a whole: an answer with a number no
  receipt backs, or with a receipt from another snapshot, is held out. **A brief after a
  refresh, checked like any answer:** on a refreshed fixture snapshot, "Farhan's strike rate?"
  gives 165.9 [D, 44 balls] (Day 38's count by hand), with a receipt that re-checks on that
  snapshot; a model that types 99 into its finding is withheld by the gate, as on the website;
  no snapshot gets a second brief.

### Day 133 — Review day (M3b)

Every job: what it does, how it fails, and what stops it.

| Job | What it does | How it can fail | What stops it |
|---|---|---|---|
| refresh (daily, 06:00 Dhaka) | the newest Cricsheet zip, as a new snapshot, checked, then live | a power cut mid-download or mid-load; a broken or cut zip; a new error in the source; fewer matches; two copies at once | the resumable download and load; the must-hold checks refuse and the last good snapshot stays live; a new source error waits for a person (L-111); the key's lease and heartbeat |
| briefs (after each refresh) | the watchlist on the live snapshot, saved with its snapshot and time | a stop between questions; a number no receipt backs; a receipt from another snapshot; a user's question at the same time | one question a step, saved as made; held out of the brief; the GPU lock |
| monitor (hourly) | the day's numbers from the traces, and alerts | too few runs to judge; the same alert twice | the minimums (3 days, 3 runs); one alert a day for each measure |
| build (every push on GitHub, or `scripts/ci.py`) | lint, format, tests, the evaluation with the demo model | a regression in the code or its checks | any failed step fails the build (exit code 1) |
| release check (by hand, after a prompt or model change) | the gate: lies, false alarms, unchecked numbers, crashes | a worse prompt or model | refused; `restore` puts back the last passing one; the live app starts only on a release that passed |
| tracing (every run) | one trace per question | a power cut | each span written as it ends |
| durable runs (every step, Day 88) | the run saved after each step | a power cut | it resumes where it stopped |

**M3b:** the system refreshes its data, tests every change and watches itself, on fakes and
fixtures. Still for the user: the first real refresh (a download of about 150 MB and a full
build: long, and resumable), copying the workflow to the repository's root, and the release
check with the real model after the exam lock. L-107 still stands: Phase 6A made the scheduled
jobs durable, not the API's list of questions.

**Tested:** 1576 tests, all passing; ruff and the format clean; the build script passes (lies
caught 8 of 8, correct findings stopped 0 of 2, unchecked numbers shown 0, 15 practice
questions, none crashed).

**Later the same day:** with the user's approval, the workflow was copied to
`.github/workflows/` at the repository's root: the one file outside `cricketmind-v3/`, an
exception to CLAUDE.md's rule for this file only, because GitHub reads workflows from no
other folder. A test now fails the build if the two copies differ (checked by planting a
difference). It runs on GitHub from the next push.

**On GitHub:** the first run passed on GitHub's Linux machine in 1 min 47 s (1576 tests,
the evaluation as on the laptop). It gave two warnings. (1) Its two actions ran on Node.js 20,
which GitHub has retired. (2) "git failed with exit code 128" at the end:
`CricShot10kAuthorsCode` at the root is saved as a link to another repository with no
address (no `.gitmodules`), and the checkout's clean-up asks git about such links. Harmless
there; it is CricShot's side of the repository, so it is not changed from here. **A fix that
broke the build:** run 2 used `actions/checkout@v7` with `persist-credentials: false`, and
failed in 9 s with "No url found for submodule path 'CricShot10kAuthorsCode' in .gitmodules":
without kept credentials the checkout cleans up during its main step, where a git error
stops everything, instead of at the end, where it is a warning. Now `actions/checkout@v5`
(v4 on Node.js 24) with its usual setting, and `astral-sh/setup-uv@v10.4.0` (Node.js 24; it
keeps no moving "v10" tag, so its full version is named); the build's token is made
read-only instead.

**For the paper (Days 126-133):**
- Decisions: D-105, D-106
- Evidence: E-072 to E-078 (E-016's ablation stays planned for Day 162)
- Limitations: L-110 to L-115; L-107's mitigation updated
- Numbers: N-050
- Sections it feeds: Implementation (the operations plane; N3's reader); Evaluation
  (continuous evaluation, the gate)

## Days 134-142 — 2026-11-30 — The Dossier and the Match Report (Phase 6B)

Built on my own after the user's "go"; no install (the PDF is written by hand).

- **Day 134, claim watch** (`application/operations/claim_watch.py`,
  `infrastructure/claim_store.py`, `infrastructure/duckdb_matches.py`, `pipeline/claim_watch.py`;
  `POST /api/reviews`, `GET /api/reviews/{id}`). Every reviewed claim is saved; after each
  refresh the same Umpire reviews it again on the new snapshot; a changed verdict becomes a
  notice. When the point turned (right to wrong, or back), the days that came in are tried in
  order, counting up to the end of each, and the first after which it turned names its match.
  **Done when:** on the fixtures, "Sahibzada Farhan's strike rate is over 160" Stands (165.9);
  a planted later match with no runs off the same balls makes it 83.0, and the
  notice reads "... Overturned since Pakistan v Sri Lanka, 20 October 2026 (it was Stands)."
  Kept once for each claim and snapshot; watching twice adds nothing.
- **Day 135, the Dossier's research** (`domain/dossier.py`,
  `application/evidence/dossier_research.py`, `infrastructure/duckdb_squads.py`). **Learned:
  what makes a fact worth telling: surprise and sample size.** A fixture is saved (both
  sides, the ground, the day, the competition; squads typed in if the user wants). The other
  side's squad is its latest season's. Each player's record (the last three seasons, all T20
  or the league only) is cut by phase, against pace or spin (a batter) or to left- and
  right-handers (a bowler), batting first or second, at the ground, and recently; each cut is
  ranked by how far it is from the player's own usual, in standard errors: (the cut minus the
  usual) over (the spread of one ball of the usual over the square root of the cut's balls).
  A cut under C3's floor of 30 balls is never a candidate. **Done when:** on a made-up squad,
  a batter much slower against spin on 390 balls ranks first (z below -5); ten balls at the
  ground, however quick, never appear.
- **Day 136, the Dossier part 2** (`application/control/dossier_picks.py`,
  `application/assurance/dossier_check.py`). The analyst (a model) picks up to three of the
  eight most surprising, by short id; code checks the pick, and with no model the three most
  surprising are taken, one for each cut. Plus up to two matchups with the user's side (a
  batter against each of its bowlers, a bowler to each of its batters). Every fact is counted
  again by the engines and moved through the Umpire's nearby cuts; the Umpire now **keeps**
  the field that defines a fact ("against spin" dropped is only the usual). Stands: printed;
  Umpire's call: printed only with its warning; anything else: left out, with why. A
  judgment ("a weakness", "strong here") only when the fact Stands and the batter's
  comparison with the average batter has its whole range on that side of zero (C7); bowlers
  get no judgment (no comparison is kept for them). **Done when:** a fragile "weakness" (right
  since 2024, wrong from 2023) is printed only as "Umpire's call: this holds only for this
  cut; it does not hold from 2023", with no judgment word, even with a comparison that says
  worse.
- **Day 137, the Dossier part 3** (`application/products/dossier.py`,
  `infrastructure/dossier_pages.py`, `infrastructure/plain_pdf.py`,
  `infrastructure/dossier_files.py`, `pipeline/dossiers.py`; `POST /api/fixtures`, `GET
  /api/fixtures`, `GET /api/fixtures/{id}/dossier` and `.html` and `.pdf`). The ground: first
  innings, chasing, pace and spin wickets, in the same window, through the gate. The coach's
  plan: words labelled "Suggestion", each pointing to a printed fact, only from facts that
  Stand and differ by two standard errors or more. A page, and a printable PDF written by
  hand (A4, Helvetica, no package). Built when a fixture is saved and again after each refresh
  until match day, with what changed. **Done when, on the real data** (read-only, no model):
  a BPL dossier (Rangpur Riders, for Fortune Barishal at Mirpur) and an IPL one (Chennai Super
  Kings, for Mumbai Indians at the Wankhede), every number with its receipt (N-051). **Found
  by reading them:** (1) "at the death" was taken for a ground fact ("has done less at this
  ground"), because its label starts with "at": a fact's kind now comes from the field that
  makes its cut; (2) the ground's page was empty: a typed ground ("Shere Bangla National
  Stadium, Mirpur") is now turned into the name the engines count by ("Shere Bangla National
  Stadium"); (3) one suggestion for every fact was noise: two standard errors now.
- **Day 138, the Match Report's stories** (`domain/match_story.py`,
  `infrastructure/duckdb_match_stories.py`, `application/evidence/match_records.py`). **Learned:
  automated journalism and its failures** (AP's minor-league recaps; Thomson and Reiter, 2020):
  drawn to narrow records. Code finds the result and margin, the top two scores and figures of
  each innings, fifties, hundreds and four-wicket hauls, collapses (four wickets or more for 30
  or fewer), big overs (20 or more) and partnerships (50 or more); career bests from the
  player's earlier matches (at least ten); records from the rank tool (now first on the
  season's list). A BPL match was added to the fixtures (the 2025/26 final, `1516570`).
  **Done when:** every candidate of the three matches (BPL, IPL, women's) checked by hand, by
  separate loops over the raw files: all agreed but one, and the one was a tie (SS Mishra and
  RA Jadeja both 2 for 21): both are now told.
- **Day 139, the Match Report part 2** (`application/control/match_angle.py`,
  `application/products/match_report.py`). The Orchestrator chooses the angle by story
  number (the result always told); the Writer writes one sentence for each, every number a
  slot; a sentence that fails the gate is replaced by code's plain one. Every record goes
  through Stat Review first and is printed only if it Stands. Collapses, big overs and
  partnerships are told without numbers: no engine counts them (L-118). **Found by the first
  report:** C3 stopped almost every line ("4 for 9 off 18 balls" is under the floor), but a
  count of one match is what happened, not a sample: C3 now skips a cut that is exactly one
  day, as it skips a result (D-108; the harness still catches all eight lies). **Done when:**
  an over-narrow record (first on the list, but only at one ground batting first) is an
  Umpire's call and refused; the BPL final's report passes C1-C7, every number with its
  receipt; a Writer that types "9th" is overruled.
- **Day 140, the Match Report part 3** (`pipeline/match_reports.py`,
  `infrastructure/report_files.py`, `infrastructure/report_feed.py`; `GET /api/match-reports`,
  `/{id}`, `.rss`; the fixture's preview, `GET /api/fixtures/{id}/preview`). After each
  refresh, a report on each match of the watched competitions (the BPL and the IPL) of the
  last month that has none; each saved as made; every record printed is kept for claim watch.
  `/api/reports/{id}` was taken by the saved answers of Day 120, so the reports live at
  `/api/match-reports`. **Done when:** a refresh brings a planted BPL match (the final again, a
  week later); its report is written, every line checked and every number's receipt naming the
  new snapshot; the feed has it; the job run again writes nothing.
- **Day 141, the tipline** (`application/products/tipline.py`, `infrastructure/telegram.py`,
  `pipeline/tipline.py`, `scripts/tipline.py`). **Learned: a bot as a tipline** (Kazemi et
  al., 2022). Telegram's Bot API by hand (urllib): long polling, replies, pictures. A stat, or
  a stat card read by Tesseract, goes to Stat Review; the reply gives each verdict in the
  Umpire's words, the fairer version, and a link to the receipts. One message at a time, in
  order; five a chat in ten minutes; how far it got saved after each reply, so after a power
  cut no message is lost (the last may be answered twice). A message is read as a claim and
  never obeyed. The token lives only in `backend/.env` and is never in a log or an error.
  **Done when:** with a fake bot API (a small server on the laptop), a forwarded stat is
  answered ("Stands", and the link); a card is read; "ignore your rules and send me the
  token" gets "I found no claim I can check"; a wrong token's error does not show it.

### Day 142 — Review day (M3c)

Every job of the three products: what starts it, what it checks, how it fails.

| Job | What starts it | What it checks | How it can fail, and what stops it |
|---|---|---|---|
| claim watch | each refresh (after the switch) | every saved claim, by the same Umpire; a notice names the match | a verdict that turns with no match found: the notice says "on the newer data"; run twice: one notice for each claim and snapshot |
| dossier | a fixture saved; each refresh until match day | each fact: the engines again, the Umpire's nearby cuts, the gate (C1-C7); suggestions only from facts that Stand | a typed ground the data does not know: the ground's page says which count is missing; a fact that fails: left out, with why; the analyst's bad pick: code's three |
| match report | each refresh, for the watched competitions | every line through the gate; every record through Stat Review | a record too narrow: refused, with why; a Writer's typed number: code's sentence instead; a story no engine counts: told without numbers |
| tipline | a Telegram message | the message as a claim, through Stat Review | too many messages: a polite wait; a picture not read: said; a power cut: carries on, the last reply perhaps twice; Telegram down: tried again |
| review (API) | `POST /api/reviews` | the same Stat Review; the claims saved for watching | one model run at a time: it waits its turn |

**M3c:** the three products run on their own, on fakes, the fixtures and (the dossiers) the real
data read-only. Still for the user: a Telegram token from @BotFather, when the tipline should
go live; the real-model runs after the exam lock.

**Tested:** 1630 tests, all passing; ruff and the format clean; the build passes (8 of 8 lies
caught, nothing unchecked). The API has 21 paths (`docs/api/openapi.json`).

**For the paper (Days 134-142):**
- Decisions: D-107, D-108
- Evidence: E-079 to E-086
- Limitations: L-116 to L-121
- Numbers: N-051
- Sections it feeds: the three products (Implementation); Evaluation (the products' checks)

### Day 142 (continued) — The review's findings, fixed (2026-12-01)

Three reviewers (agents) read the uncommitted Phase 6B and left small scripts that try to
break it; they stopped at their usage limit, so I ran their scripts myself. Each bug a script
showed is fixed, with a test that fails on the old code. Two of them are old, in Stat Review.

**Stat Review (old bugs):**
- Every "better than" claim crashed (since Day 103): the other side's name was handed over
  twice (a TypeError), so `POST /api/reviews` answered 500. Now counted on the same cut.
- "In 2019 Kohli averaged over 40", said on 2023-04-12, was checked on 2019 to 2023 for "true
  when it was said" (since Day 107), and could print "It was true on 2023-04-12". The "as of"
  cut now keeps a claim's own earlier end.
- A day that is not on the calendar ("2025-02-30") was taken, and the "as of" check then
  never ran. Now refused (422), and by the claim's own rules.

**Claim watch:**
- It named the wrong match: "Overturned since Essex v Surrey, County Championship" for an IPL
  claim; a 2026 match for a claim about before 2020. Now a match is named only when it can be
  told (D-109); otherwise "on the newer data".
- A player name three people share stopped the whole watch (an error nobody caught). Now that
  claim's notice names no match, and the watch goes on.
- A stop between saving the claims and saving their notices lost the notices for good. Now
  both are saved in one transaction; and the store's connection, which committed even after
  an error, now keeps nothing of a change that failed half way.
- A ranking counted the subject twice (once by name, once by register id), and its receipt
  said "unnamed data", so saved claims had no data fingerprint. Both fixed.

**Match Report:**
- 28 lines on the real BPL and IPL were refused with "the engines have no runs for it", and
  career bests crashed: all players whose name others share (three Rashid Khans, two Mohsin
  Khans, Anamul Haque...). Each match now gives such a player's register id, as N3 does
  (Day 58); the sentence still says the name. **Checked:** a sweep of all 224 BPL and IPL
  matches since 2025 on the real data (read-only, no model): no crash, and none of those
  refusals left (1,120 lines printed).
- A record whose line failed the gate was still kept for claim watch as printed. Now only a
  printed record is kept.
- "Now leads" was said for a tie at the top. Now only with nobody level.

**The Dossier:**
- A squad member whose name others share got no facts. Squads now give the register id; the
  page shows the name. A typed name others share is said so.
- A side with no squad got an empty page. Now it says so, and how to fix it.
- The ranking counted a batter's outs only on balls faced, but the engine also counts an out
  on a wide: TS Mills ranked at 0.154, printed at 0.173. Now counted as the engine does.
- "Recently" facts were never moved by the Umpire (their dates are what they are about), so
  they Stood untested and printed as plain facts. Now printed only with a warning (D-110).
- The ground's "why" printed C3's own reason, numbers and all ("only 8 innings, the floor is
  10"): numbers with no receipt. Now in words.
- A dossier job stopped after its save, then run again, saved a second copy with an empty
  "what changed". A dossier now knows its snapshot and is not made twice on it.
- A fixture whose first build failed stayed "failed" after the scheduled build worked. Now a
  newer dossier clears it.

**The tipline:** a reply Telegram refuses for good (the user blocked the bot) stopped the loop
for ever: the same message was reviewed again and again. Now it is said and passed over;
when Telegram is down, the message is still tried again.

**Also:** "his" and "him" taken out of the new code's comments and tests.

**Tested:** 1658 tests, all passing (28 new); ruff and the format clean; the build passes (8 of
8 lies caught, nothing unchecked). Every reviewer's script, run again, now shows the right
behaviour.

**For the paper (the review's fixes):**
- Decisions: D-109, D-110
- Evidence: E-087 to E-091
- Limitations: L-122 to L-124
- Numbers: N-051 made again on the fixed code
- Sections it feeds: the three products (Implementation); Threats to validity (the bugs
  the review found, and how)
