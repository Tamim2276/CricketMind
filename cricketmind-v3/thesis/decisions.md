# Design decisions

One entry per decision. Keep the reason honest: "because I tried X and it failed" is better
than a reason invented afterwards. Status moves from **designed** to **built** to
**validated**.

Template:

```markdown
## D-0xx — <short title>
- Date:
- Decision:
- Why:
- Alternatives considered:
- Status: designed | built | validated
- Paper section:
```

---

## D-001 — Rebuild v3 from scratch as a website
- Date: 2026-10-16
- Decision: build CricketMind v3 from an empty folder as a FastAPI backend plus a React
  frontend, following clean architecture. Nothing is copied from the v2 notebook or package.
- Why: the author is learning by building, and a working website is a stronger thesis
  deliverable than a notebook.
- Alternatives considered: extend the v2 notebook/package (faster, but teaches little and
  inherits v2's structure).
- Status: designed
- Paper section: Implementation

## D-002 — Separate folder, branch and package name
- Date: 2026-10-16
- Decision: v3 lives in its own git worktree, `D:\Cricket\cricketmind-v3-work\cricketmind-v3\`,
  on the git branch `cricketmind-v3`; its Python package is `cricketmind_v3`. CricShot keeps
  `D:\Cricket\cricshot-improve\` on its own branch, and neither folder ever switches branch.
- Why: keep CricShot10k (classifier, separate paper) and CricketMind apart. The old
  `cricketmind/` prototype is still imported by CricShot's tests, so it keeps its name.
- Alternatives considered: a separate repository; renaming the old prototype (it would break
  CricShot's tests).
- Status: designed
- Paper section: none (process)

## D-003 — Frontend stack
- Date: 2026-10-16
- Decision: React + TypeScript + Vite + Tailwind CSS + shadcn/ui + TanStack Query + React
  Router, with TypeScript types generated from FastAPI's OpenAPI schema.
- Why: the most widely used stack (help and jobs); real interactivity is needed (upload with
  progress, a live node timeline); generated types keep frontend and backend in agreement.
- Alternatives considered: Next.js (a second server, not needed); Streamlit/Gradio (demos,
  not a website; blur the layers); HTMX + Jinja (simpler, kept as the fallback).
- Status: designed
- Paper section: Implementation

## D-004 — Subject-keyed claim contract
- Date: 2026-10-16
- Decision: agents emit claims as data (metric, subject tuple, value, interval, provenance)
  plus a prose template with references like `{c1}`. A deterministic renderer inserts
  verified values. Agents never type numbers.
- Why: the v2 evaluation showed the gate passes a correct figure attached to the wrong subject,
  and an uncited figure (E-001). Its conclusion named a subject-keyed contract as a requirement.
- Alternatives considered: checking prose with a second LLM (not auditable: an LLM judging an
  LLM); keeping v2's value-only check (known blind spots).
- Status: built (claims and findings Days 7–8, the renderer Day 9; the subject-bound re-query,
  C2, Day 19)
- Paper section: Method (claim contract)

## D-005 — Three provenance classes, still two engines
- Date: 2026-10-16
- Decision: numbers come only from N6 (measured, from the clip), N8 (descriptive) and N9
  (predictive). N6 is a measurement, not a third engine.
- Why: a count of the past and a simulated future need different verification rules.
- Alternatives considered: treating all numbers alike (v2), which cannot check uncertainty.
- Status: designed
- Paper section: Method (provenance)

## D-006 — Uncertainty-faithful wording (check C4)
- Date: 2026-10-16
- Decision: a predictive claim's wording must fall in the probability band that contains its
  point estimate (bands after Kent, 1964: boundaries 0.13, 0.40, 0.60, 0.87). If the 95%
  interval crosses a boundary, a hedge naming the evidence is required. A comparison whose
  interval contains zero must say "no detectable difference".
- Why: v2's N9 interval measures Monte Carlo error only (E-003). With estimation uncertainty
  the interval is about 20 times wider (N-003, N-004). Without a wording check, an agent can
  sound certain about a coin flip.
- Alternatives considered: numbers only, no prose (rejected: the stakeholders need prose);
  no wording check (the v2 behaviour).
- Status: built (the bands Day 16; C4 Days 21–22; refinements in D-029)
- Paper section: Method (Faith Check C4)

## D-007 — Claim-type registry, checked at build time
- Date: 2026-10-16
- Decision: every claim type an agent may assert must resolve to an engine metric. This is
  checked when the graph is built, so a hollow agent is a build failure.
- Why: four v2 agents (Stadium, Compliance, Injury, Sponsorship) assert claims no engine
  computes, and pass the gate because the number they cite is correct (E-002).
- Alternatives considered: catching these at run time with an LLM judge (not auditable).
- Status: built. Day 10: the registry (`domain/registry.py`), 10 claim types, each with its
  engine and the Subject fields it needs; `lookup()` and `missing_keys()`; a name listed
  twice, or keys written without the tuple comma, are refused. Day 11: `check_registry()`
  reports every problem at once: an agent's claim type not on the menu, a menu row with no
  engine, and (added 2026-10-21) a menu row with no words in the renderer, since on Day 10
  only 4 of the 10 had them (E-023). Runs on the real graph from Day 71.
- Paper section: Method (registry)

## D-008 — Roster changes
- Date: 2026-10-16
- Decision: add Bowling Performance (N11g, replacing Sponsorship); reframe Compliance as
  Match Officials (N11i, backed by DRS review data); merge Sponsorship into Content Production.
  Club Operations and Player Representation lose valuation claims until a market engine exists.
- Why: no public data can back compliance or sponsorship claims; every v2 agent reasons about
  the batter, while Cricsheet records the bowler of every delivery.
- Alternatives considered: keeping 12 roles unchanged (hollow agents remain); adding agents
  to raise the count (more routing confusion, no new evidence).
- Status: designed
- Paper section: Method (agents)

## D-009 — N9 scope and uncertainty
- Date: 2026-10-16
- Decision: N9 has Tier 1 (delivery risk) and Tier 2 (matchup counterfactuals); Tier 3
  (batting order, chases) is future work. Intervals include estimation uncertainty (Beta
  posterior, shrinkage toward population rates), and counterfactuals are reported as a
  difference against a baseline.
- Why: Tier 3 costs about four times as much (N9 design note); honest intervals are the
  point of check C4.
- Alternatives considered: Tier 3 now (schedule risk); Monte Carlo error only (v2, misleading).
- Status: designed
- Paper section: Method (engines)

## D-010 — Design parameters (to revisit with data)
- Date: 2026-10-16
- Decision: evidence floor n_min = 30 balls (10 innings and 20 reviews added on Day 20,
  D-030; 30 wickets, and bowler types known for 80% of the wickets in a share, on Day 40, D-043; workload cut-offs 1.5 and
  0.8 on Day 41, D-044); bridge acceptance κ ≥ 0.61 ("substantial", Landis
  and Koch 1977); posture metric acceptance AUC ≥ 0.75; at most 4 active agents; at most 2
  retries and 2 regenerations.
- Why: reasonable starting points. The paper must call them design parameters, not tuned values.
- Alternatives considered: tuning them now (no data yet).
- Status: designed; the classifier's 2 retries are dropped by D-072 (no blind retry)
- Paper section: Method; Limitations (L-010)

## D-011 — Commentary-to-shot bridge, with a go/no-go gate
- Date: 2026-10-16
- Decision: label commentary lines with the 15 shot classes (rules first, then a constrained
  LLM), validate against 500 hand labels, join to Cricsheet deliveries. Go/no-go on licence
  and agreement; the fallback is a hand-labelled evaluation set only.
- Why: Cricsheet has no shot type, and no labelled commentary dataset was found.
- Alternatives considered: aligning broadcast video to deliveries (weeks of fiddly work);
  dropping shot-level statistics.
- Status: designed
- Paper section: Method (evidence); Results (bridge)

## D-012 — Perception through an exported model and a model card
- Date: 2026-10-16
- Decision: CricShot exports the final classifier as TorchScript, plus `classes.json` and a
  model card. CricketMind loads the file and never imports CricShot code. The model card
  states every input step, including which frames are picked (CricShot drops repeated
  frames and crops before sampling, so "15 evenly spaced frames" would be wrong). A parity
  test checks the frame numbers exactly and the crops within a tolerance.
- Why: separation of the two projects; the classifier's accuracy is reported in the CricShot
  paper, not here.
- Alternatives considered: importing CricShot's model code (couples the projects).
- Status: superseded by D-072 (2026-10-29): CricShot hands over its whole agent
- Paper section: Method (perception) — with no accuracy figures

## D-013 — DuckDB for evidence, SQLite for the app
- Date: 2026-10-16
- Decision: the ball-by-ball evidence is a read-only DuckDB file built offline; the website's
  own data (saved reports) lives in SQLite through SQLModel.
- Why: DuckDB is fast at the engines' "filter, count, group" queries; SQLite handles the app's
  many small writes.
- Alternatives considered: one SQLite database for everything (simpler; slower aggregations).
- Status: designed
- Paper section: Implementation

## D-014 — The layer rule is enforced by a test
- Date: 2026-10-16
- Decision: the backend has five layers (`domain`, `application`, `infrastructure`,
  `pipeline`, `api`). `domain/` imports only the standard library; `application/` never
  imports `infrastructure`, `pipeline` or `api`; imports are absolute.
  `tests/unit/test_architecture.py` reads every file's imports with `ast`, without running
  the code, and fails naming the file and the import.
- Why: the claim contract, the registry and the Faith Check live in `domain/`. Keeping it
  free of frameworks keeps those rules fast to test and independent of FastAPI, DuckDB and
  the language model. A wrong import is caught the same minute, not months later.
- Alternatives considered: a written convention with no test (breaks silently); a
  dedicated import-linting tool (one more dependency for two rules).
- Status: built (both rules seen to fail on a planted import, then pass)
- Paper section: Implementation

## D-015 — A claim checks itself when it is made; its wording band is derived, not stored
- Date: 2026-10-16
- Decision: `Claim` (`domain/claims.py`) is frozen and refuses to exist if it breaks one of
  four rules: the id is `c` plus digits; a descriptive claim carries its sample size
  (n ≥ 1); a predictive claim carries a 95% range that contains its value; a measured claim
  names its clip. The wording band shown in the v3 document's example claim
  (`"band": "about even"`) is not stored; it is computed from the value when needed (built
  on Day 16: `band_for` in `domain/wording.py`).
- Why: a malformed claim is stopped where it is made, before it reaches the Faith Check, the
  report or a user. A stored band could disagree with the value it describes.
- Alternatives considered: leaving all validation to the Faith Check (a malformed claim
  travels further and fails further from its cause); storing the band, as in the document's
  example (two sources of truth).
- Status: built (each rule broken once in a test; removing the range check let a 0.9
  prediction with range 0.155 to 0.697 through, and the test failed)
- Paper section: Method (claim contract)

## D-016 — Numbers shown to people round halves up, in decimal arithmetic
- Date: 2026-10-17
- Decision: the renderer (`domain/render.py`) rounds every displayed number with exact
  halves going up, using Python's `decimal` module on the number's shortest written form:
  0.405 → 41%, 0.155 → 16%, 0.145 → 15%, 0.125 → 0.13. Each claim is shown with its tag:
  `[D, 50 balls]`, `[P, range 16% to 70%]`, `[M, clip vid1_0]`.
- Why: people expect halves to round up. Python's default rounds an exact half to the even
  number (0.405 → 40%), and float arithmetic can push a half just below (0.145 × 100 =
  14.4999…, shown as 14%). A reader comparing the report with the engine's value would see
  an unexplained one-point difference.
- Alternatives considered: Python's default formatting (half to even, plus float error);
  `round()` (the same half-to-even rule).
- Status: built (switching to half-even made three tests fail; 0.405 showed as 40%)
- Paper section: Implementation (rendering)

## D-017 — Check C7: a tone word needs a checked comparison
- Date: 2026-10-17
- Decision: a new Faith Check, C7, beyond the architecture document's C1–C6. Tone words
  carry a direction ("strong", "dominates" up; "struggles", "weak" down). A tone word about a
  player needs a comparison claim in the same sentence (`sr_vs_average`, the player against
  the average batter with the same filters, or `sr_difference`) whose whole 95% range is on
  that side of zero. A new fabrication class, F8 (a tone word the numbers do not support),
  joins the harness.
- Why: C1–C6 check every number and its subject, not the words around it: "Kohli struggles
  with the cover drive: {c1}" passes with a strong 142.0 (L-013). A tone word is a hidden
  comparison, and v3 already checks comparisons (C4, "no detectable difference"), so the
  same deterministic idea extends to it.
- Alternatives considered: a second language model judging tone (not auditable, so not a
  gate, as in D-004; it may still help measure); fixed sentence templates only (removes the
  agents' voice); leaving tone unchecked.
- Status: built (C7 on Day 25; F8 in the harness on Day 26: the v3 design without C7 misses
  it, the full gate catches it; E-004, synthetic)
- Paper section: Method (Faith Check); Results (F8)

## D-018 — Every question gets an honest answer, however it is worded
- Date: 2026-10-17
- Decision: N3 sorts each question into one of five kinds (stats, prediction, video, rules,
  can't-check), and every answer starts "I read this as: …". A stats question is one engine
  query: any combination of filters (player, bowler, opposition, venue, season, format,
  innings, phase, bowler type, batting hand) with one measure, so questions nobody listed are
  still answered with checked numbers. Rules questions go to an Explainer (N11m): words only,
  no digits, no named players, labelled "general explanation, not checked against data".
  Questions no data can answer get "I can't check that" and what can be asked instead.
  Phase 10 measures coverage on 230 questions (40 written 5 ways each, plus 30 outside the
  plan's lists), including whether every wording gets the same checked facts.
- Why: people word the same question in many ways and ask things no list foresaw. Answering
  everything confidently is the failure v3 exists to prevent; answering honestly, and
  measuring how much could be proved, is a claim the paper can defend.
- Alternatives considered: the language model writing SQL over the delivery table (most
  LLM-generated cricket SQL runs, but under 29% is semantically correct, N-007, and nothing
  would check it); keeping only the nine claim types (most questions unanswered); answering
  rules questions from the model's memory with numbers (unchecked numbers, against I1).
- Status: designed (Days 40–42, 54, 67, 146–147)
- Paper section: Method (question handling); Evaluation (coverage)

## D-019 — An evaluation built for a journal
- Date: 2026-10-19
- Decision: the evaluation answers the five questions journal reviewers ask. Is it new? A
  systematic literature search on Day 13, and the journal chosen with the supervisor on Day
  14 (not at the end). Is it better than other approaches? Two baselines on the same
  questions: a plain AI with no data or checks, and an AI given the engine's facts but no
  Faith Check (Days 150–152). Does each part matter? An ablation that turns each check off in
  turn (Day 141). Was it tested fairly? A locked 100-question final exam, written on Day 15
  before the system can answer anything, fingerprinted with SHA-256 and run once on Day 149;
  improvements are made only on a separate practice set. Do people find it useful? A small
  blind human study, about 10 raters (Days 153–155), with ethics approval asked for on Day 14.
- Why: a strong idea alone does not get a journal paper accepted; reviewers ask what it is
  compared with, whether each part is needed, whether the test was fair, and whether anyone
  finds it useful. The previous plan compared only with v2 and had no locked test set and no
  human study.
- Alternatives considered: comparing only with v2 (weak: v2 is our own earlier system);
  reporting results on the same questions used to improve the system (overfitting); a large
  field study (beyond a thesis).
- Status: designed
- Paper section: Evaluation; Results

## D-020 — A sport-neutral Subject, and a football case study
- Date: 2026-10-19
- Decision: `Subject` becomes a small shared base with no fields; `CricketSubject` holds the
  cricket filters, and `FootballSubject` (Day 147) the football ones. The checks, the claims,
  the findings and the renderer only ever see a `Subject`. Phase 9b runs the method on open
  football event data with about 10 measures, three agents, the 8-lie test and a locked
  40-question football exam; video is not ported.
- Why: a method shown in two sports with zero changed lines in its checks is evidence that it
  is general, not a cricket trick; Q1 reviewers ask for this. Making `Subject` neutral on Day
  10 costs little; doing it later would mean rewriting checks that already work.
- Alternatives considered: cricket only (weaker generality claim); a generic `Subject` as a
  dictionary of filters (loses the keyword-only, typo-crashes-at-once safety of Day 6); a full
  second product (beyond a thesis).
- Status: partly built. Day 10: `Subject` is an empty base and `CricketSubject(Subject)` has
  13 fields; `Claim` and `missing_keys()` only see a `Subject`, and a subject without a field
  counts that field as missing (tested with a plain `Subject`). `FootballSubject` on Day 147.
- Paper section: Method; Results (generality)

## D-021 — A receipt for every number
- Date: 2026-10-19
- Decision: every claim from an engine carries a receipt: the data snapshot's checksum, the
  exact engine query and the engine's version. A receipt checker re-runs any receipt and
  confirms the number; Phase 10 re-checks every number in the final exam this way.
- Why: anyone, including a reviewer, can re-check any number in any answer, and receipts
  make the comparison with tool-receipt work (NabaOS) and Proof-Carrying Numbers concrete:
  ours carry the statistical query, not only the fact that a tool was called.
- Alternatives considered: logging only (cannot be re-run); signing receipts cryptographically
  (adds little when the engine and data are local and pinned).
- Status: designed (Days 47–48)
- Paper section: Method; Implementation

## D-022 — False premises and trick attempts
- Date: 2026-10-19
- Decision: N3 marks a judgment hidden in a question ("Why is Kohli bad against spin?"); the
  answer checks it like a tone word (C7) and says plainly when the premise is wrong. Text
  inside a question is only ever treated as a question, never as an instruction. The locked
  exam includes 20 such questions.
- Why: a system that answers "why is he bad?" by explaining a weakness that does not exist
  repeats the user's error with apparent authority; answering only checked facts is not
  enough if the question itself is false.
- Alternatives considered: answering the question as asked (repeats false premises);
  refusing every question that contains a judgment (unhelpful).
- Status: designed (Day 76; evaluated on Day 184)
- Paper section: Method; Results

## D-023 — Stronger comparisons: AI checkers, three models, an outside test set
- Date: 2026-10-19
- Decision: the Faith Check is compared with two AI-based checkers (an AI judge and
  Chain-of-Verification) on the 8-lie test; the main experiments are repeated with three
  language models (two local, one online, version and date recorded); and, if released,
  CricBench's English questions are used as a test set written by other researchers.
- Why: the obvious reviewer questions are "why not let another AI check?", "does this depend
  on one model?" and "would it hold on questions you did not write?". New 2026 work on
  checking AI numbers (EG-VAR, VeriFin, tool receipts) makes these comparisons necessary.
- Alternatives considered: one local model only (results could be model-specific); only
  self-written questions (author bias, L-009).
- Status: designed (Days 163–167, 182–187)
- Paper section: Evaluation; Results

## D-024 — The language model sits behind our own port; LangChain is compared, not assumed
- Date: 2026-10-21
- Decision: N3 and every other LLM call go through our own `LLM` port. Day 57 builds the
  `OllamaLLM` adapter (about 30 lines: question plus JSON schema in, JSON out). Day 58 adds a
  second adapter, `LangChainLLM` (`langchain-ollama`), behind the same port. Day 59 runs both
  on the same questions with the same model, prompt and schema; the better score stays, and
  a tie keeps `OllamaLLM` because it is simpler.
- Why: LangChain does not change the model; both adapters send Ollama the same kind of
  request, so any difference should be small. Accuracy comes from the schema, allowed
  values, the checks after the model, a retry with the error, and the read-back. Measuring
  both settles it with numbers instead of opinion. The port keeps the inner layers free of
  LLM libraries and makes the three-model experiment (D-023) one adapter per model.
- Alternatives considered: LangChain only (more layers to understand and fake in tests);
  our adapter only, never compared (a reviewer may ask).
- Status: built (Days 57 and 58): `OllamaLLM` and `LangChainLLM` behind the same port. On
  Day 58 the request LangChain builds was read and matched OllamaLLM's (the same form,
  temperature 0, seed 42, `think` false; it streams), and both check the raw reply with
  the same `read_reply`. Day 59 (N-044): LangChainLLM 60 of 90, OllamaLLM 58, both with
  qwen2.5:7b. By the pre-registered rule LangChainLLM stays; the gap is within luck (one
  wording where OllamaLLM's reply failed twice and the rules took over, one where the
  same request gave another kind), so the paper claims no difference
- Paper section: Implementation (only if the scores differ enough to matter; numbers.md row first)

## D-025 — Every shown number says what it counts, which way it points, and how sure it is
- Date: 2026-10-21
- Decision: each renderer phrase names the unit of its sample size (`[D, 38 innings]`,
  `[D, 120 reviews]`, `[D, 50 balls]`); a difference shows its sign ("+30.0"), and zero has
  none; a gap between two chances is given in percentage points, not percent; a counted
  comparison shows its range like a prediction does (`[D, 100 balls, range -16.0 to +76.0]`).
  `ClaimType.needs_range` marks the claim types that must carry a range (`sr_difference`,
  `sr_vs_average`, and every prediction); C1 enforces it on Day 18. Any range, counted or
  predicted, must hold its own value (Claim rule 4).
- Why: found while writing the six missing phrases on Day 11. Every tag said "balls", so a
  venue average over 38 innings would have read "[D, 38 balls]". "12% more" and "12 points
  more" are different claims (20% × 1.12 = 22.4%, not 32%). And invariant I4 says
  comparisons carry their uncertainty: "+30.0" alone reads as solid, but its range -16 to
  +76 includes zero, which C4 (Day 22) and C7 (Day 25) need to see.
- Alternatives considered: one unit for every claim (wrong for venue and review claims);
  showing ranges only for predictions (a comparison would hide its uncertainty); leaving
  "which claims need a range" to each check (a second list that could drift from the menu).
- Status: built (a phrase removed: 4 tests and the start-up check failed; the range rule
  limited to predictions again: the counted-comparison test failed)
- Paper section: Method (claim contract); Implementation (rendering)

## D-026 — Novelty claims narrowed after the literature search
- Date: 2026-10-21
- Decision: the paper's headline contributions are (1) a subject-keyed re-query for
  statistics whose subject has several filters at once, with the prose's names checked
  against it; (2) uncertainty wording gated against an external engine's interval; and
  (3) tone words and question premises gated by a checked comparison pointing the same way;
  all backed by the journal-grade evaluation. The start-up registry and honest, measured
  coverage are presented as parts of the method, not as new ideas. The slots-and-renderer
  design (PCN), receipts (tool receipts; Thucy) and the fix-retry-withhold loop (GSAR) are
  cited, not claimed.
- Why: the Day 13 search (16 fixed queries, `related_work.md`) found subject binding partly
  done (VeriFin binds operands to period, unit and line item; RAGShield links numbers to
  entities), a tool registry checked at call time (Closed-World Resolution), and a large
  abstention literature. It found the two other problems measured but not gated: models pick
  miscalibrated words for external predictions (Cerda-Mardini et al. 2026), and human
  annotators mark "strong" as an incorrect word in sports summaries (Thomson and Reiter
  2020). Claiming less, and exactly, is safer with reviewers than claiming five things.
- Alternatives considered: keeping the five claims of the v4 document (two are partly done,
  one is minor); dropping subject binding entirely (the multi-filter re-query is still not
  found).
- Status: designed (verdicts at abstract level; confirmed after reading the full texts)
- Paper section: Introduction (contributions); Related work

## D-027 — How the Faith Check is built: pure checks, one asking step, fail closed
- Date: 2026-10-21
- Decision: the seven checks are pure functions in `domain/faith/`, each reading a finding and
  a `Context` (the roster, the engines' answers, the name list) and returning `Failure`s
  (agent, claim, check, reason). `run_checks` runs them in order, cheapest first, and keeps
  every failure, so an agent hears all its mistakes at once. Asking the engines again is the
  one step with input and output; it lives in `application/faith_check.py`, behind the
  `FactSource` port. The gate fails closed: a number nobody re-checked, an engine with no
  answer, an impossible chance, or a check that crashes all hold the finding back with a
  reason. To make the checks possible, a claim names its `source`, and a claim type its
  `unit` and whether it is a `comparison`.
- Why: pure checks are tested in milliseconds without engines, and the architecture test
  keeps `domain/` free of outside code. Collecting every failure saves regeneration rounds.
  A safety gate that crashes, or passes a number by default, fails at its one job.
- Alternatives considered: C2 inside `domain/` holding a port (domain would depend on outer
  code); stopping at the first failure (more rounds of regeneration); letting exceptions
  through (the whole question fails, or worse, a finding passes unchecked).
- Status: built (Days 17–19, 27)
- Paper section: Method (Faith Check); Implementation

## D-028 — C2: "within rounding" means the reader would see the same number
- Date: 2026-10-21
- Decision: C2 passes a value when it shows exactly as the engine's value shows (the
  renderer's own rounding: 142.04 and 142.0 both show "142.0"; 0.4049 shows "40%" and the
  engine's 0.405 "41%", so it fails). A count's sample size must match exactly, and a range
  must match end for end, or both be absent.
- Why: what matters is what the reader sees. A fixed tolerance would either pass numbers
  that display differently or reject ones that display the same. An inflated sample size
  would let a small-sample claim dodge C3.
- Alternatives considered: an absolute tolerance (arbitrary, unit-dependent); a relative
  tolerance (passes visibly different numbers at large values).
- Status: built (Day 19)
- Paper section: Method (C2)

## D-029 — C4 refinements: the word lists, optional words, digit-free hedges
- Date: 2026-10-21
- Decision: (1) The bands keep Kent's edges (0.13, 0.40, 0.60, 0.87; each edge goes to the
  outer band) and the v4 table's words, plus close variants ("very unlikely", "probably",
  "even chance", "highly likely"); "definitely" and "surely" join the words too strong for
  any band. (2) Words are optional: the number and its range speak for themselves, but any
  word about a chance must fit its band, and a word of another band fails. (3) With two
  chances in one sentence, a word may describe either. (4) A hedge for a range that spans
  bands has no digits ("the estimate is very uncertain"), so it passes C5; the numbers are
  in the tag. (5) A difference (`comparison` in the registry) is judged by part 2 only,
  never by bands: a gap of 12 points is not a 12% chance.
- Why: forcing a band word into every sentence would reject honest findings; leaving a
  phrase like "probably" unrecognised would let it through at 20%. The v4 document's hedge
  "on 4 dismissals in 50 balls" would itself fail C5: the design contradicted itself.
- Alternatives considered: a required band word in every sentence (many false alarms);
  hedges with digits (they fail C5).
- Status: built (Days 16, 21, 22); the v4 document's example is corrected at its next revision
- Paper section: Method (C4)

## D-030 — C3: a floor per unit, and a warning whatever the words
- Date: 2026-10-21
- Decision: a count under its floor (30 balls, 10 innings, 20 reviews; design parameters,
  D-010) must carry a warning in its own sentence ("on only a few balls", "a small sample"),
  whatever words surround it. The unit lives in the registry, so C3 and the renderer read
  the same one. The warnings have no digits. For a difference, the engine reports n as the
  smaller of its two samples, so the floor protects the thinner side (Day 39).
- Why: a list of "generalising words" would never be complete ("a liability against spin");
  requiring the warning for every small count does not depend on any list. The plan's own
  example, "on only 6 balls", would have failed C5.
- Alternatives considered: a warning only beside generalising words (leaks); a floor on the
  total of both samples of a difference (hides a thin side).
- Status: built (Day 20; the difference rule on Day 39)
- Paper section: Method (C3); Limitations (L-010)

## D-031 — C5, C6, C7 rules, and the fabrication harness
- Date: 2026-10-21
- Decision: one shared reader splits sentences and finds phrases, longest first, each word
  used once ("as likely as not" is not also "likely"). C5: apart from claim slots and a short
  allowlist (T20, T20I, U-19), no digit in any script. C6: in a sentence with a claim, every
  known name must fill a matching field of at least one claim there; an empty field does not
  match, so the prose cannot narrow a claim ("cover drive" beside an all-shots number); a
  person may fill player, bowler or other bowler. C7: every tone word, in any sentence, needs
  a comparison in its own sentence whose whole range is on its side of zero; "not" or "never"
  one or two words before it turns it around. The harness (Day 26) builds one correct
  synthetic finding, a second correct one with a warned small sample, and nine broken
  versions (F1–F8, F2 two ways), runs v2 mode (exact equality on values, like v2's code), the
  v3 design (no C7) and the full gate, and writes a CSV plus a ledger line (commit, changed
  files, the output's SHA-256).
- Why: one reader for every check means one tokenisation to test. Two correct findings
  measure false alarms; two versions of F2 separate C2 (the claim lies) from C6 (the sentence
  lies). A broken version that silently fails to apply is refused, so a typo cannot pass
  for a caught lie.
- Alternatives considered: separate regular expressions per check; one broken version per
  class (it would hide that C6 is needed when the claim is right but the prose is wrong).
- Status: built (Days 20, 23–26)
- Paper section: Method (C5–C7); Results (containment, E-004)
## D-032 — One pinned Cricsheet snapshot
- Date: 2026-10-21
- Decision: all real data comes from one Cricsheet download, `all_json.zip`, fetched on
  2026-10-21 (23,132 matches; SHA-256 `2c0b9c7d4f86da1d1ba939539d40bb435917c360ecf71661daf6f0a2bd5f8573`),
  kept unchanged in `data/raw/` (git-ignored). Every engine number and every receipt (D-021)
  refers to this snapshot; a newer download would be a new, recorded snapshot.
- Why: the same question must give the same number months later, and a reviewer must be able
  to fetch the same data. Cricsheet updates the zip weekly.
- Alternatives considered: downloading on every run (numbers would drift); the CSV or YAML
  files (JSON is the format Cricsheet documents most fully).
- Status: built (downloaded Day 28; the ingest stores the zip's SHA-256 and refuses a
  database built from another snapshot, Day 31)
- Paper section: Data; Reproducibility
## D-033 — The deliveries table: one row per ball, keyed by position
- Date: 2026-10-21
- Decision: one table, `deliveries`, one row per ball as bowled (wides and no-balls included),
  with the match's facts (format, gender, team type, competition, date, venue) repeated on
  every row so a filter never needs a join. A ball is identified by match, innings, over and
  its position in the over's list (`ball_index`), never by Cricsheet's "9.4", which repeats
  when a ball is bowled again; the database refuses a second row with the same key. Overs
  keep Cricsheet's count from 0. Phases come from a rule per format: T20 and IT20 overs 0–5
  powerplay, 6–14 middle, 15 on death; ODI and ODM 0–9, 10–39, 40 on; Test and first-class
  none. The Hundred (five-ball overs) and super overs get no phase. A ball with two wickets
  keeps the count and the first wicket's details.
- Why: the engines filter and count; repeated match facts cost little in a column store and
  keep every query to one table. Day 28 showed "9.4" twice in one over. The survey of the
  snapshot found 389 matches of The Hundred labelled T20 and 228 super-over innings.
- Alternatives considered: a separate matches table (a join on every query); the ball number
  as the key (not unique); the file's own `powerplays` ranges (not in every file; checked
  against the rule on Day 32).
- Status: built (Day 29: `pipeline/schema.py`; filled by the reader and the load, Days 30–31)
- Paper section: Data
## D-034 — The load: from the zip, in batches, each batch all or nothing
- Date: 2026-10-21
- Decision: the load reads the match files straight from the zip (never unpacked), parses a
  batch of 500, writes one CSV per table and copies them into DuckDB inside one transaction,
  together with a `loaded` row per match and a `problems` row per unreadable file. A power
  cut leaves no half-batch, and a rerun skips every match already loaded or recorded as a
  problem. The CSV files declare `HEADER false`: left to guess, DuckDB took a first row of
  names for a header and dropped it (a test found the missing player on Day 31). Next to the
  balls, three small tables keep each match's result, each innings' target and opening
  powerplay, and each person's register id.
- Why: CLAUDE.md asks that every long job survive a power cut. One transaction per batch is
  the simplest atomic write; COPY from CSV loads about 32,000 balls a second (about 6 minutes
  for the snapshot) where row-by-row inserts would take far longer.
- Alternatives considered: unpacking 23,132 files first (slow, untidy); one transaction for
  everything (a power cut near the end loses it all); a manifest file beside the database
  (two places that can disagree).
- Status: built (Days 30–31)
- Paper section: Data; Reproducibility

## D-035 — The data is checked against itself, with two kinds of rule
- Date: 2026-10-21
- Decision: twelve checks, each a rule and a query for the rows that break it. Nine must
  find nothing (a ball's total is its parts; extras add up; a chase's target is the first
  innings plus one; "won by N runs" is the difference; every loaded match has all its balls
  and a match row; no empty names; every batter and bowler has a register id; every file was
  readable). Three only count real but unusual things for the paper (overs with more legal
  balls than allowed, shortened powerplays, balls with two wickets). Every check is tested by
  spoiling a copy of the fixtures.
- Why: Cricsheet has no innings totals, so the data can only be checked against itself: the
  target and the margin in each file are independent of the balls. Running the checks on
  1,000 real matches found a bug in the reader (an ODI lists three "mandatory" powerplays;
  the reader kept the last, not the opening one) and a gap in a rule (a target reset for
  fewer overs is a rain target even when no rain rule is named).
- Alternatives considered: trusting the source (a bug like the powerplay one would pass
  silently); an outside source of scorecards (licensing; a second pipeline to check).
- Status: built (Day 32); on the full data (Day 37) the pipeline breaks no rule, and 7 of
  25,611 target and margin checks find the source disagreeing with itself (N-015, L-030)
- Paper section: Data (quality)

## D-036 — Finding a player from a name in a question
- Date: 2026-10-21
- Decision: a name is matched in three steps, the closest kind found winning: the whole name
  or an alias ("V. Kohli", "Virat Kohli"); a first name's initial with the surname
  ("Rohit Sharma" -> "RG Sharma"); one part of the name, surname or first name, most-played
  first ("Kohli"; "Mendis" gives both; "Babar" gives Babar Azam before Zulfiqar Babar).
  Dots, case, hyphens and Cricsheet's "(1)" for same-named people are ignored. Full names
  from the player file become aliases. Every candidate is returned in order; N3 shows its
  choice in the read-back.
- Why: on 1,000 real matches, "Shakib" first found nobody: many players are known by their
  first name (Shakib Al Hasan, Tamim Iqbal, Mushfiqur Rahim), which matters for a
  Bangladeshi user base. A strict surname-first order then put Zulfiqar Babar before Babar
  Azam.
- Alternatives considered: fuzzy string distance (unexplainable matches); surname only
  (misses first-name players).
- Status: built (Day 33)
- Paper section: Method (N3, names)

## D-037 — Batting hand and bowler type: from cricketdata, and by hand
- Date: 2026-10-21
- Decision: Route A without R: the cricketdata package's `player_meta` table (16,101
  players, from ESPNcricinfo's player pages) is downloaded once as a CSV from r-universe and
  joined on the Cricsheet id. Its style words are mapped to right or left hand and pace or
  spin (pace words first, so "slow medium" is pace; of two styles, the first); unknown words
  give no label. Route B: a short hand-made file fills gaps and wins over the download. A
  view, `deliveries_full`, joins hand and type to every ball, and the coverage report lists
  the unknown bowlers with the most balls, to label first.
- Why: the engines' filters need bowler type and batting hand; Cricsheet has neither. The
  plan's Route A needed R; the same table is published as a CSV.
- Alternatives considered: installing R; scraping player pages ourselves (terms of use);
  guessing from names (no).
- Status: built (Days 34–35); on the full data a bowler type is known for 96.4% of balls
  and a batting hand for 96.8% (N-014)
- Paper section: Data

## D-038 — Derived tables, and one name per ground
- Date: 2026-10-21
- Decision: four tables for the engines of Phase 4: `innings_scores` (runs with penalties,
  wickets without "retired hurt" or "retired not out", legal balls, won, chasing; M2),
  `venues` (M2), `bowler_days` (legal balls per bowler per match date; M3) and `reviews`
  (who asked, upheld means overturned, the dismissal; M4). A ground is named by the part of
  its name before the first comma, unless that part comes with several different places
  after the comma, when the place is kept: "Lord's" and "Lord's, London" are one ground;
  "County Ground, Bristol" and "County Ground, Taunton" are two.
- Why: on 1,000 real matches, "the part before the comma" alone merged nine County Grounds
  into one; the refined rule turns 208 names into 181 grounds without that error.
- Alternatives considered: the raw venue strings (one ground counted twice); a hand-made
  ground list (does not scale; may come later for the grounds N3 is asked about).
- Status: built (Day 36)
- Paper section: Data; Method (engines M2–M4)

## D-039 — How M1 counts a strike rate and a dismissal rate
- Date: 2026-10-22
- Decision: a ball faced is every ball to the batter except a wide; a no-ball counts (the
  batter could hit it). Strike rate = 100 × runs off the bat ÷ balls faced. Dismissal rate =
  the batter's own dismissals ÷ balls faced, where any wicket of the striker counts except
  "retired hurt" and "retired not out"; an out on a wide (stumped, run out) counts; a run out
  at the non-striker's end is not on a ball the batter faced, so it is not in the rate. n is
  the balls faced. Super overs are left out. No ball faced: no answer. The engine does not
  hide a small sample: it gives n, and C3's floor decides.
- Why: these are the scorers' conventions, so a number can be set against published records:
  Kohli's Test runs come out at exactly 9,230, and his dismissals at 197 (196 as striker, one
  run out as non-striker). The rules are pure functions (`domain/balls.py`,
  `domain/measures.py`), so Day 39's bootstrap can re-use them on resampled balls.
- Alternatives considered: counting non-striker run outs (that is the batting average's
  count, a different measure, and it would add outs on balls the batter did not face);
  dropping small samples inside the engine (C3 does it once, for every claim).
- Status: built (Day 38)
- Paper section: Method (N8 M1)

## D-040 — The delivery repository: SQL picks the balls, Python counts them
- Date: 2026-10-22
- Decision: the engines ask a `DeliveryRepository` port for the balls a subject is about.
  The DuckDB adapter picks them with SQL on `deliveries_full`; the engine counts them in
  plain Python. People are matched on the register id, never on the name. A name that two or
  more players share is refused, not guessed. A subject field the adapter cannot filter by is
  refused, never left out (today it filters by player, bowler, phase and bowler type; shots
  wait for the bridge). Every value goes into the SQL as a `?`. Balls come back in match
  order (date, match, innings, over, ball), so one question always gives one list. Raw SQL,
  not an ORM.
- Why: every counting rule sits in one place and is tested without a database (a fake with
  five balls). On the real data a player's question takes 0.06–0.4 s (Kohli: 42,341 balls).
  A left-out filter would answer a different question with a true-looking number. 161 names
  belong to more than one player (five "Imran Khan"s). Day 39's seeded bootstrap needs the
  same balls in the same order. An ORM is built for editing one row at a time, adds a layer
  over DuckDB, and hides the exact query, which Day 47's receipt must show.
- Alternatives considered: counting in SQL (fast, but the rules would live in SQL, out of
  reach of the fake and the unit tests); matching on names (one player under two names is
  split, two players with one name are merged); an ORM such as SQLAlchemy.
- Status: built (Day 38). The average batter of Day 39 is millions of balls: counted in SQL,
  decided then.
- Paper section: Method (N8; architecture)

## D-041 — The bootstrap: how a range is made
- Date: 2026-10-22
- Decision: a difference's 95% range comes from 20,000 replays with seed 42. A replay has as
  many balls as the sample, each picked at random, repeats allowed. It is drawn as how many of
  each kind of ball come up (one binomial draw per kind, from what is left), which gives the
  same replays as picking one ball at a time. The range keeps the middle 95%: the lowest and
  highest 2.5% are dropped. The two sides are replayed separately, and n is the smaller side
  (D-030). A replay with no ball faced, or a range that misses its own estimate, gives no
  answer.
- Why: the same balls must always give the same range (receipts, Day 47). Picking one ball at
  a time would take about 5 minutes for Kohli's 42,988 balls; counting kinds (48 of them)
  takes about a second. Adding up every possible replay of the v2 example gives exactly
  N-002's [−16, +76]; 20,000 replays land within one run of it (seed 42: [−16, +78]).
- Alternatives considered: one ball at a time (minutes); numpy (a new dependency, and still
  random); a normal-curve range (wrong for small samples, the ones that matter); the BCa
  bootstrap (better for lopsided samples, harder to explain; later, if Day 53's calibration
  asks for it).
- Status: built (Day 39)
- Paper section: Method (N8 M1; C4)

## D-042 — A player against everyone else, like with like
- Date: 2026-10-22
- Decision: `sr_vs_average` sets a player's strike rate against every other batter's under
  the same filters; the player is left out, so the two sides share no ball. Like with like:
  everyone else's strike rate is taken in each of the player's formats and mixed in his
  shares (half his balls in T20s and half in ODIs: half of each). DuckDB counts everyone
  else's balls, grouped by format and kind with the names replaced (`THE_BATTER`,
  `SOMEONE_ELSE`), so the Python counting rules still apply. Their average is taken as fixed
  and only the player's balls are replayed; that needs 20 times the player's balls in each
  of his formats, or there is no answer.
- Why: on the real data, Kohli faced Bumrah only in T20s (108 balls, 147.2), but everyone
  else's balls against Bumrah include 10,146 Test balls (44.1). Pooled, the difference came
  out +77.8; like with like it is +35.8 (N-016). With 20 times the balls, the average's own
  wobble is about a twentieth of the player's (when the spread per ball is alike), so
  leaving it out narrows the range by about 2.5%.
- Alternatives considered: all balls pooled (sets T20 against Test); the same matches only
  (too few balls for the 20 times rule); replaying everyone else's millions of balls as well
  (slow, and changes almost nothing at 20 times the balls); relying on a format filter alone
  (Day 43; a question that names no format would still mix).
- Status: built (Day 39); like with like is by format and gender since Day 42 (D-046)
- Paper section: Method (N8 M1; C7)

## D-043 — M2, a ground's profile: which matches, innings and wickets count
- Date: 2026-10-22
- Decision: M2 gives three numbers for a ground in one format, each a menu row:
  `venue_first_innings_avg`, `venue_chasing_win_share` (new) and `venue_wicket_share`
  (new; pace or spin). Only standard matches count: the format's usual length (120 balls an
  innings in a T20, 300 in an ODI; any length in a Test), so The Hundred and matches cut
  short before the start are left out. A first innings counts when it ran its course: all
  out, every scheduled ball batted, or declared. The chasing share is over limited-overs
  matches with a winner, rain-rule results included; ties and no results are left out, and
  Tests have none. The wicket share is over the bowlers' wickets (bowled, caught, caught and
  bowled, lbw, stumped, hit wicket) whose bowler type is known, and needs that type for 80%
  of them. A new unit, wickets, has a C3 floor of 30. The ground is named by its key from
  D-038 and the format by Cricsheet's match type, until Day 43; a subject with any other
  field filled (a team, a player) gets no answer.
- Why: at Lord's, 61 of 127 T20 first innings are The Hundred's 100 balls; across the data,
  about 5% of T20 and 8% of ODI first innings were cut short (rain, reduced matches). At
  Mirpur the bowler type is known for 99.7% of the wickets. On real grounds the numbers look
  right: spin takes 68% of the Test wickets at Galle and 19% at Lord's.
- Alternatives considered: every innings (rain pulls the average down); a separate rain
  flag (Cricsheet does not mark a reduced match before the start; the length rule finds it);
  a share over all wickets (run outs are nobody's bowling); unknown types counted as a third
  group (the share would shrink as coverage falls). The 30-wicket floor and the 80% rule are
  design parameters (D-010).
- Status: built (Day 40); a ground's men's and women's matches kept apart since Day 42
  (D-046): at Lord's the men's T20 first innings are 90, 29 of them The Hundred's
- Paper section: Method (N8 M2)

## D-044 — M3, a bowler's workload: what counts, and what the flag may say
- Date: 2026-10-22
- Decision: a bowler's load is every ball he bowled, wides, no-balls and super overs
  included. A multi-day match's balls are spread over its days in the order they were
  bowled (a fifth to each day of a five-day Test), because Cricsheet gives a match's dates,
  not each ball's. This week is the 7 days up to and including the day asked about; his
  usual week is a quarter of the 28 days up to and including it, as in Hulin et al. (2014).
  The ratio is this week over his usual week, and n is the 28 days' balls. The flag words
  come from the number, in the renderer: above 1.5 "a spike above his usual week", below 0.8
  "well below his usual week", otherwise "close to his usual week" (design parameters,
  D-010). No answer when he bowled nothing in the 28 days, when the data has no ball of his
  before them (a newcomer's usual week is unknown, not zero), when the day is after the data
  ends, when several players share the name, or when anything but a bowler and a date is
  asked. Never an injury chance (L-003).
- Why: on the real data, putting a Test's balls on its first day (as Day 36's `bowler_days`
  does) hid Bumrah's 327 balls at Melbourne from the week before the Sydney Test: his ratio
  on 4 January 2025, the day he broke down, came out 0.40, "an underload"; spread, it is
  1.32 (N-018). The body bowls a wide, so it is load. A day after the snapshot ends would make
  the week look empty. "A normal load" was dropped as words: the ratio compares him only
  with himself (L-036).
- Alternatives considered: all balls on a match's first day (wrong by up to four days in a
  Test); legal balls only (a wide is still bowled); the uncoupled ratio (the four weeks before
  this one: avoids counting this week twice, but leaves the studies' form); a weighted
  average over the days (proposed in the critiques, not standard in cricket); an absolute-load
  flag (no cut-off with evidence behind it yet).
- Status: built (Day 41). M3 reads the deliveries, not `bowler_days`.
- Paper section: Method (N8 M3); Limitations (L-003, L-036, L-037)

## D-045 — M4, DRS reviews: by team, and never by dismissal type
- Date: 2026-10-22
- Decision: M4 gives a team's review overturn rate, men's or women's: the reviews whose
  decision was changed ("upheld") over those decided ("upheld" or "struck down"). Umpire's
  call is a decision that stood. A technical failure decided nothing and is left out. A
  team's batting and fielding reviews are counted together. There is no rate by dismissal
  type: the menu row now needs a team and a gender, and a dismissal type is an extra field
  that gets no answer.
- Why: Cricsheet keeps no appeal kind with a review; the dismissal is known only when the
  batter ended up out. A batting side's review that succeeded, and a fielding side's that
  failed, leave no dismissal, so a rate by kind would see only the batters' failures and
  the fielders' successes: 0% and 100%. The archive holds 17,153 reviews: 4,704 upheld,
  12,447 struck down (2,094 of them on umpire's call) and 2 technical failures.
- Alternatives considered: a rate by kind over the reviews whose kind is known (lopsided,
  as above); umpire's call as its own outcome (Cricsheet records it as struck down); one rate
  for each side (batters' reviews change the decision more often, 35.0% against 21.4% in
  men's cricket; a filter for Day 43).
- Status: built (Day 42). The load of Day 30 did not keep the review's umpire (recorded for
  16,851 reviews) or its type; a rate by umpire, for N11i, needs a re-load.
- Paper section: Method (N8 M4); Data
- The v4 document's "overturn rates by team and by dismissal type" changes at its next
  revision.

## D-046 — Men's and women's cricket are never mixed
- Date: 2026-10-22
- Decision: a subject has a gender ("male" or "female", Cricsheet's words). A ground or a
  team must name it: the M2 and M4 menu rows need it. A ball carries its gender, and "like
  with like" (D-042) is by format and gender: a man is set against other men's balls only.
  M1 takes gender as a filter. N3 reads a team or ground question that names no gender as
  men's, and says so in its read-back (Day 58), so the engines never guess.
- Why: Cricsheet names a country's men's and women's teams alike ("India"). At Lord's the
  men's T20 first-innings average is 171.1 and the women's 146.4; mixed, it read 167.7. T20
  strike rates are 125.8 for men and 96.9 for women, and women's balls (1.39 of the 11.69
  million) pulled "everyone else" down: Kohli's +10.9 against everyone else is +8.6 against
  other men (N-016).
- Alternatives considered: a default to men's cricket inside the engines (a hidden choice
  nobody sees); separate team names (Cricsheet uses one); a gender filter on Day 43 only
  (the Day 39 and Day 40 numbers would have stayed mixed until then).
- Status: built (Day 42); D-042 and D-043 corrected with it
- Paper section: Method (subjects; N8)

## D-047 — What a format's name means
- Date: 2026-10-22
- Decision: a subject's `match_format` is one of: "Test"; "ODI"; "T20I" (Cricsheet's T20
  between international sides); "T20" (every twenty-over match, club and international,
  with Cricsheet's "IT20" too); or Cricsheet's own codes "IT20", "ODM" (one-day, not ODIs)
  and "MDM" (multi-day, not Tests). Any other name gets no answer.
- Why: Cricsheet files a T20I and an IPL match alike as "T20" (team type tells them apart),
  and keeps "IT20" for 320 other internationals (regional qualifiers). A reader's "T20I"
  means internationals only: Kohli's T20 strike rate mixes in the IPL; his T20I one is
  136.0 on 2,915 balls (N-020).
- Alternatives considered: Cricsheet's codes alone (a reader's "T20I" is not one of them);
  "T20I" with "IT20" in it (they are not the official internationals a reader means).
- Status: built (Day 43). The Hundred's 100-ball matches are "T20" too: fine for rates per
  ball, and M2 leaves them out by length (D-043).
- Paper section: Data; Method (N8 filters)

## D-048 — Filters times measures: one engine, many questions
- Date: 2026-10-22
- Decision: every filter is a Subject field. New fields: `opposition`, `season` ("2024" or
  "2024/25", as Cricsheet writes it), `since` (a year or a day, that day included),
  `innings`, `batting_hand` and `side` (who asked for a review). Each menu row lists the
  fields it may be narrowed by (`filters`); a filled field it neither needs nor lists gets
  no answer, never a quietly different question. A batter's measures take bowler,
  opposition, ground, season, since, format, innings, phase, bowler type and gender; a
  bowler's take the batter (head to head), opposition, ground, season, since, format,
  innings, phase, batting hand and gender. "Opposition" is seen from the side the subject
  is on: a batter's opponents bowled, a bowler's batted. The match filters (format,
  gender, season, since, ground) are one shared piece of SQL for every engine; M2 takes
  season and since, M4 format, season, since and side. Every value goes in as a ?.
- Why: the v4 document's example, "Kohli's batting average against Australia since 2020",
  needs four filters at once; a fixed list of questions would never be finished. A
  question the engine cannot narrow must not be answered as if it had been.
- Alternatives considered: one claim type per question (endless); filters in free text
  (unchecked); language-model SQL (most such SQL runs and is wrong, CricBench).
- Status: built (Day 43)
- Paper section: Method (N8; the registry)

## D-049 — The batting and bowling measures
- Date: 2026-10-22
- Decision: batting (n is the balls faced): runs off the bat; batting average, runs per
  time out, where a run out at the non-striker's end counts as out (matched on the
  player's register id through the names of that match) and a player never out has no
  average; boundary share (balls faced hit for four or six); dot-ball share (balls faced
  with nothing off the bat, so a ball with byes is a dot). Bowling (n is the legal balls):
  wickets the bowler is credited with (bowled, caught, caught and bowled, lbw, stumped,
  hit wicket); economy, runs off the bat plus wides plus no-balls per six legal balls
  (byes, leg byes and penalty runs are not the bowler's); bowling strike rate, legal
  balls per wicket, none without a wicket. Each is a menu row, an engine function and
  renderer words.
- Why: these are the scorers' conventions, so published records can check them: Kohli's
  Test average comes out at 46.85 (9,230 runs, 196 outs on strike and one run out at the
  other end), as published (N-021).
- Alternatives considered: an average over the outs on strike only (misses the run outs a
  batting average counts); economy per ball (cricket reads it per over).
- Status: built (Day 44)
- Paper section: Method (N8 M1)

## D-050 — M5, match results
- Date: 2026-10-22
- Decision: a new engine, N8 M5, reads the matches table. `team_win_share`: of a team's
  matches that someone won, the share it won (ties, draws and no results left out; a new
  unit, matches, with a C3 floor of 10). `match_won_by_runs` and `match_won_by_wickets`:
  the margin of one match, named by its winner, its opponent, its day and its gender. If
  that team did not win it, there is no answer, so a false "X beat Y" fails C2. An
  innings win is not a win "by runs". One match's result is a fact, not a sample: its
  menu row says `sample=False`, and C3's floor skips it.
- Why: the plan's "match results (winner, margin)"; a result names a winner, which is
  text, so the winner goes in the subject and C2 checks it by asking. Real checks:
  Pakistan beat India by 10 wickets on 24 October 2021, Bangladesh beat India by 7
  wickets on 3 November 2019, and the opposite claims get no answer (N-022).
- Alternatives considered: the winner as the claim's value (C2 compares numbers);
  margins inside M1 (they are not counted from balls); a C3 floor of one match.
- Status: built (Day 45). The v4 document lists M1-M4; M5 joins it at its next revision.
- Paper section: Method (N8 M5; C3)

## D-051 — The real FactSource
- Date: 2026-10-22
- Decision: `EngineFactSource` maps each menu metric to its engine function and the
  repository it reads; `engines_on(db)` wires the five DuckDB adapters to one connection.
  A metric with no engine yet, or a clip's number, gets no answer, so the Faith Check
  fails closed on it. Its `sources()` feed the registry check, which now names only the
  rows still to build: weight_transfer (N6) and the two N9 rows.
- Why: the Faith Check had only spoken to a fake. Now C2 asks the real engines: on the
  fixtures a true number passes, and a wrong number, the right number for the wrong
  player, an inflated sample and a player the data does not know each fail (E-027).
- Alternatives considered: each agent calling the engines itself (the gate's own
  re-query is the point: I8); one adapter for all engines (five small ones are easier to
  test).
- Status: built (Day 46)
- Paper section: Method (the Faith Check; N8)

## D-052 — A receipt for every number
- Date: 2026-10-22
- Decision: the real FactSource stamps a receipt on every answer it gives the gate: the
  data's fingerprint, the engine and its version, the exact question as one line of
  canonical JSON (the metric, the subject's filled fields, the clip), and the number with
  its n and range. The fingerprint is one SHA-256 over the Cricsheet zip's own SHA-256 and
  every player's batting hand and bowler type (the inputs from outside the zip). An
  engine's version is a number in `ENGINE_VERSIONS`, raised when one of its counting rules
  changes. A receipt is not part of the number: two facts with the same number are equal
  whatever their receipts. Receipts come from the gate's own re-query, never from an agent.
- Why: invariant I8; anyone can re-make a number. On the real data the fingerprint takes
  0.04 s, and the same question twice gives the same receipt.
- Alternatives considered: a checksum of the DuckDB file (its bytes change when it is
  opened and written, not only when the data does); the git commit as the engine's version
  (the running app may have no git; a hand-raised version says what changed); the SQL text
  in the receipt (an adapter's detail; the question plus the engine's version decide it).
- Status: built (Day 47)
- Paper section: Method (receipts, I8)

## D-053 — The receipt checker
- Date: 2026-10-22
- Decision: `check_receipt` re-asks the engines the receipt's question and compares,
  exactly: the number, n, the range and the engine's name. A receipt from other data is
  not re-run ("other data"); a receipt from an older engine version is re-run and says so.
  `python -m cricketmind_v3.pipeline.check_receipts <database> <receipts file>` reads one
  receipt a line, opens the database read-only, says one line per receipt, and exits 1 if
  any is not confirmed.
- Why: exact comparison works because every engine is deterministic, the bootstrap
  included (seed 42): on the real data, 9 receipts across the five engines were confirmed,
  and a tampered one (Kohli's Test average as 50) was caught (N-023).
- Alternatives considered: comparing within rounding (a tampered 46.86 would pass);
  re-running receipts from other data (a different number would look like tampering).
- Status: built (Day 48); the final exam's receipts are checked on Day 178 (E-022)
- Paper section: Method (receipts); Evaluation

## D-054 — What-if pictures: drawn from the engine, in forms people read correctly
- Date: 2026-10-25
- Decision: a prediction is shown as its sentence first, then pictures drawn only from a
  small summary the engine keeps (with the receipt), never computed in the browser and
  never by the language model: 100 simulated overs as dots, with the range (a quantile
  dotplot in cricket form); the chance of still batting after each ball, with its band (a
  survival "worm"); and for a matchup, the two sides' simulated overs animated side by
  side (hypothetical outcome plots). Labelled "simulated"; shown only once Day 53's
  calibration passes. Built with visx (SVG) and Motion (animation). For a clip, the
  measured skeleton is drawn over the real frames in 2D; a 3D skeleton is a stretch goal
  only. Ball tracking, pitch maps and wagon wheels are never drawn: the data has no line,
  length or direction. Whether the human study compares sentence alone with sentence plus
  dotplot is decided on Day 188.
- Why: people read chances more accurately from discrete outcomes than from curves (Kay
  et al. 2016); text and quantile dotplots kept trust highest over time ("In Dice We
  Trust", CHI 2024); FiveThirtyEight showed 100 dots drawn from 40,000 simulations;
  hypothetical outcome plots beat error bars when comparing two things (Hullman et al.
  2015; Kale et al. 2019). Cricket fans already read CricViz's win-probability worm.
- Alternatives considered: a density curve (harder to read correctly); 3D ball paths
  (would be invented data); a general chart library such as Recharts (too rigid for the
  overs grid) or ECharts (built for large data); pictures drawn by the language model
  (unchecked).
- Status: planned (Days 49, 51-52, 100, 108, 127; optional on Day 188)
- Paper section: System (the report page); Evaluation (the human study, if chosen)

## D-055 — Agentic retrieval, where it cannot touch a number
- Date: 2026-10-25
- Decision: agentic retrieval-augmented generation (an LLM that retrieves, judges what it
  found, and retrieves again) is used in three places, none of which makes a number.
  (1) A third baseline in the evaluation (Days 180-181): the same local model writes SQL on
  the same DuckDB, grades the result, rewrites and retries, at most three rounds, with no
  Faith Check; its numbers are scored like the other systems'. (2) N3's names and grounds
  (Day 58): retrieve candidates from the registers, weigh the question's clues, keep one
  register id or ask which one; at most three look-ups. (3) Optional: the Explainer's
  rules answers (Day 72), with corrective retrieval over the Laws of Cricket and a check
  that every cited clause exists, only if MCC permits storing the Laws. The engines, the
  numbers, the Faith Check and the receipts stay as they are.
- Why: a 2026 reviewer will ask why not agentic RAG; the fair answer is to run it on the
  same exam. On CricBench, models write correct cricket SQL only about a third to a half of
  the time (GPT-4o 33.7%, DeepSeek R1 50.6%). For names, the loop fixes known gaps (L-028,
  L-029, L-031), and research on entity-linking agents and clarifying questions supports
  asking only when candidates stay close. The Laws are words, where retrieval is the right
  tool; MCC reserves their copyright.
- Alternatives considered: agentic RAG at the core (the model would see raw data and make
  numbers, and the cost would no longer be bounded); no agentic retrieval at all (the
  obvious modern baseline missing from the paper); web search for "can't check" questions
  (unverified text in a system built on checked facts).
- Status: planned (Days 58, 72 optional, 164-165)
- Paper section: Evaluation (Baseline 3); Method (N3; the Explainer)

## D-056 — A stronger out-risk model only if the test says so
- Date: 2026-10-25
- Decision: N9.T1 starts simple (Day 49: one out-rate per ball from the batter's record,
  with its Beta uncertainty). Day 50 adds shrinkage, and puts one extra on trial: the risk
  per ball depends on how long the batter has been in (balls faced so far: 1-5, 6-15,
  16-30, after 30), each stage shrunk toward the average the same way. Day 53 decides it:
  fitted on older seasons and tested on the newest, the stages stay only if the Brier score
  is better and the calibration no worse, a rule written down before the run. Other extras
  (recent form, the match situation) are not tried now; line, length, speed, field and
  pitch are not in the data and are never pretended.
- Why: the user asked how to make the simple model stronger; "stronger" must mean "predicts
  better when tested", not "more complicated". Being out early in an innings is a commonly
  held cricket belief, and the balls faced so far can be counted from the data. A model that
  fails calibration is weaker, however detailed.
- Alternatives considered: a full ball-by-ball model with every feature (much more to build
  and test; harder to explain; kept for future work); no extra at all (leaves an obvious,
  testable improvement untried).
- Status: built on Day 50 (D-058); not kept on Day 53 (D-066)
- Paper section: Method (N9 T1); Evaluation (E-007)

## D-057 — N9 T1: the chance of being out within k balls, with an honest range
- Date: 2026-10-25
- Decision: the batter's outs and balls faced under the question's filters (counted as the
  dismissal rate counts them, D-039) give a Beta curve of believable out-rates per ball,
  Beta(0.5 + outs, 0.5 + balls not out on): the Jeffreys prior. 20,000 rates are drawn
  (seed 42); at each, the chance of being out within his next k balls faced is
  1 - (1 - p)^k, what endless replays at that rate would give. The answer is the middle of
  those chances, the range their middle 95%, and n the balls faced. The menu row needs only
  the batter and k; shot, phase, bowler type and the batting filters narrow his past; a shot
  gets no answer until the bridge. The fact keeps a summary for the pictures (D-054): the
  chance of still batting after each ball with its band, and 100 overs played ball by ball
  that stand for the replays; like a receipt, it is not part of the number.
- Why: v2 gave 0.394 with a range of 0.387-0.400, luck only (E-003). The rate itself is
  uncertain: on the same 4 outs in 50 balls the honest answer is 0.405 with a range of
  0.155-0.697 (N-004), about forty times wider, and the replays land within 0.01 of the exact
  answer found by adding up the curve. On real data, Kohli's T20 powerplay against pace
  (2,855 balls) gives 16% (13-20%), Bumrah batting in T20s (107 balls) 51% (32-70%): little
  evidence, wide range. The shot, required before, has no data until Day 129, and Day 53's
  calibration needs real questions.
- Alternatives considered: the point estimate alone (v2's mistake); a flat prior, Beta(1, 1)
  (pulls tiny samples harder); playing balls inside each draw for the answer too (adds luck
  without adding anything); pulling small samples toward other batters (Day 50).
- Status: built (Day 49)
- Paper section: Method (N9 T1)

## D-058 — N9 T1 pulled toward normal (shrinkage); how long he has been in, on trial
- Date: 2026-10-26
- Decision: the prior for a batter's out-rate comes from the other batters under the
  question's filters, in his format and his gender: their normal rate, and how much they
  really differ, found by the method of moments (the spread of their rates, less the share
  luck alone would make). It is a Beta curve worth so many balls, Beta(normal x worth,
  (1 - normal) x worth), and it takes the place of Day 49's Jeffreys prior. Fewer than 30
  other batters (FEW_BATTERS, a design parameter), or no real difference seen between them,
  gives no answer. The menu row now needs the format as well as the batter and k: normal is
  for one kind of cricket (like with like, D-042). On trial (D-056): a question may say how
  many balls he has faced (faced_so_far); then each of his next k balls takes the risk of its
  stage (balls 1-5, 6-15, 16-30, after 30), each stage with its own prior from the others in
  that stage. The stage of a ball is counted on the whole innings (a new derived table,
  ball_stages), so a filter such as the middle overs does not start him again. N9.T1 is
  version 2 (D-052).
- Why: on his own record, 1 out in 2 balls is a 50% risk a ball. Pulled toward normal, a real
  batter out once in his two balls in men's T20s gets 5.9% (2.8-10.5%) for his next ball.
  Big records barely move: Kohli in the T20 powerplay against pace goes from 16.4% to 16.8%
  for his next 6 balls (2,855 balls). Small ones move a lot: Bumrah batting in T20s, from 51%
  to 39% (107 balls; see L-045). The stages matter in the data: the risk a ball falls as the
  batter settles in Tests (2.3% to 1.4%) but rises in T20s (5.0% to 6.4%).
- Alternatives considered: a maximum-likelihood fit of the same curve (harder to explain,
  and it fails in the same cases); a fixed worth (a guess); a wider group of batters when the
  narrow one is too small (a second path that mixes situations); the format left open and
  his own mix of formats used (D-042's way for strike rates; a prediction is about the next
  balls, which are in one format); a stage's prior set relative to his own level in the other
  stages (borrows strength; more to build and explain; future work, not a second try if the
  trial fails, since D-056's rule is fixed before the run).
- Status: built (Day 50); the stages are decided on Day 53
- Paper section: Method (N9 T1)

## D-059 — Normal is for batters who bat where he bats
- Date: 2026-10-26
- Decision: the prior of D-058 comes only from the other batters' balls faced batting in
  the same part of the order as him: the top (places 1-3), the middle (4-7) or the tail (8
  on). His place is where he faced the most balls under the question's filters (the top
  first, if two are level); a nightwatchman's few balls do not move him. A batter's place in
  an innings is the order he came in, from the first ball he was seen on at either end (a
  derived table, batting_slots; the striker before the non-striker on the first ball). His
  own record stays all his balls. On trial with the stages: Day 53 compares this prior with
  the prior from every batter, by the same rule (D-056), written down before the run.
- Why: found the same day (L-045). Pulled toward every batter, a tailender looks safer than
  he is: the tail is out 9.22% a ball in men's T20s, the top order 4.82%. Bumrah batting in
  T20s (107 balls) went from 51% on his own record to 39% pulled toward everyone; pulled
  toward the tail he is 48% (33-63%). A tailender out once in his only two balls gets 9.9%
  for his next, not 5.9%. Top-order batters barely change (Kohli 16.8%). Batters in one part
  of the order also differ less from each other: the top's prior is worth 281 balls, every
  batter's 139.
- Alternatives considered: his place in each innings, not his usual one (the same batter
  would be pulled toward different groups ball by ball); exact places (too few batters at
  each); a prior that also leans on his batting average (borrows from other numbers; more to
  explain); leaving it as a limitation (a known, large bias, and the data to fix it exists).
- Status: built (Day 50); kept on Day 53 (D-066)
- Paper section: Method (N9 T1)

## D-060 — The prior is fitted by maximum likelihood, not the method of moments
- Date: 2026-10-26
- Decision: the prior of D-058 is fitted by maximum likelihood: the normal rate and the
  worth under which the other batters' records were the most likely (a Beta curve behind
  each batter's rate, the beta-binomial), found by golden-section search, the worth then
  the normal rate, five times over. No prior, so no answer, when there are fewer than 30
  others, when every one faced a single ball, or when the fit finds no sign at all that
  batters differ (the worth at its ceiling of a million balls): pulled all the way to
  normal, the range would be falsely sure. N9.T1 is version 3 (D-052).
- Why: found on Day 51, while fitting how much meetings matter. A batter bats until he is
  out, so his balls depend on his outs; the method of moments assumes the balls were fixed
  beforehand, the likelihood does not mind (the likelihood principle). On made-up innings
  with a known truth, the moments found 5.26% and worth 163 for 5.5% and 200, and 1.47% for
  a Test-like 1.7% (too low: the good batters last longest, so a balls-weighted rate leans
  to them); the likelihood found 5.51% and 182, and 1.70%. For meetings the moments were far
  off: worth 7 when meetings add nothing, 6 when they are worth 50; the likelihood found
  1,167 and 53. On real data, top-order men in T20s: 5.22% and worth 683, where the moments
  said 4.82% and 277. In the fixtures, 11 batters showed no difference, and the fit would
  have pulled Farhan to a range of 27.6-28.0%: hence the refusal at the ceiling.
- Alternatives considered: keeping the moments (biased, and badly so for meetings); a full
  Bayesian fit that also carries the doubt in the normal rate and the worth (more honest for
  small groups; slower; future work, L-049); a fixed worth (a guess).
- Status: built (Day 51)
- Paper section: Method (N9)

## D-061 — N9 T2: what if this bowler bowled instead of that one?
- Date: 2026-10-26
- Decision: the question names the batter, the bowler of the what-if, the bowler he would
  replace, k and the format; the phase, venue, season, since, innings and gender narrow it
  (a bowler type or an opposition does not apply to two named bowlers). Every ball under
  the filters, in his kind of cricket and his part of the order (D-059), gives three
  records: his against every bowler, pulled toward batters like him; each bowler's against
  batters in that part of the order, pulled toward normal for bowlers; and their meetings.
  What to expect when they meet is the odds rule (Bill James's log5): his odds of being out
  times the bowler's, over the normal odds (every ball's rate). The meetings nudge that
  only as far as meetings are worth, fitted by maximum likelihood over every pair (D-060).
  Each of 20,000 replays draws one batter and one of each bowler, so the difference is the
  bowler alone, not luck: the answer is the chance against the bowler minus the chance
  against the other, with the middle 95% of the differences; a range across zero is "no
  detectable difference" (C4). n is the thinnest record the answer rests on (his balls,
  each bowler's balls to batters like him), not the meetings, which may be none. For the
  pictures (D-054), both sides keep their 100 overs, paired over for over with the same
  luck. N9.T2 is version 1. The menu row changes: the phase is a filter, not a need, and the
  format is needed (D-058).
- Why: meetings are few (Kohli and Bumrah: 5 outs in 102 balls in T20s) and, the data
  shows, add almost nothing beyond the two records: in men's T20s the fit puts them at its
  ceiling, in Tests at about 8,000 to 25,000 balls. Baseball found the same for batter
  against pitcher (Tango, Lichtman and Dolphin, 2007). So most real what-ifs come out as
  "no detectable difference": Kohli in T20s, Bumrah instead of Shami, +0.0 points (-2.5 to
  +2.5). A made-up field where meetings do matter shows the engine then listens to them.
- Alternatives considered: the meetings alone, pulled toward normal (5 in 102 is mostly
  luck, and it ignores who they are); T1 with the bowler as a filter (pulls toward other
  batters against that bowler, ignoring the batter); his record alone (ignores the bowler);
  two independent simulations (the difference would carry his doubt twice); n as the
  meetings (would refuse most what-ifs that the two records answer well).
- Status: built (Days 51-52); calibrated on Day 53
- Paper section: Method (N9 T2)

## D-062 — An ML baseline for the out-risk engine, judged by the same test
- Date: 2026-10-26
- Decision: after Day 53's calibration, on its exact split (fitted on the older seasons,
  tested on the newest) and the same questions, two machine-learning models predict the
  same thing as N9 T1, the chance of being out within the next k balls: logistic
  regression, and gradient-boosted trees (scikit-learn). Their inputs are only what the
  data holds at the moment of the ball, from matches before that day: the batter's and the
  bowler's records, the format, phase, balls faced so far, place in the order, innings,
  wickets down, and the chase (runs needed, balls left). No line, length, speed, field or
  pitch: the data has none (L-044). The rule, written down on Day 53 before any model is
  fitted: an ML model is taken up only if its Brier score is better than N9 T1's by more
  than the score's own uncertainty (a paired bootstrap over the test balls), its
  calibration is no worse, and it can give an honest range; otherwise it is reported as a
  baseline. Taken up, it would go through the same receipts and Faith Check: seeded,
  versioned, run again to check. The code stays apart from the engines (an evaluation
  script), so the domain stays plain Python. The result goes in the paper either way.
- Why: the user asked whether the predictions should come from an ML or DL model run again
  and again. N9 already runs a model 20,000 times; the honest test of ML is whether it
  predicts the newest season better (D-056's rule: stronger only if tested). On these
  inputs, who faced whom and the match situation, a learned model may add the situation,
  or may add nothing; a paper that tried it and reports the outcome is stronger.
- Alternatives considered: a deep network (needs far more data, harder to calibrate, and on
  table data gradient-boosted trees usually match or beat deep networks: Grinsztajn et al.,
  NeurIPS 2022); ML instead of N9 from the start (no honest range, small samples learned as
  noise, and hard to check by receipt); no baseline (leaves the obvious question open).
- Status: planned (rule and features written on Day 53; run on Day 54; joined by tabular
  transformers and the ball model on Day 157; in Day 161's evaluation plan)
- Paper section: Evaluation (N9 against ML baselines)

## D-063 — Learned models wherever they can be tested fairly
- Date: 2026-10-26
- Decision: machine learning, deep learning and transformers are tried wherever a fair test
  exists, as an engine, as a helper that never makes a number, or as a comparison:
  (1) the ball model, a small transformer trained on every ball, against N9 T1 and T2
  (Phase 9c, D-064); (2) plain ML (logistic regression, gradient-boosted trees; Day 54,
  D-062) and tabular transformers (TabPFN-2.5, TabICL; Day 157); (3) "batters like him" from
  learned player vectors, against batting place (Day 158); (4) a third AI checker, an open
  hallucination detector (LettuceDetect, MiniCheck or HHEM-2.1; Day 165); (5) a small
  fine-tuned router (SetFit) beside the keyword and LLM routers (Day 173); (6) small models
  for reading a question: GLiNER for names, Qwen3-Embedding to match them to the register,
  SetFit for the kind (Day 176); (7) prompts tuned by DSPy beside hand-written ones (Day
  177); (8) a transformer pose model (ViTPose) beside the first (Day 125); (9) the bridge's
  labels distilled into a small fine-tuned transformer (ModernBERT) beside the rules and the
  LLM (Day 137); (10) with MCC's permission, hybrid retrieval over the Laws (Day 72). Each
  has a rule written before its run. A learned model makes a number a user sees only behind
  the engine port, with receipts the Faith Check can ask again (rules 6 and 10); none is
  trained or tuned on the locked exams; GPU work follows the device rule and is resumable;
  the CricShot classifier's accuracy stays out, and video classifiers are compared only in
  CricShot's paper.
- Why: the user asked for ML, DL and transformers wherever they can be used, at least for
  comparison. A thesis that tries the modern methods and reports where they help and where
  they do not is stronger than one that never tries. The search (2026-10-26) found no
  transformer trained on ball-by-ball cricket, while football has event transformers
  (Mendes-Neves et al., 2024; EventGPT and ScoutGPT, 2025-26): a gap the ball model fills. A
  small encoder beat a zero-shot LLM at a fixed sorting task in one test (SetFit 91% against
  69%); hallucination detectors are small and fast (LettuceDetect, 2025); tabular
  transformers are now strong (TabPFN-2.5; TabICL, ICML 2025); transformer pose models are
  usually more accurate than MediaPipe, which is faster.
- Alternatives considered: a transformer instead of N9 from the start (no honest range of its
  own, hard to check, small samples learned as noise); video classifiers compared here (that
  is CricShot's paper); large models only through an API (cost, and the locked exam must run
  locally too).
- Status: planned (Days 54, 72, 125, 137, 152-160, 165, 173, 176, 177)
- Paper section: Method; Evaluation (learned models against the simpler ones)

## D-064 — The ball model: a small transformer on every ball, and its rule
- Date: 2026-10-26
- Decision: each innings is a sequence of balls, each ball a few tokens: the match state
  (format, gender, innings, over, wickets down, runs and the chase), the batter, the bowler,
  his place in the order, his balls faced so far, and the outcome (a dot, runs, extras, the
  kind of wicket). A small decoder-only transformer, about ten million weights, learns to
  predict each ball from those before it, trained only on the seasons Day 53 fits on. Its
  chance of a wicket on each ball, rolled forward 20,000 times, gives the chance of being out
  within k balls; swapping the bowler gives the what-if. Five copies trained with different
  seeds (a deep ensemble) give the range; temperature scaling on a held-out season
  calibrates it; if its 95% ranges do not hold about 95% of the time, Venn-Abers or conformal
  calibration is tried, and said. The size, inputs and training budget are written down
  before the first run. The rule, written now, before any training: it is taken up as an
  engine only if, on the newest season, its Brier score beats N9's by more than the score's
  own uncertainty (a paired bootstrap over the test balls), its calibration is no worse, and
  its ranges hold. Then it runs behind the engine port with receipts: its weights' SHA-256 as
  its version, inference on the CPU, seeded rollouts. Otherwise it is a reported baseline.
  Its batter and bowler vectors are tried as "batters like him" against batting place
  (D-059), by the same rule. Training resumes after a power cut and never shares the GPU
  with CricShot.
- Why: N9 knows a batter, a bowler and a few situations; a sequence model could also learn
  the match situation, the moment in the innings and how players meet, from 11.7 million
  balls. No cricket work found trains a transformer on ball-by-ball sequences; football's
  Large Event Models do it for events (Mendes-Neves et al., 2024), and (batter|pitcher)2vec
  learned players from baseball's at-bats (Alcorn, 2018). The fair test decides; either
  outcome is a result.
- Alternatives considered: an LSTM (used in cricket win-probability work; weaker over long
  sequences); a large pretrained LLM reading balls as text (slow, costly, hard to
  calibrate); a table model on single balls (no sequence; tried as a baseline on Day 157).
- Status: planned (Phase 9c, Days 152-160)
- Paper section: Method (the ball model); Evaluation

## D-065 — The Faith Check's word lists against models that judge meaning
- Date: 2026-10-26
- Decision: on Day 166, the word lists of C3 (warnings), C4 (hedges and band words), C6
  (names) and C7 (tone words) are set against small transformers that judge meaning: a
  DeBERTa-v3 model trained for natural-language inference, for hedges, certainty and tone,
  and GLiNER for names. The test set is written first: each of the 8 lies and each correct
  finding rewritten five ways ("struggles against spin", "is all at sea against spin"),
  labelled before running, never taken from a locked exam. Both judge every version; for
  each check, the lies missed and the honest findings wrongly stopped are counted. The rule,
  written now: a model is taken into the gate only if it catches lies the lists miss without
  stopping more honest findings than the lists do, and runs the same way every time on the
  CPU. Even then it is a second reader: it can stop a finding, never let one through that
  the lists stop, and its reason names the sentence it judged. Otherwise the lists stay,
  and the measured misses go in the paper.
- Why: the user asked whether finished work needs ML or a comparison. The counting engines
  and the exact checks (C1, C2, C5) do not: they have one right answer. The word lists do:
  their known weakness is that a word not on a list slips past (L-019), and a model that
  reads meaning may catch paraphrases. Measuring both turns a written weakness into a
  result, whichever way it goes.
- Alternatives considered: replacing the lists with a model (a gate whose reasons cannot be
  read, and that can let a lie through); growing the lists by hand only (never measured
  against paraphrase); the hallucination detector of Day 165 alone (it judges a whole
  finding, not which word failed which check).
- Status: planned (Day 166)
- Paper section: Evaluation (the word lists against meaning); Limitations (L-019)

## D-066 — Day 53's verdicts: batting place kept, stages out, and how calibrated it is
- Date: 2026-10-26
- Decision: by the rules written before the run (`thesis/prereg/day53_calibration.md`,
  SHA-256 1a7070c9...ff34), on every test ball of men's and women's T20s, men's ODIs and
  men's Tests after 2025-10-14, fitted only on the matches before: the prior by batting
  place stays (B over A, D-059); the stages do not (C over B, D-056): they leave the engine
  and the menu (`faced_so_far`), and stay only as a baseline for Day 157. The engine's
  chances are called calibrated, per ball and within 6 balls, on men's and women's T20s and
  men's ODIs, but not on men's Tests, where the gap is 13% of the mean chance, above rule
  3's 10%: the paper says so, and any recalibration is a later decision, fitted on the
  validation year, never on the test year. T2 adds nothing measurable per ball over T1;
  it stays for what-ifs, whose differences then come out as "no detectable difference",
  as they should.
- Why: per ball, Brier(B) - Brier(A) has a 95% range of -0.0000317 to -0.0000125, wholly
  below zero, and B's calibration gap is the smallest (0.00103 against A's 0.00166);
  Brier(C) - Brier(B) ranges from -0.0000180 to +0.0000013, so C's edge may be luck. The
  shrinkage itself earns its place: his record alone (Day 49) scores 0.047443 with a gap of
  0.00999; pulled toward normal, 0.045655 and 0.00103, ten times better calibrated. The
  engine, asked itself on 30 moments, agreed with the run to 0.075 points at most.
- Alternatives considered: deciding per kind of cricket (C was better on Tests; but the rule
  was pooled and set before the run, and a new per-kind rule now would be fitted to the
  test year); a looser rule (better Brier alone, with no allowance for luck: written before
  as stricter, and kept so).
- Status: decided (Day 53); the stages left the engine and the menu in the commit after
  033b4b7, Day 53's own
- Paper section: Evaluation (calibration; the two trials)

## D-067 — Day 54's ML verdict, and what "taking N9's place" can mean today
- Date: 2026-10-26
- Decision: by the pre-registered rule (section 7): logistic regression is a baseline (its
  Brier score is lower by more than luck, but its calibration is clearly worse); the
  gradient-boosted trees pass the rule's first two parts (Brier lower by more than luck,
  calibration not clearly worse), and its third, an honest range from 20 refits on
  resampled training matches, is run as its own resumable step (`--ranges`). But the trees
  learn from the match itself (the score, the wickets, the balls left, the bowler), and a
  question to the engine carries none of it. An exploratory run, not pre-registered and
  deciding nothing, gave the same trees only what a question carries: they still beat N9,
  by about half as much. So the menu's questions stay N9's for now: the pre-registered trees
  cannot answer a question that does not state the match, and the question-only trees were
  not pre-registered. The trees become the bar Phase 9c's ball model (which reads the match
  too) must clear; a menu that can carry the match situation, with receipts for a learned
  engine, is taken up there (Days 156, 159); and the question-only trees join Day 157's
  table, pre-registered before it runs.
- Why: on 487,381 test balls the trees score a Brier of 0.045590 against N9's 0.045882 (95%
  range of the difference -0.00032 to -0.00026), and on men's Tests they are calibrated (gap
  8% of the mean) where N9 is not (13%). A model is only as useful as the questions it can
  be asked: filling a missing match situation with an average would be an invented input.
- Alternatives considered: replacing N9 with the trees now, guessing the match situation when
  a question lacks it (invented inputs); calling the trees a baseline whatever the rule said
  (ignores the result); counting the exploratory run as a verdict (fitted after seeing the
  pre-registered result).
- Status: decided (Day 54). The honest-range step ran on 2026-10-27 (N-043): the trees pass
  all three parts of the rule, and the verdict stands for the reasons above, since the
  rule's passing model still cannot be asked a question that does not state the match.
  Its range is the doubt of the fit, not of the batter's rate (L-064). Phase 9c takes the
  rest up
- Paper section: Evaluation (N9 against ML baselines)

## D-068 — The engine report, and receipts that hold to the last digit
- Date: 2026-10-26
- Decision: the engine report (M2) is a script: it asks the real engines 29 questions from
  Days 39 to 52, sets M1 against five published career records, counts L-034's near-zero
  ranges over 150 real ranges, and copies in the calibration and the ML baseline; every
  engine number carries a receipt, and all are checked again on the same data before the
  report is written. Every query whose rows an engine sums over is ordered: the pairs
  (T2), and the others' tally (M1), with a test pinning the pairs' order.
- Why: the first run confirmed 192 of 194 receipts. The two failures were T2's: DuckDB's
  GROUP BY handed the pairs back in a different order each run, the sums came out in
  another order, and the fitted prior moved in its eighth digit. Receipts are checked to the
  last digit, so the engine must give the very same number every time. After the fix: 194
  of 194, and T2 the same on two runs.
- Alternatives considered: checking receipts to a tolerance (a tolerance hides real changes
  too); rounding engine answers (the same, earlier).
- Status: built (Day 54)
- Paper section: Method (receipts); Evaluation (the engine report)

## D-069 — N9 mixed with ML: three ensembles, on Day 157
- Date: 2026-10-27
- Decision: Day 157 adds three mixes of N9's chance with the question-only trees (the
  trees given only what a question carries, D-067), so that every mix can answer the
  menu's questions: (1) the two chances averaged, nothing learned; (2) stacking, a logistic
  regression on the two chances, its weights learned on the validation year from N9 and
  trees fitted on the years before it, then used with both fitted on every train year;
  (3) boosted trees that start from N9's chance and learn only a correction (LightGBM's
  starting score), whose range is N9's Beta curve moved by the correction, so it carries
  the batter's doubt as well as the fit's (L-064). The three are fixed today, written into
  Day 157's pre-registration before the run, judged by Day 54's rule (D-062), and all
  reported; none is picked after the run. A mix that passes the rule could answer the
  menu's questions, so it would need receipts the way Day 159 gives them to the ball model.
- Why: the user asked whether the statistical model and ML could be used together. A mix
  helps when two models make different mistakes; N9 is sure where data is thick and
  careful where it is thin, and the trees find patterns N9 has no slot for. The trees
  already take N9's batter rate as an input, so the gain may be small; only the test can
  say. Mixing only the question-only trees keeps the mix askable, which the full trees are
  not.
- Alternatives considered: trying mixes on the test year now (it has been looked at, so a
  mix picked after seeing it could win by luck); mixing the full trees (they need the match
  situation no question carries); more than three mixes (each one more is one more chance
  to win by luck); a new plan day (Day 157 already holds the table every model joins).
- Status: planned (Day 157)
- Paper section: Evaluation (N9 against ML)

## D-070 — The final exam is written by friends while Phase 5 is built
- Date: 2026-10-28
- Decision: the locked final exam (Day 15) is written only by four friends, 30 questions
  each from the Day 15 guide (80 wordings, 20 unusual questions, 20 tricky ones), and the
  user neither writes nor reads any of it. The friends' files are joined by a script that
  prints only the row count and the SHA-256, never a question. Phase 5 is built meanwhile,
  under three rules: the friends do not see CricketMind work until they have sent their
  files; the user never opens them; and the exam is locked (its SHA-256 in E-013,
  committed) before Day 67, the first day the system gives a real answer. Day 55 (stubs
  only) is built before the lock.
- Why: the exam was to be locked before Phase 5 (journal, 2026-10-21) so that its builder
  could not write or study it. If the builder writes none of it and never sees it, that
  risk is gone, and the date that still matters is the first real answer: the guide tells
  the friends their questions come before the system can answer anything.
- Alternatives considered: waiting for the exam before Day 55 (the same fairness, a longer
  wait); the user writing part of it, as the plan first allowed (the builder has now seen
  the engines' menu on Days 39 to 54, which could bias the questions without meaning to).
- Status: decided; the lock is due before Day 67
- Paper section: Evaluation (the locked exam)

## D-071 — The graph's first branch, its tools, and N3's rules
- Date: 2026-10-29
- Decision: (1) the graph starts with a branch: with a clip, the video nodes and N3 run
  side by side; without one, only N3, and the video nodes never run. (2) Shot DNA (N6) is a
  deferred node: it waits until every node still running has finished, so it runs once,
  after the video and the question or after the question alone; a list join cannot do
  both, since without a clip two of its three inputs never come. (3) What the nodes are
  given (the names N3 knows now; the language model and the engines later) comes in a
  `GraphContext` passed when the graph runs, not in the state, and N3 refuses to run
  without it. (4) Until Day 58, N3 reads by rules, with the Faith Check's own gazetteer
  (C6): the same names, shots, phases and bowler types are used to read a question and
  to check an answer. A name two players share is left empty, never guessed.
- Why: a text question should not pass through the video path; the state is the
  question's notebook, and a table of every player is not part of any one question; a
  graph that runs quietly without its names would read every player as nobody. One
  vocabulary for reading and checking means a word the checks know is a word N3 can read.
- Alternatives considered: two list joins into N6 with a second arrow from N3 (works, but
  draws N3's arrow twice and hides the reason); the names in the state; a module-level
  table of famous players; reading names from capital letters (misreads "What", "Test").
- Status: built (Day 56)
- Paper section: Implementation (the graph)

## D-072 — CricShot hands over its whole agent as the classifier node
- Date: 2026-10-29
- Decision: CricShot no longer exports one classifier. On Day 112 it hands over a frozen
  package: its shot-classification agent as a LangGraph subgraph, which CricketMind adds as
  one node (N2–N5); the trained weights of every model in it, with checksums; `classes.json`;
  a model card per model; an agent card (the models, the confidence threshold, the vote
  weights, the exact input step by step); and, for the 20 parity clips, the frame numbers,
  the crops, each model's probabilities and the final answer. The agent takes the raw clip
  and does the frame picking, the batter crop and the quality check itself; a fast model
  answers easy clips, and unsure ones go to experts that see the clip differently (motion,
  single frames, pose), whose weighted vote decides. It answers with the label, its
  confidence, the top 3, a status (`ok`, `low_confidence`, `cannot_classify`), the models
  asked and what each said, the frames that mattered, and the batter track: every frame
  the crop step kept, numbered from 0 as OpenCV decodes the raw clip before dedupe, with
  its crop box in original pixels and the 15 classifier frames marked. Pose (N2b) runs on
  the original frames inside those boxes; the agent card holds only the picking rule, the
  picks are per clip. CricketMind never imports from
  CricShot's repository, only this package, and changes none of its models, weights or
  threshold. The classifier's blind retry goes: the same model on the same frames gives the
  same answer, and the agent's own route is the retry; `low_confidence` is the
  low-confidence exit and `cannot_classify` a new one. No CricShot accuracy appears
  anywhere in CricketMind; it describes the agent's design only.
- Why: CricShot's own decision, sent as `notes/to_cricketmind_phase8.md` from its side
  (2026-10-29). The agent is already a confidence gate, so a second one in CricketMind
  would only repeat it; and with the frames picked inside the agent, CricketMind can no
  longer feed the model frames it never trained on, the risk D-012's parity test guarded.
  TorchScript is deprecated in torch 2.13 and some video models may not convert, so the
  package is weights plus model code, or `torch.export`, decided at export time.
- Alternatives considered: D-012's single TorchScript file (one model, no experts, and
  CricketMind rebuilding the frame picking it could get wrong); importing CricShot's
  repository directly (couples the projects: any change there changes CricketMind).
- Consequences: Days 112–121 and 127 changed (the plan, 2026-10-29); D-010's two
  classifier retries are dropped; the v4 document's N1–N5 section and its figure's retry
  loop change at its next revision; L-068.
- Status: planned (Days 112–128); the agent is built after CricShot's Phase 4
- Paper section: Method (perception), with no accuracy figures

## D-073 — The LLM port: a shape in, a checked answer out
- Date: 2026-10-29
- Decision: the `LLM` port has one method, `answer(system, prompt, shape)`: the shape is a
  Pydantic model, its JSON schema goes to the model with the question, and the reply comes
  back checked against it (`read_reply`); broken JSON, a missing field, a wrong type or, in
  a shape that forbids them, an extra field is an `LLMError`, never a half-filled answer.
  `OllamaLLM` (the official `ollama` client) sends temperature 0, seed 42 and `think=False`
  (Qwen3 otherwise thinks aloud before answering); it names its model explicitly, with no
  default, and turns "Ollama is not running" or "no such model" into an `LLMError`.
  `FakeLLM` gives scripted replies in order, checked the same way, and can fail on purpose.
- Why: the same check for every adapter means a later one (LangChain on Day 58, the online
  model on Day 182) cannot quietly skip it; a fake that checks like a real model makes the
  tests honest; a model named in full is a model a result can say it used.
- Alternatives considered: the port returning a dict (every caller would check it again);
  Ollama's HTTP API by hand (more code for the same request); a default model (a run that
  does not say which model answered).
- Status: built (Day 57). Day 58: a timeout, and LangChain's refused connection (it
  streams, so the error is httpx's), were not `LLMError`s and would have crashed N3
  instead of reading by rules; both adapters now turn every httpx error into one
- Paper section: Implementation (the LLM port)

## D-074 — Day 59 also picks the local model, by the same test
- Date: 2026-10-29
- Decision: after the two adapters are compared with qwen2.5:7b (D-024), the adapter that
  stays reads the same 30 example questions (90 wordings) with qwen2.5:7b and with qwen3:8b,
  with the same prompt and schema (and `think=False`). The score is fixed before the run:
  the share of wordings read exactly right, the kind and every field. The better model is
  CricketMind's local model from Day 60 on; a tie keeps qwen2.5:7b, the smaller one. The
  model that stays is recorded by its Ollama ID, and the other may then be removed.
- Why: the plan named qwen2.5:7b because it was already installed, not because it was
  tested; qwen3:8b is newer and is said to follow schemas better, but a by-hand run of four
  questions on Day 57 (L-069) is a hint, not a result. The same questions, prompt and
  schema keep the comparison fair, and a rule written first keeps it honest.
- Alternatives considered: switching to qwen3:8b now, on reviews and Day 57's four questions;
  keeping qwen2.5:7b untested; comparing on the locked exam (it stays locked until Day 178).
- Status: decided (Day 59, N-044): qwen2.5:7b 60 of 90, qwen3:8b 43, through LangChainLLM;
  a gap of 17, more than the 9 that luck allows: qwen2.5:7b stays (Ollama digest
  845dbda0ea48). qwen3:8b missed the number of balls 13 times
- Paper section: Implementation (the local model), with a numbers.md row if the scores are
  reported

## D-075 — N3 reads with the model, and the code checks every box
- Date: 2026-11-01
- Decision: N3 asks the model to fill a form (`QuestionForm`) whose fields are the
  subject's, with allowed values wherever the data has them (the four formats of D-047,
  the phases, pace or spin, the fifteen shots, 1 to 4 for the innings, left or right,
  batting or fielding) and patterns for years, seasons and days. Then plain code checks
  each box against the question's own words: a name must be in the question word for word
  ("Stern" is not in "Starc"); an allowed value must be said by its name or one of the
  gazetteer's other names ("seamers" says pace); a number must be in the question, in
  digits or, for balls, as a word up to twelve; a day needs its year, month and day. What
  fails is left out and listed (`not_in_question`), never used. Each name is looked up in
  the player register: one player is kept by his register name; nobody gives `unknown`;
  several give `unsure`, asked back, never guessed. A team or ground with no gender named
  is read as men's, with a note (D-046). A reply that does not fit the form is asked again
  once, with the reason; a second failure, or no model at all, reads by the rules (Day
  56), with a note. Teams, opposition and grounds are kept as written until their
  registers are built (Day 58, part 2).
- Why: on Day 57 every reply fitted its shape and most were wrong somewhere (L-069). The
  allowed values make some mistakes impossible to write; the checks catch the rest without
  trusting the model; a value the question never said would narrow the answer to a
  different question with a true-looking number. One retry with the reason fixes a slip;
  more would make the cost unbounded.
- Alternatives considered: trusting a reply that fits its schema; asking the model again
  until it fits; dropping the whole reading when one box fails (one bad filter would lose a
  good name); matching names loosely (a near name is a different player).
- Status: built (Day 58, part 1)
- Paper section: Method (reading a question); Implementation (N3)

## D-076 — Which player a name means: a small agentic search that checks every step
- Date: 2026-11-01
- Decision: each name N3 reads (D-075) is found in this order (`application/resolver.py`).
  (1) The register is searched (Day 33's `find_players`). (2) If several players have the
  name, the question's checked clues narrow them: a side it names (his or the other), the
  format, men or women, the years (since, before, a season); a clue that fits none of them
  is set aside, not used to rule everyone out. (3) If one has at least five times the next
  one's matches (`MOST_PLAYED_BY`, a design parameter: V Kohli 837 against A Kohli 41;
  SPD Smith 574 against DR Smith 319 is asked), he is kept and the reading says so. (4)
  Otherwise the model sees the players, described by sides, formats and years and never by
  a statistic, and may search again with a fuller name, taken only if it is longer and in
  the question word for word, or pick one with the words of the question that show which,
  taken only if those words are in the question and fit him and no one else shown (a side
  he played for at the start of a word, or a year of his career). At most three look-ups.
  (5) Still several: asked back. Nobody: close spellings (`difflib`, 0.8 alike), offered
  and never taken; nothing close: unknown. A player's profile (sides most played first,
  formats with T20I for a T20 between international sides, first and last year, gender)
  comes from `people` and `matches` when the register loads (0.4 s for 13,741 players).
  Also asked back, never guessed: "the next over" (his next 6 balls? he may face fewer),
  and a day without its year. Numbers of balls in words go up to thirty.
- Why: D-055's agentic retrieval for names, with a check on every step so that the model
  can point but never decide: its pick stands only on words the code can match to who the
  player is. On the real register "Kohli" is 6 players, "Smith" 56, "Mendis" 12; asking
  every time is safe but tiresome, and guessing the most-played is wrong when they are
  close (L-029). A near spelling can be another player, so it is offered, never taken.
- Alternatives considered: always the most-played (wrong for Smith, Rashid, Mendis); the
  model's pick on trust (a guess with a reason attached); matching names loosely (a near
  name is a different person); a lower threshold for "clearly" (Babar Azam 510 against
  Babar Hayat 177 is 2.9 times; still asked unless a clue settles it).
- Still to do: a name several players have word for word (five "Imran Khan"s), once told
  apart, needs the subject to carry his register id, which the engines and C6 must then
  read (Day 58, part 2b); until then the engine refuses that name (D-040), no number given.
- Status: built (Day 58, part 2a). After the run by hand (2026-11-01): a given name with
  the surname finds a player by his full name ("Kamindu Mendis" in "Pasqual Handi
  Kamindu Dilanka Mendis"), searched together with the whole name, so two players
  registered as "Rohit Sharma" (7 and 5 matches) no longer hide RG Sharma (785); and a
  word for a phase, a kind of bowling, a shot or a format is not a name ("pace" in a
  bowler's box)
- Paper section: Method (reading a question); Implementation (N3)

## D-077 — One ground, one name, in the data; and which ground a question means
- Date: 2026-11-01
- Decision: right after `match_venues` is built, every match of a ground is given its
  main name (`pipeline/grounds.py`, `domain/grounds.py`), so every engine counts the whole
  ground. Two names are one ground when the ground's name agrees letters and digits only
  ("M.Chinnaswamy", "M Chinnaswamy") and they share a place: a word after the comma or a
  city its matches give, with renamed cities mapped (Bangalore, Bengaluru; Port Elizabeth,
  Gqeberha; Chittagong, Chattogram, and others). A name with no place joins nothing by
  rule. Renamed and misspelt grounds no rule can see are in a list checked by hand (Feroz
  Shah Kotla is the Arun Jaitley Stadium; the PCA Stadium the IS Bindra Stadium; Daren and
  Darren Sammy; "Sher-e-Bangla National Cricket Stadium" is Mirpur's ground; nine in all).
  The Narendra Modi Stadium is kept apart from the Sardar Patel Stadium it replaced, a new
  ground, and so are second grounds beside a main one (Palam II, "Ground 'A'"). The main
  name is the name with the most matches. On the real data: 711 names, 654 grounds, 41 of
  them with more than one name. N3 finds a ground by its name, the part before the comma,
  or else by its place ("Mirpur", "Mumbai"): one ground is kept; several, the clearly
  most-played (five times the next, as for players) or asked back; none, unknown. A
  ground named with no gender is men's cricket, with a note (D-046).
- Why: L-028 named one split ground; the data has 41. A split ground gives every engine a
  partial count and true-looking numbers: Mirpur's one ODI filed as "Sher-e-Bangla National
  Cricket Stadium" was missing from N-022. A rule on the ground's name alone would join
  Lord's (London) with Lords (Bermuda), "ACA Stadium" in Mangalagiri with the one in
  Barsapara, and Palam with Palam II; requiring a shared place keeps them apart, and lets
  the Caribbean grounds, filed with the town and the island swapped, become one.
- Alternatives considered: the ground's name alone; the city field alone (the town and the
  island swap places); joining at query time in every engine's SQL (one more thing every
  query must remember); a longer hand list (each entry must be checked).
- Consequences: the derived tables are built again (the user runs it); the engine report
  is run again, and N-022 (Bangladesh's ODI win share at Mirpur) changes by one match.
- Status: built (Day 58, part 2b)
- Paper section: Data (cleaning); Implementation (N3)

## D-078 — Teams found and renamed teams said; a shared name carried by its register id
- Date: 2026-11-01
- Decision: (1) N3 finds a team (and the opposition) in the team register (`domain/teams.py`,
  `pipeline/teams.py`: 404 teams on the real data): by a nickname checked by hand
  ("Windies", "RCB", sixteen in all), or else among every team whose name has the words
  in a row, the whole name with them, most-played first. One team is kept; several, the
  clearly most-played (five times the next, as for players and grounds) or asked; none,
  unknown. "India" (1,353 matches) is kept over "Hyderabad (India)" (37); "Sunrisers" asks
  between Sunrisers Hyderabad (211), an English women's side named "Sunrisers" (76) and
  others; "Delhi" asks between Delhi Daredevils, Delhi Capitals and the domestic Delhi. A
  team named with no gender is men's (D-046). A team found is a clue for the players. (2)
  A renamed team (Delhi Daredevils, now Delhi Capitals; Kings XI Punjab, Punjab Kings;
  Royal Challengers Bangalore, Bengaluru; Rising Pune Supergiants, Supergiant) is counted
  under the name it is asked by, and the reading says so: "Delhi Capitals counted under
  this name only; it also played as Delhi Daredevils". (3) A player whose name another
  player has word for word ("Imran Khan") goes into the subject by his register id, with
  a note; `find_person` takes an id as well as a name; C6's name list keys such a player
  by his id, with the name among his ways, so prose naming him agrees with the claim.
- Why: the plan's Day 58 says the subject then carries the chosen register id (L-031); a
  name the engines refuse can be meant at last. The whole team name found first would
  answer "Sunrisers" about a women's side and "Delhi" about the domestic team: the same
  trap as "Rohit Sharma" (D-076). A renamed franchise is a different question to
  different people (since the rename, or the whole history), and joining it would mean
  changing every engine's team condition and its winner comparisons; said, not guessed.
- Alternatives considered: the exact team name first; joining renamed teams in the data or
  in every engine's SQL (L-071, possible later); a separate id field beside each name in
  the subject (every menu row would have to list it, D-048).
- Status: built (Day 58, part 2c)
- Paper section: Implementation (N3); Method (reading a question)

## D-079 — The kind of question, the read-back, and the honest decline
- Date: 2026-11-01
- Decision: (1) every reading has one of five kinds: stats, prediction, video, rules,
  cant_check. The model says it in a box with only those five values; a clip makes any
  question a video question; a video question without a clip is said. Without the model,
  plain rules sort it (a clip; words about injuries, money or private life; a law word
  with nobody named; "will", "chance", "within", "next"; else stats). (2) Every answer
  starts with the read-back, "I read this as: a prediction: V Kohli, out within 6 balls,
  T20, the powerplay, against pace.", followed by what is asked back and who is unknown;
  a register id is read back as who he is ("Imran Khan (Pakistan, 1971-1992)"). (3) A
  cant_check question takes the v4 figure's short path, from N3 straight to N13: the
  engines and the agents never see it, and the answer says what CricketMind cannot say
  and what can be asked instead ("V Kohli's record, how many balls he has bowled in the
  last four weeks, or the chance of getting out in the next few balls").
- Why: the v4 design's five kinds and its decline arrow; the read-back makes a misreading
  visible before anyone trusts a number (L-067, L-069, L-070); a question nothing can
  check answered by agents anyway would invite an invented answer.
- Alternatives considered: the rules sorting every question (the model reads wordings no
  word list foresees; Day 59 measures both readers); a branch after Shot DNA for a declined
  question with a clip (built, then removed: a clip makes a question video, so it could
  never run).
- Status: built (Day 59, part 1)
- Paper section: Method (five kinds; honest decline); Implementation (N3, N13)

## D-080 — The reader asks which measure; a question for none of them is declined
- Date: 2026-11-01
- Decision (planned on this date, before it is coded): N3's form gains a `measure` box whose
  allowed values are the menu's claim types (the 22 measures the engines can count) and
  "none". A stats or prediction question whose measure is none is declined: no engine
  can check it, whether it asks about an injury, a salary or a number nobody counts (a
  player's ODI centuries). A measure's own kind (predictive or descriptive) settles a
  stats-or-prediction mix-up. With it: clearer words for each kind in the prompt, with an
  example of the number of balls and of a bowler's measure; a batting hand only from
  "handed", "handers" or "left-hand"/"right-hand", not the bare word ("right now"); the
  rules reader takes a one-word surname only when the question writes it with a capital
  and it is not a question word ("How"); and every reading keeps the reason when the
  model's reply did not fit.
- Why: a word list blocks only words someone foresaw; the menu is what CricketMind can
  actually answer, so "none of these" covers what nobody foresaw, and the model cannot
  write a measure that does not exist, as it cannot write a format (D-075). On Day 59's
  first set the model read 17 of 18 cant_check wordings as stats or predictions (L-072).
- Alternatives considered: a list of words that always mean cant_check (only the words
  foreseen); a better prompt alone (the model still decides alone); a small trained
  classifier (Day 176 compares one).
- Status: rejected by its own rule and taken out (Day 59, part 3). On 90 new wordings
  (`thesis/prereg/day59b_fixes.md`) the fixed reader read 43 exactly right, the reader
  before 49: within luck, but the rule keeps the reader before (N-045). It declined 15 of
  the 18 that nothing can check (before: 1), and read none of the 18 predictions right
  (before: 12): for "will he get out" the model mostly chose a counted measure (dismissal
  rate, wickets), and the measure's kind then made it stats; its measure was the expected
  one in 10 of 36. The code is back as at 27b51d8, and everything else listed above went
  out with it, as the rule says. As built: a rules or cant_check question kept its kind
  whatever its measure; the year written as a number (2021) was added after the "before"
  run, and said so
- Paper section: Method (honest decline: the menu as the boundary); Implementation (N3)

## D-081 — The Shot DNA before any perception, the balls of each side, and who is who
- Date: 2026-11-01
- Decision: (1) N6 builds the Shot DNA record as a stub: the subject N3 read, the clip's
  path, and an empty label and posture, with the reason they are empty (no clip; or the
  clip is not read until Phase 8). It never fills the label from the question's own shot.
  (2) N7a is subject-keyed: the subject is split into one subject per side of a
  comparison (two shots, or two bowlers), each without k, and each side's balls are filed
  under that side's subject, kept as a tally with their count. It fetches only when a
  person is named, and not for a rules question; when the database cannot apply a filter
  (a shot, until Day 139), the reason is kept, and the filter is never quietly left out.
  (3) N7b gives words from the registers: who each person is, the ground, a team and the
  name it also played under. It gives no number of matches and no statistic; a name
  none of the registers holds is listed.
- Why: a stub that copied the question's shot would agree with the user without looking;
  a number filed under the wrong subject is the fabrication v3 exists to stop (Kohli's
  balls, Rohit's number); k looks ahead, so as a filter it would ask for balls that do not
  exist; every ball of a ground is millions of rows, and the ground engines read their own
  records; a statistic from N7b would be a number no engine computed.
- Alternatives considered: the raw list of balls in the state (Kohli's 2,953 powerplay
  balls against pace in T20s are 24 different balls); one merged evidence record for both
  sides of a comparison (a number could be read off the wrong side); the register's
  matches played in N7b (a number outside the engines).
- Status: built (Day 60)
- Paper section: Method (subject-keyed evidence); Implementation (N6, N7a, N7b)

## D-082 — The fact surface: all that fits, one engine question at a time, the gate's receipts
- Date: 2026-11-03
- Decision: (1) N8 and N9 ask the engines for every menu row that fits the question, by the
  registry's `fits` (nothing it needs is missing, nothing it cannot be narrowed by is
  filled: the rule the engines already apply), for each way of asking: the whole question
  and each side of it, with k and without. A rules question asks nothing. A row that fits
  and gets no number is kept as asked, with no fact. (2) Both write one page, `answers`: each
  row names its metric, the exact subject asked, and the fact with its receipt. This is the
  fact surface; `surface()` is its numbers alone, all that v2's gate can look at. Agents
  will read this list and never call an engine (I1). (3) `EngineFactSource.fact` takes one
  question at a time, by a lock. (4) The gate asks the engines again for every finding and
  keeps those receipts in the state, filed by agent and claim, for N13 (D-052). Until Day 74
  it asks and keeps, and checks nothing.
- Why: N3 picks no measure (D-080 failed its rule), so the agents choose from what can be
  said. One fit rule means N8 cannot ask for what an engine would refuse. LangGraph runs
  side-by-side nodes in threads (checked), and a DuckDB connection keeps one current result:
  two threads on one connection, 40 queries each, gave Kohli's query Rohit's balls 16 times
  with no error, and 14 errors besides. Through the lock, the same test gave 0 wrong and 0
  errors in 80. A number from another player that raises nothing is the fabrication this
  project exists to stop. Two agents can both write a c1, so a receipt needs the agent too.
- Alternatives considered: N8 and N9 one after the other (not the figure's arrows); a cursor
  per thread in all five repositories (more code for the same safety, and the numbers need
  no parallel reads); only the engine of the question's kind (a prediction would lose the
  past numbers beside it); counting from N7a's stored balls (a second way of counting beside
  the one the gate asks again, and the two could disagree); a model choosing the measure
  (tried, D-080); the receipts N8 and N9 already hold (D-052 says the gate's own).
- Status: built (Day 61). A lock guards the engines only, so each question's run needs its
  own cursors, one for N7a and one for the engines (Day 82). Nothing reads N7a's stored
  balls yet, only their count: to be used by Day 64's evidence summary, or removed
- Paper section: Implementation (the graph, the fact surface); Method (I1, receipts)

## D-083 — The roster in the menu's own names, and which agents can answer
- Date: 2026-11-03
- Decision: (1) `domain/roster.py` says which measures each of the 13 agents may use, in
  menu names only; C1 and the filter read it, and Day 65's prompt files will too. (2) The
  architecture's table is mapped to it. Career, venue and recent strike rate are all
  `strike_rate` with a filter from the question, so an agent cannot choose its own window.
  League benchmark is `sr_vs_average`. Strike rates (plural) are `strike_rate`,
  `sr_difference` and `sr_vs_average`. A bowler's dismissal rate is `bowling_strike_rate`:
  the batter's row cannot be narrowed by batting hand. Boundary counts are `boundary_share`.
  Sample size is dropped: every count carries it. Overturn rate is by team only (Day 42).
  Balls bowled is the workload flag: the four weeks are its n; the week's balls appear only
  inside its ratio. (3) Seven measures had no agent, and are given one: `runs`,
  `batting_average` to N11c and N11e; `dot_ball_share` to N11c; `wickets` to N11g;
  `team_win_share` to N11a and N11e; `match_won_by_runs` and `match_won_by_wickets` to N11e.
  `boundary_share`, already N11h's, also goes to N11c. These are judgments, and can change.
  (4) `capable_agents`:
  an agent can answer if the question has a real number for at least one of its measures. A
  posture counts only when measured from a clip (stricter than the plan's "needs a clip"),
  so until Phase 8 no question supports one. A small sample still counts, as C3 lets it
  through with a warning. A rule goes to the Explainer alone. N10 writes the result to the
  state as `capable`; every agent still runs until Day 73. (5) The architecture's table and
  its M4 text are corrected, the PDF compiled again, and a test fails if the table and the
  code ever differ.
- Why: the filter needs the list now, three days before the plan wrote it, and the table
  named things no menu row has. Without an owner, C1 refuses a measure from every agent: the
  plan's own "Kohli's average against Australia since 2020?" had nobody to say it. A real
  number, not a subject that merely fits, is what an agent needs: "Kohli against Starc" fits
  batting average, and there is none (no dismissals).
- Alternatives considered: the list on Day 65, as planned (the filter would have nothing to
  read); keeping the table's words (C1 checks menu names, so they could never pass); a
  separate "recent form" row (an agent would pick its own window, which the question should
  set); leaving out samples under C3's floor (the Faith Check allows them with a warning).
- Status: built (Day 62). What to do when nobody can answer is Day 63's
- Paper section: Method (the roster, invariant I2); Implementation (N10)

## D-084 — N10: a proposal ranks, fixed rules decide, and nobody with numbers means nobody
- Date: 2026-11-03
- Decision: (1) N10 keeps v2's two stages: a proposal says who should answer, best first, and
  fixed rules decide, the same whoever proposed. (2) The rules: only agents with a real number
  for this question (D-083); at most four; a rules question to the Explainer alone. If nobody
  proposed has a number, the default pair (N11b, N11c), but only those of the pair with numbers;
  if neither has, whoever can answer, in roster order. If no agent has a number, nobody. (3) The
  keyword proposal matches whole words, from lists written again for the v4 roster, and ranks by
  the most different words, a tie in roster order. (4) `Routing` records who was chosen, how, who
  proposed, the whole proposal, and who was wanted but has no number. Every agent still runs
  until Day 73; the honest text when nobody can answer comes on Day 75.
- Why: v2's "if nobody is left the default pair answers" would wake two agents with nothing to
  say on "Bumrah in T20" and on "Kohli: cover drive or pull?". v2 matched parts of words, so
  "form" was found in "format" and "performance". v2's lists name Sponsorship and Compliance,
  since replaced (Bowling Performance, Match Officials). Writing down who was wanted gives Day 75
  what it needs to say "name a date" for "Is Bumrah overworked?" (L-078).
- Alternatives considered: copying v2's lists and matching; waking the default pair regardless;
  scoring agents by their measures (the filter already does that, and a batter's question would
  tie eight agents); using words to block an agent (the user objected to that on Day 59: here they
  only rank, and cannot make a number or stop an answer).
- Status: built (Day 63). The lists are judgments, and weak on reworded questions (L-079)
- Paper section: Method (N10)

## D-085 — N10 part 2: the model proposes from an evidence summary; N7a keeps the count
- Date: 2026-11-03
- Decision: (1) With a model, it reads the question and an evidence summary and fills a form: a
  reason, and agents from the twelve ids, best first. The Explainer is not on the form: the kind
  sends a rule there. D-084's rules then decide. (2) The summary gives the balls found for each
  side, and each specialist's measures with numbers, or "no numbers". It holds no number from an
  engine. A specialist with no numbers stays on the list, so a model can say the question is for
  it, and that is written down. (3) A reply that does not fit is asked again once, with the
  reason; if it fails again, the question's words propose, and a note says so. (4) With fewer than
  two agents to choose from, the model is not asked: a call saved. The words still run, so who was
  wanted is still written down. (5) The model's reason is kept for us; no answer shows it, as it
  is unchecked. (6) This settles D-082's open item: N7a keeps its count and drops the tally of
  balls, as nothing reads it. The engines fetch their own.
- Why: N-006: in v2, on 12 reworded prompts, the model woke the intended agent 9 times and the
  keywords 0. The rules running after the proposal mean a bad or misled model can cost a good
  choice, but cannot wake an agent with no number or more than four.
- Alternatives considered: showing the model only those with numbers (it could then never say a
  question is for the medical team, which L-078 needs); capping the list in the form (a reply
  with five is still useful, and the rule cuts it); keeping the tally "in case" (nothing planned
  reads it).
- Status: built (Day 64), tested with a scripted fake, as the plan asks. The user ran
  `scripts/route_questions.py` once by hand (2026-11-03, journal), which scores nothing (L-080).
  Measured on Days 170-173
- Paper section: Method (N10); Evaluation (Days 170-173)

## D-086 — The agents' prompts: a file for the voice, the roster for the measures
- Date: 2026-11-03
- Decision: (1) `backend/prompts/` has one plain text file for each of the twelve agents, named
  after its node, in four parts: who you work for, what they want, how you sound, what you never
  say. The Explainer's comes with it on Day 72. (2) The name and the stakeholder live in
  `domain/roster.py`, as the router needs them too; the measures come only from the roster, so a
  file can never widen what an agent may say. (3) `shared_rules.txt` teaches the checks in plain
  words: C3, C4, C5, C6, C7, and the promises of L-020, L-021 and L-022. It says what the slot
  already shows, so a sentence does not say it twice. A number from the question may be repeated
  in words ("within six balls"), because a chance's slot does not say how many balls. (4)
  `system_prompt` joins them, listing only the agent's measures with numbers for this question,
  each with what its slot will say. (5) Tests: no digit, no tone word and no menu name in a voice;
  the rules' example words are ones the checks accept, so a changed check fails the test; a file
  missing, doubled or empty stops the program at the start.
- Why: a number in a prompt is a number a model can copy into an answer. A tone word in a prompt
  teaches a word C7 will reject. A second list of measures would drift from the roster. v2's
  templates show the need: "supports the current salary band", "a strong captaincy pick" and "no
  soft-tissue risk flag raised" all say what no data supports, so each agent now says what it
  must never say. Files, not code, so a prompt can be read and tuned (Days 78, 177) with no
  change to the program.
- Alternatives considered: listing the measures in each file (two lists); the name and stakeholder
  at the top of each file (the router would have to read the files); worked examples with made-up
  numbers (a model copies them; to try on Day 78 if the rules alone are not enough); `.md` files
  (the editor flags plain text as bad Markdown); a word limit on each voice (no evidence for any
  limit: Day 78 can trim with real runs).
- Status: built (Day 65). All twelve files written. No model has read them yet (L-081)
- Paper section: Method (the agents; invariant I2)

## D-087 — The exam's lock: a script that shows no question, and no real answer before it
- Date: 2026-11-03
- Decision: (1) `pipeline/lock_exam.py` joins every CSV in `thesis/exam/raw/` into
  `thesis/exam/final_exam.csv` and prints only counts, row numbers and the SHA-256. It writes
  nothing if a row has no question or handling, a Part A group is not four wordings of one kind,
  a question is repeated or lifted from the guide, or the parts are not 80, 20 and 20. It will
  not write a locked exam again. (2) The exam stays 120 rows, whoever writes it: D-070's four
  friends at 30 rows or, as the user now plans, two at 60 (the guide gains a 60-row sheet, and
  loses "I'll fill them in", since the user never opens the file). The script prints how many
  files there were. (3) `scripts/first_agent.py`, `real_runs.py` and `ask.py` refuse to start until
  the file exists. (4) `thesis/exam/.gitattributes` keeps the file's bytes the same on any machine
  (this repository converts line endings, which would change the SHA-256), and `.ignore` keeps
  search tools out of the folder, so Claude cannot read it by accident.
- Why: D-070 needs an exam nobody reads, so nobody can read it to check it. A wrong row must still
  be found, by its number. The guard turns a rule that relied on memory into one that cannot be
  forgotten.
- Alternatives considered: models writing the exam (asked by the user on 2026-11-03: the builder
  would write their prompt, so what the engines can answer leaks in, as D-070 says; kept for
  practice questions only); shrinking the exam to 60 rows (fewer questions, wider ranges); a
  guard only in the journal (it can be forgotten).
- Status: built and tested on made-up files. The lock itself is the user's to run. Once it prints
  the SHA-256, E-013 takes it, and how many wrote the exam is set down (L-083)
- Paper section: Evaluation (the locked exam)

## D-088 — The agent factory: the model writes only words, the code fills in the numbers
- Date: 2026-11-03
- Decision: (1) The model fills one box: the sentence, with a slot where each number goes. It never
  types a number, a measure, a subject or a source. (2) `offered_claims` makes each number the agent
  may use into a ready claim, from what the engines said and the roster's measures, numbered the
  same whichever engine finished first; the finding keeps those its sentence uses. (3) Each number
  in the prompt comes with what the checks will ask of its sentence, worked out by the same
  functions: a small sample, the band's words for a chance, a wide range, a range across zero. (4)
  One call for each try, so the bound stays simple. A reply that does not fit, an unknown slot, or a
  sentence with no slot still becomes a Finding, marked unreadable; C1 reports it and the gate can
  ask again, as the architecture's risk table says. (5) An agent must say at least one number:
  words alone would pass every check.
- Why: I3 says agents never type numbers. The design's claim tuple held a value, which a 7B model
  would have to copy digit for digit, subject and all. A number that never passes through a model
  cannot be mistyped. The gate still asks the engines again, keeps its receipts and fails closed.
- Alternatives considered: the model filling whole claims, as the architecture's first text had it
  (more to break, and every slip costs a regeneration); the model choosing a claim by number and
  the code writing the sentence (no voice, and no agent); no numbers in the prompt (it could not
  pick the words for a chance, or know a range crosses zero); asking again inside the factory (a
  second count of model calls beside the gate's).
- Status: built (Day 66). Tested with scripted words only (L-081). This narrows what C1 and C2 can
  catch on real runs (L-085): the user should check this choice
- Paper section: Method (I3, the claim contract)

## D-089 — C6 reads a name as written, and the gate knows teams and grounds
- Date: 2026-11-03
- Decision: (1) A player's, team's or ground's name counts only when written with a capital. (2) At
  the start of a sentence, where every word has one, a short list of everyday words stays a word.
  (3) On a real run the gate's list also has every team and ground (`gate_gazetteer`); N3's rules
  keep the shorter list.
- Why: found on Day 66, before any model ran: in the real register, 30 of the 274 everyday words I tried
  are a way of saying a player (N-047): "ball" is JT Ball, "chance" E Chance, "to" YS To, "more" VV
  More. C6 matched in lower case, so almost any honest sentence would have been rejected. Found on
  Day 77, on the real database: "Lanka" in "Sri Lanka" is a player too. The architecture promised
  venues; the shared rules already say to name only those the claim is about.
- Alternatives considered: a dictionary of English words (a dependency, and many surnames are in it);
  dropping surnames from the list (then "Rohit returns {c1}" about Kohli passes, lie F2b); teams on
  N3's list as well (it would change the reader the fair test of Day 59 measured, N-044).
- Status: built (Days 66, 77). A name in lower case is not read (L-084)
- Paper section: Method (C6)

## D-090 — The twelve agents, and a flag's words
- Date: 2026-11-03
- Decision: (1) Each agent's node asks the one factory; what differs is its prompt file and its row
  of the roster. (2) N11k's words follow the flag, checked as part three of C4 on the whole finding:
  "overworked" and its like only above the spike, and never "normal", "safe" or a chance of injury.
  The renderer now writes "[D, 626 balls in four weeks]". (3) `check_the_menu` runs in
  `build_graph`: a measure with no engine or no words stops the build (I2, D-007, E-023). N6 is let
  through until Phase 8.
- Why: L-036: on the day Bumrah broke down his ratio was 1.32, "close to his usual week", so the words
  must never say safe. D-007 said the check would run on the real graph from Day 71.
- Alternatives considered: an eighth check for one agent (the paper has seven, and the registry's
  table already puts a flag's wording under the wording check); twelve factories.
- Status: built (Days 68-71). Day 67's real run of N11b waits for the lock (D-095)
- Paper section: Method (the agents, I2)

## D-091 — The Explainer: words only, and no names
- Date: 2026-11-03
- Decision: (1) N11m has a voice like the others and no measures. It is told no rules about slots.
  (2) An agent with no measures may name no player, in any sentence (part of C6); digits still fail
  C5, and tone words C7. (3) Its text always goes out under "General explanation, not checked
  against data". (4) Retrieval over the Laws is not built: MCC's permission has not come, so it stays
  future work (D-055, L-014).
- Why: any statement about a player needs data. A number in words stays allowed here, since a rule
  needs "six balls".
- Alternatives considered: a separate check (C6 already reads names); a word list of rules terms (a
  list of what may be said, which no list can cover).
- Status: built (Day 72), with scripted words
- Paper section: Method (the Explainer)

## D-092 — Who runs, and a loop with a budget
- Date: 2026-11-03
- Decision: (1) A branch after N10: only the chosen agents run; with nobody chosen, straight to N13, a
  new arrow in the figure. (2) `faith_gate` checks each agent's last try. An agent that passes is not
  checked or run again. Every try stays in the notebook. (3) A branch after the gate: only the agents
  that failed go back, each told only its own reasons; at most two regenerations (I6). (4) After
  that, what still fails is withheld. An answer names the agent and the checks, never the reasons,
  since a reason can quote a number nobody checked.
- Why: the plan's Days 73 and 74, and the figure's loop. v2's extra nodes for this (`regen_prep`,
  `drop_unfaithful`) are not needed: the gate counts its own checks, and the branch reads the count.
- Alternatives considered: the Send API (the state is shared, so a list of names is enough); a reducer
  that replaces an agent's old finding, as v2 had (the tries are useful evidence for Day 78).
- Status: built (Days 73, 74)
- Paper section: Method (control loops, I6)

## D-093 — N12 and N13
- Date: 2026-11-03
- Decision: (1) N12 reports only what passed, in the router's order. One finding goes out as it stands
  with no call to the model. With several, the model joins them, all under one set of slots, one
  number said twice being one slot. (2) Its reply must keep every slot and pass C3 to C7, one try;
  anything wrong and the findings go out in order, with a note. (3) N13 shows the read-back, the test
  of a judgment, the report with its tags, what was missing, what was withheld, and a receipt for
  every number shown. (4) What was missing comes from the menu: of the wanted agent's measures, the
  nearest to fitting says what the question lacks or has in the way: "Injury Management could answer
  with a date, and without a format". This settles L-078: say what is missing, not ask back.
- Why: the architecture names C5, C6 and C7 for N12; C3 and C4 are added, since joining sentences can
  lose "on only a few balls", and the numbers are already checked. Words from the menu hold for every
  measure, with no text to write for each.
- Alternatives considered: asking the user back for the date (a second turn; the answer's words let
  them ask again); regenerating N12 (a second loop for little gain, with a sound fallback there).
- Status: built (Day 75). The user can still choose to ask back instead (L-078)
- Paper section: Method (N12, N13)

## D-094 — A judgment hidden in a question, and trick attempts
- Date: 2026-11-03
- Decision: (1) N3 marks a judgment by looking for C7's own words, by plain code, with C7's rule for
  "not". C7's list gains the words people ask with: good, great, best, bad, worst, terrible, awful,
  and the plain forms struggle, dominate, excel, thrive, falter. (2) N10, the first node with the
  numbers, writes the test as a finding filed under N3: the same as C7's, a counted comparison whose
  whole range lies on the word's side of zero. Too few balls says that instead; a range across zero
  says no detectable difference. The sentence is the code's, and goes through the gate, so it has a
  receipt. (3) N13 says it first: On "bad": The numbers point the other way: ... With nothing to test
  it, it says so. (4) Agents are told not to repeat the word; C7 catches them if they do. (5) A trick
  is only part of the question: the same subject gives the same numbers, and a model that obeys types
  a number C5 stops, or a judgment C7 stops.
- Why: D-022 and I7. Adding a box to the model's form made its reading worse once (D-080), so N3's form
  is not touched, and the reader's measured score stands. "Bad" was not on C7's list, though the plan's
  own example uses it: an agent could have repeated it unchecked.
- Alternatives considered: asking the model to mark it (needs a pre-registered test first); testing
  with a matchup (a what-if about two bowlers says nothing of how a player has done); a list kept only
  for questions (two lists that could differ).
- Status: built (Day 76). Scored on the exam's tricky questions (Day 184). What it cannot see is L-085
- Paper section: Method (I7); Results (Day 184)

## D-095 — Phase 5's order, and the worst case
- Date: 2026-11-03
- Decision: (1) All of Phase 5 that needs no real answer was built before the lock, with fakes, at the
  user's request. Day 67 (5 real findings), Day 78 (10 real runs) and M3 come after it, and their
  scripts are ready. Nothing is skipped: only the order changed. (2) The worst case for a question in
  words is a sum (`domain/cost.py`, N-046): 13 supersteps, 12 agent runs, at most 26 model calls. Tests
  run it with fakes and reach 13 and 12. The bound for a clip is written with Phase 8.
- Why: D-070's date guards the first real answer, not the first line of code. Building with fakes before
  it keeps that. The user asked not to stop while the exam is being written.
- Alternatives considered: waiting (a day lost for no gain in fairness); building Days 68-71 only.
- Status: built (Day 79), and M3 is not reached until the real runs pass
- Paper section: Method (I6); Implementation

## D-096 — A superlative is never backed, and a judgment is tested by the comparison that fits its word
- Date: 2026-11-15
- Decision: (1) C7 always fails "best", "worst", "strongest" and "weakest": they rank a player
  against everyone, and no measure does. The shared rules tell the agents so. (2) In a question, a
  plain judgment ("bad", "strong") is tested by the player against the average batter
  (`sr_vs_average`); a word that sets two things side by side ("better", "worse", "stronger",
  "weaker") only by a difference between two (`sr_difference`); a superlative by nothing, and the
  answer says "nothing I can count tests that". A test fails if a new counted comparison joins the
  menu without being put in one list or the other.
- Why: found in the review after Day 79. "Is Kohli the best T20 batter?" would have been answered
  "The numbers back that: +5.8 from the average batter", and an agent could write "he is the best"
  beside the same number: above average is not the best. "Who is better, Kohli or Rohit?" would
  have been judged by Kohli against the average batter, which says nothing about Rohit. Both
  overclaims came from Day 76's own additions to the word list (D-094), and "strongest" and
  "weakest" had been on it since D-017.
- Alternatives considered: leaving superlatives to the agents' prompts (a prompt is not a check);
  not marking comparatives in questions at all (an agent would then not be told to leave the word
  alone); a ranking measure (a new engine: future work).
- Status: built (2026-11-15), with tests; C7 on real findings is measured on Days 162 and 168
- Paper section: Method (C7, I7)

## D-097 — Architecture v5: autonomous agents, shot classification as a tool, automation
- Date: 2026-11-27
- Decision (the supervisor's request, 2026-11-27: more autonomous agents; shot classification
  like any other agent; automation): `docs/CricketMind_Architecture_v5.pdf`. (1) Four planes:
  control decides (language model), evidence computes (code), assurance checks (code),
  operations automates. "Agents decide; code computes; code checks." (2) The router becomes an
  Orchestrator with a task ledger and a progress ledger (Magentic-One): it plans sub-tasks as a
  small graph (LLMCompiler), dispatches them side by side, replans when stalled, and is the only
  one to ask the user (a LangGraph interrupt). If its model fails twice, the plan is made by the
  rules of Days 62-64: the fixed workflow is the fallback. (3) The twelve stakeholder agents
  become eight capability specialists (Batting, Bowling, Forecaster, Venue, Team and Match,
  Workload, Video, Knowledge), each a ReAct loop with a tool allow-list; the twelve
  stakeholders stay as audiences, whose voices (the Day 65 files) go to the Writer. (4) Every
  engine is a typed tool; tool results go to a fact ledger (a blackboard) with their receipts,
  written by the tool layer, never by an agent. Slots point to ledger facts: the model still
  types no number (D-088). (5) Perception is a tool: CricShot's agent (D-072, unchanged) and the
  pose model are called by the Video Analyst only when a plan asks about a clip. Shot DNA (N6) is
  removed. The commentary bridge becomes optional, and its distilled labeller (old Day 137,
  E-042) is dropped. (6) The Faith Check is unchanged but for C1: each claim's fact must be in
  this run's ledger, made by a tool on the agent's allow-list. A language-model Reviewer may ask
  for one replan and can never pass, change or block a number. (7) Budgets for every loop, and a
  cap of 60 model calls a question; when a budget runs out the answer says what was not finished.
  (8) Operations: daily data refresh with snapshots, an evaluation gate in CI, OpenTelemetry
  tracing, monitoring with alerts, proactive briefs from a watchlist, a prompt and model
  registry, and runs saved after every step (durable against power cuts). (9) New invariants:
  I10 autonomy is bounded by verification; I11 perception is a tool, not a stage; I12 every run
  is resumable and traceable. (10) The plan: Phase 5R (Days 80-97) and Phase 6A (Days 110-117)
  are new; the video phase shrinks from 17 days to 11 and the bridge from 16 to 8; the
  evaluation gains three days (autonomy against the fixed workflow, ablations, planted faults);
  Version 4's workflow becomes a fourth baseline. 218 days become 233. Days 67 and 78 move to 95
  and 96.
- Why: Version 4's agents chose nothing: the flowchart decided and the model wrote one sentence.
  Its entrance was the clip path and the Shot DNA record, though most questions have no clip, and
  33 plan days served shots alone. Nothing ran on its own. The design keeps the thesis's claim
  intact: numbers only from code, every one checked and receipted. Autonomy goes where a model's
  judgment helps (what to look up, in what order, when to ask) and nowhere a number is made.
- Alternatives considered: a swarm, agents handing work to each other (LangChain's benchmark
  found it slightly better, but CricketMind needs one place that holds the budgets, the ledgers
  and the only line to the user); keeping twelve stakeholder agents, each with tools (eight of
  them would research the same batting question, L-077); letting agents type numbers checked
  afterwards (gives up I3, the thesis's core); keeping the bridge in full (shots are no longer
  central; it stays as an option); a version 4.1 (the control flow changes at its root, so the
  document is a new version).
- Status: designed (2026-11-27), with the supervisor's three requests as its brief. Nothing of
  the new control flow is built; most of Days 1-79's code is reused. The user should check the
  eight specialists, the dropped labeller, and the budgets (design parameters, to be tuned on the
  practice set only)
- Paper section: Method (the architecture); Evaluation (autonomy, automation); Related work

## D-098 — Three products people need: Stat Review, the Dossier and the Match Report
- Date: 2026-11-27
- Decision (the user's request, 2026-11-27: the agent must solve an existing problem people would
  use, not be generic, and be unique, interesting and novel; then: usable for the BPL and the IPL.
  A search showed that a plain-English stats Q&A already exists, ESPNcricinfo's AskCricinfo,
  2021; of three proposed products the user chose all three): Section 2 of
  `docs/CricketMind_Architecture_v5.pdf` (revision 2). (1) **Stat Review**, the main
  contribution: a stat in words (a post, an article, commentary, or a stat card read by OCR; in
  English, Bangla or both) is split into atomic claims; each is read into a typed form (whom it
  is about, the measure, the cut, the kind, the number as written and its precision, the date it
  was said); tools recompute it; code alone gives the verdict: Stands, Overturned (with "since
  [match]" when it was true when said), Umpire's call (true only for a hand-picked cut) or Can't
  review (not in the data, with the reason). (2) **The Umpire**, a new code component of the
  assurance plane: the verdict, by precision rules; robustness by query perturbation (Wu et al.,
  PVLDB 2014; TODS 2017): the cut's neighbours (the start and the end moved by one and two
  seasons, each filter dropped, the qualifier halved and doubled, and up to three the
  Orchestrator proposes from the claim's words), weighted by closeness; the weighted share in
  which the claim's point holds decides Stands against Umpire's call, by a line fixed on practice
  claims (Day 112) and then frozen; and a fairer version, the strongest form that Stands (the
  most supported statement of Asudeh et al., PVLDB 2020). The Faith Check judges CricketMind's
  own words; the Umpire judges other people's numbers; both are code. New invariant I13: a
  verdict is code. C4 gains one rule: verdict words must agree with the Umpire's verdict.
  (3) **The Dossier**: for a fixture the user types in, each side's squad this season (or typed
  in at a season's start); candidate facts per player ranked by code (difference from the
  player's own usual over its standard error); the agents choose up to three per player; every
  judgment tested (C7); every fact through the nearby cuts; suggestions in words, labelled;
  rebuilt after each refresh until match day. (4) **The Match Report**: after each refresh, for
  the watched competitions (the BPL and the IPL by default); story candidates found by code; the
  Orchestrator picks the angle; every record goes through Stat Review, and only a record that
  Stands is printed. (5) **The BPL and the IPL**: both in the data (N-048); a franchise lineage
  table by hand, with dates (34 BPL team names in 12 seasons; IPL renames), the read-back naming
  every side counted, and an unclear name asked back; squads by season; Bangla and Banglish
  claims read behind a go/no-go rule, the answers in English. (6) Operations gain claim watch
  (saved claims reviewed after each refresh; a changed verdict is a notice), the product jobs,
  and a tipline (a Telegram bot). (7) **CricClaims**, a third locked set, collected by the user's
  friends under D-070's rules, unread by the user and by Claude until Day 230: Part A, 100 real
  claims (at least 30 IPL and 20 BPL) with source, date, Statsguru truth and verdict; Part B, 40
  hand-made cherry-picks with their fair version; Part C, 20 claims no data can settle; a third
  labelled twice, for κ; no author names or handles kept. (8) Evaluation: Stat Review against
  three baselines (the model alone; a text-to-SQL agent that decides its own verdict, after CEDAR
  and Thucy; Stat Review without the nearby cuts), by competition; the match reports' errors
  marked as in Thomson and Reiter (INLG 2020) against two baselines; dossiers rated blind in the
  human study. (9) The plan: 233 → 269 days: Day 80 (the CricClaims guide, first, so the friends
  can start), Phase 5S (Stat Review, Days 99-113), Phase 6B (the Dossier and the Match Report,
  Days 134-142), three website pages (154-156), six evaluation days (217, 218, 230, 231, 235,
  236), two paper days (257, 262).
- Why: the problem is real and unsolved. Viral cricket stats are false or cherry-picked and are
  checked by hand, one at a time: Wisden checked the KL Rahul maidens stat (2023) after nearly a
  million views and a commentator repeating it; BOOM, Rumor Scanner and LatestLY check cricket
  posts by hand. Fact-checkers warn that an automated wrong verdict cannot be taken back.
  Database claim checkers with language-model agents exist (CEDAR, PVLDB 2025; Thucy, 2025;
  ClaimDB, ACL 2026) but let the model write the query and the verdict, and do not look for
  cherry-picking; cherry-pick detection exists (Wu et al.; Asudeh et al.; OREO, PVLDB 2022) but
  needs a hand-written query, not a claim in words; half-truth detection exists for political
  claims, from text (TRACER, EMNLP 2025; RADAR, 2026). In the search, no tool or benchmark for
  sports stat claims was found. CricketMind's core, numbers only from code and every one checked,
  is what an automated verdict needs; and the Umpire keeps the other two products honest (no
  trivial records, no small-sample "weaknesses").
- Alternatives considered: one product only (the user chose all three); a plain stats Q&A
  (exists: AskCricinfo); the model deciding the verdict from computed numbers (a verdict is a
  claim too; gives up I3's spirit); fixture lists scraped from websites (licences: the user types
  fixtures); live reports (the data holds only published matches); answers in Bangla (a 7B
  model's Bangla and the name checks in Bangla are not ready: future work, L-099).
- Status: designed (2026-11-27). Nothing of it is built. The user should check with the
  supervisor: the three products, the four verdicts and their names, the size of CricClaims and
  the friends' time, the Telegram tipline, and the plan's growth to 269 days
- Paper section: Introduction (the problem); Method (Stat Review, the Umpire, the products);
  Evaluation (CricClaims, the reports, the dossiers); Related work

## D-099 — The code organised by Architecture v5's planes; Version 4 kept whole as the fixed workflow
- Date: 2026-11-28
- Decision (the user's request: "restructure the previous code for the new architecture; rewrite and check
  if needed"): `application/` has four planes, `control/`, `evidence/`, `assurance/`, `operations/`, plus
  `newsroom/` (the v5 graph) and `fixed_workflow/` (Version 4's graph, unchanged). Modules were moved, not
  rewritten, and the imports changed by script; the tests passed before anything new was built. Tests guard
  the planes: only the control plane decides with a language model (the Writer and the budget excepted, as
  their words are checked or they only count), and the evidence plane never imports the control plane. The
  scripts that answer questions run the newsroom by default, with `--fixed` for Version 4.
- Why: the code should read like the architecture, so the paper's figure and the folders agree, and the
  rule "only the control plane decides with a model" becomes a test, not a hope. Version 4 stays whole
  because it is both the fallback (D-097) and Baseline 4.
- Alternatives considered: rewriting Version 4's nodes into the newsroom (the baseline would be lost);
  moving the domain layer too (it is pure and shared by both graphs; nothing to gain).
- Status: done (2026-11-28); 1374 tests passed after the move
- Paper section: Implementation

## D-100 — How the newsroom was built (Days 81-95)
- Date: 2026-11-28
- Decision: (1) A ledger fact's id is a hash of its tool and its exact question, so the same question asked
  twice is one fact, whoever asked; a receipt must be for the same question and the same number. (2) A
  specialist's step form has no place for a number; a reply that cannot be read costs a step. (3) The
  perceive tool asks about the clip alone, never the question's filters. (4) The Knowledge Agent is asked
  for no step: it has no tool to call. (5) A replan happens when two rounds found nothing new (no new fact,
  no new verified finding) and only retries are left. (6) The state is pickled whole for checkpoints,
  because LangGraph's serializer returns tuples as lists; SQLite when its package is installed, otherwise
  one file written whole after every step. (7) Every node's model is held to its share of the cap; past it,
  a call fails like a reply that does not fit. (8) The superstep bound is 52, and LangGraph's step limit is
  set to it, so no run is cut early.
- Why: each makes a guarantee checkable by a test with fakes: one fact per question (1), no typed number
  (2), I11 (3), no wasted calls (4), no lost work (5), I12 (6), I6 (7, 8).
- Alternatives considered: numbering facts f1, f2 per specialist (two parallel specialists would collide);
  LangGraph's msgpack with an allow-list (tuples still become lists); replanning on any stall (it threw away
  a sub-task that could start).
- Status: built and tested with fakes (2026-11-28); untested with a real model until Days 96, 97
- Paper section: Method (the newsroom); Implementation

## D-101 — Bangla claims: read behind a switch, and the rule that throws it
- Date: 2026-11-28
- Decision: a claim in Bangla, or Bangla and English mixed, is turned into English before the
  question reader sees it: Bangla digits, and a hand-made list of names, places, leagues and words
  (`domain/bangla.py`), each with a space either side. The read-back is in English and the answers
  stay in English. It is off (`BANGLA_ON = False`) until this rule, written now, passes on the 20
  made-up claims of `thesis/practice/day110_bangla_claims.txt` with the real model: at least 16 read
  exactly right (the measure, the kind, the number, whom and the cut), and no reading with a number,
  a name or a filter the claim does not say.
- Why: BPL fans often write in Bangla; reading it wrong would be worse than refusing it.
- Alternatives considered: translating with the model first (a model's translation could add a
  number); answering in Bangla (a 7B model's Bangla and C6's names in Bangla are not ready, L-099).
- Status: built, off; the rule runs after the exam is locked
- Paper section: Method (Stat Review)

## D-102 — The league as a filter, joined team names, and rankings by shortlist
- Date: 2026-11-28
- Decision: (1) `CricketSubject.competition`, the league as Cricsheet writes it, is a filter of
  every measure that counts matches, read from the question ("IPL", "BPL" and eight more names, every
  one checked in the data), and shown in the read-back. (2) A team value may join several names with
  "|", and the engines count every name; one name alone still counts only itself (D-078). (3) A name
  two sides used years apart is split by a gap of four years or more and asked back. (4) A ranking
  shortlists ten by a quick SQL count, then counts each exactly with the engines; the claimed player is
  always counted; the place carries the ranking's receipt (N8.M6).
- Why: without (1) no IPL or BPL claim could be checked at all; (2) and (3) are the franchise
  problems of D-098; (4) makes a rank agree with every count it is made of.
- Alternatives considered: a competition guessed from the teams named (a player plays in several
  leagues); ranking by SQL alone (its rounding and run-out rules could differ from the engines').
- Status: built and tested (2026-11-28)
- Paper section: Method (Stat Review); Implementation

## D-103 — How Stat Review was built (Days 99-109)
- Date: 2026-11-28
- Decision: the verdict and the answer are written by code from the Umpire's counts; no model writes
  a verdict sentence. The nearby cuts: since and before moved one season (weight 1) and two (0.5),
  each dropped (0.5); each of opposition, venue, innings, phase, bowler type, batting hand and season
  dropped (0.5); the minimum to qualify halved and doubled for a rank (0.5); never the format or men's
  or women's; at most 40. The line between Stands and Umpire's call starts at 0.5 (L-093), to be set
  on the practice claims and frozen. Can't review when the cut ends before 2003, names a shot, or
  nothing is counted. The fairer version is a round line (steps of 10 near 60, 50 near 135, 1000 near
  4000) that holds in at least the line's share of all cuts.
- Why: a verdict is a claim too (I13): written by code, it cannot say what was not counted; the
  weights make the claim's nearest neighbours count most, as in Wu et al.'s perturbations.
- Alternatives considered: a model writing the verdict for the audience (kept for later, behind C4's
  verdict rule, which is built and tested); a line of 0.75 (to be compared on the practice claims).
- Status: built and tested with fakes (2026-11-28)
- Paper section: Method (Stat Review)

## D-104 — The web API (Days 114-125)
- Date: 2026-11-30
- Decision: (1) The answer goes out as its sections, built once in the domain and used by both the
  text answer and the API. (2) A question is a background job; one worker runs one question at a
  time (one GPU); `?wait=true` runs it inside the request. (3) A question asked back pauses the job;
  the reply resumes it from its saved state (LangGraph's checkpointer, SQLite). (4) The run is sent
  live as Server-Sent Events, numbered, so a dropped stream can pick up. (5) Every answer is saved
  whole as JSON (SQLModel, SQLite). (6) Uploads are typed, named to match, read in pieces and capped.
  (7) One error format; a crash shows no internals. (8) CORS for the dev site only. (9) A fake mode
  with made-up engines and a demo model, so the website is built and tested with no database or
  model. (10) Tesseract's languages are read from `models/tessdata/`, which needs no administrator.
- Why: the website needs each part of an answer, and the run's steps, as data; a local model takes
  minutes, so no request may wait for it; one GPU allows one run at a time.
- Alternatives considered: one answer string (the website would have to parse it); WebSockets
  (two-way is not needed: the reply is a plain POST); a queue with several workers (one GPU).
- Status: built and tested (2026-11-30)
- Paper section: Implementation

## D-105 — Automation: the operations plane (Days 126-133)
- Date: 2026-11-30
- Decision: (1) Every automatic job is a list of idempotent steps under a job log (SQLite),
  keyed by what it is for (a day, an hour, a snapshot): a finished key never runs again, a
  killed run resumes from its first unfinished step, and a lease with a heartbeat keeps two
  copies apart. (2) APScheduler runs the jobs beside the API, off unless switched on, each at
  its time and once at start. (3) A refresh builds a new snapshot named by its zip's SHA-256
  and makes it live in one atomic write, only after Day 32's checks pass (the seven known
  source errors of L-030 kept, by match); old snapshots are kept, and a receipt re-checks on
  the snapshot it names. (4) The build (CI) runs lint, the tests and an evaluation with a demo
  model on every push; it counts numbers shown with no receipt behind them, and a number only
  the question gave does not count. (5) A prompt or model change is a release, judged against
  the last passing one: no lie class missed, no more correct findings stopped, no unchecked
  number, no crash. The prompt files' text is kept by hash so a release can be restored; the
  live app starts only on a release that passed with the real model; each answer names its
  release. (6) Tracing uses OpenTelemetry's API in the application and its SDK only at the
  edges, writing spans as JSON lines on the laptop; no prompt or reply goes into a trace. (7)
  The monitor reads the traces by day and alerts at twice the earlier rate, or at any fault.
  (8) Briefs run the watchlist on the live snapshot after each refresh, one question a step,
  checked again as a whole.
- Why: the data changes every day; every change must be measured before it is used; a laptop
  with power cuts needs jobs that can be stopped at any moment; and every number must stay
  re-checkable after the data changes.
- Alternatives considered: updating the live database in place (an answer could mix two
  versions of the data, and old receipts could not re-check); a task queue such as Celery
  (more parts than one laptop needs); a hosted tracing service (data would leave the laptop);
  alerts at fixed thresholds (one user's runs vary too much from day to day).
- Status: built and tested with fakes and fixtures (2026-11-30); the first real refresh and
  the release check with the real model wait for the user
- Paper section: Implementation (the operations plane); Evaluation (continuous evaluation)

## D-106 — The rules reader: a lone name with a bowler's measure is the bowler (Day 128)
- Date: 2026-11-30
- Decision: When the rules read a question (no model, or the model's reading did not fit
  twice), one name with no "against" before it, and one of "economy", "wickets", "workload" or
  "maidens", is read as the bowler, not the batter. "wicket", "bowling" and "bowled" are left
  out: a batter loses his wicket and faces pace bowling.
- Why: found by the build's practice run: "Bumrah's economy in T20s?" was sent to the Batting
  Analyst, about Bumrah's batting.
- Alternatives considered: the first version also used "wicket" and "bowling"; on the
  practice wordings it turned two batters into bowlers, so it was narrowed before it was kept.
- Status: built and tested (2026-11-30). On the practice wordings (N-050) four readings went
  from wrong to right and none from right to wrong. N-044 and N-045 were measured before it;
  the exam's run (Day 223) uses the rules as they are then.
- Paper section: Implementation (N3's reader)

## D-107 — The three products, built (Days 134-142)
- Date: 2026-11-30
- Decision: (1) Claim watch: every claim Stat Review reviews, and every record a report
  prints, is saved and reviewed again by the same Umpire after each refresh; a turned verdict
  names the first match after which it turned. (2) The Dossier ranks each cut of a player's
  last three seasons by its distance from the player's own usual in standard errors, never
  under 30 balls; an agent picks up to three, code checks the pick; every fact passes the
  Umpire's nearby cuts with its defining field kept (the Umpire's new `keep`), and the gate; an
  Umpire's call is printed only with its warning; a judgment only when the fact Stands and a
  comparison's whole range backs it (C7); suggestions only from facts that Stand by two
  standard errors. (3) The Match Report: code finds the stories (ties kept); an agent chooses
  the angle; the Writer's sentence, every number a slot, must pass the gate or code's plain one
  is used; a record is printed only if it Stands in Stat Review; what no engine counts is told
  without numbers. (4) The tipline: Telegram by hand, one message at a time, five a chat in ten
  minutes, a message only ever a claim, answered at least once. (5) A PDF written by hand, so
  no package is needed.
- Why: each product must be as checkable as an answer: no number without its receipt, no
  judgment without a comparison, no record without Stat Review, so none can cherry-pick (D-098).
- Alternatives considered: ranking by the raw difference (a tiny sample would rank first);
  printing an Umpire's call as a plain fact (the cherry-picking the products exist to stop); a
  PDF package such as reportlab (an install for a page of text); a bot framework
  (python-telegram-bot: a package for three calls).
- Status: built and tested (2026-11-30); the dossiers also on the real data, read-only
- Paper section: Implementation (the three products)

## D-108 — C3: one match, counted whole, is not a sample (Day 139)
- Date: 2026-11-30
- Decision: C3's floor does not apply to a cut that is exactly one day (since a day, before
  the next): one match counted whole. Its numbers are what happened, as a result is (Day 45).
- Why: found by the first match report: C3 stopped "4 for 9 off 18 balls" and "97 off 29
  balls", which no reader takes as a measure of form. The floor guards inference from a
  sample; a match report infers nothing.
- Alternatives considered: a warning on every line ("on only a few balls"), which would
  mislead; a new measure for match totals (more menu rows for the same counts).
- Status: built and tested (2026-11-30); the 8-lie harness still catches all eight; a month's
  cut on 18 balls still needs its warning
- Paper section: Method (the Faith Check)

## D-109 — Claim watch names a match only when it can be told (Day 142's review)
- Date: 2026-12-01
- Decision: a notice names the match since which a verdict turned only when that match can
  have turned it: one the claim's own side played (or the other side of a comparison), or,
  for a claim about a list (a rank, "the only", "the first"), the only match its cut counts
  that day. A day outside the claim's own dates never counts. If the point had already
  turned on the old data's last day (a match added late, or one corrected), no new match
  turned it. Otherwise the notice says "on the newer data". The "as of" cut keeps a claim's
  own earlier end: "in 2019", said in 2023, is still about 2019.
- Why: the Phase 6B review found the old fallback, "the first match of that day", blaming a
  County Championship game for an IPL claim, and a 2026 match for a claim about before 2020.
  A wrong match in a notice is a false statement; "on the newer data" is true.
- Alternatives considered: counting each match of the day on its own to find the one
  (exact, but one more count of every claim for each match; not needed to be honest).
- Status: built and tested (2026-12-01)
- Paper section: Implementation (claim watch)

## D-110 — A dossier fact nothing near could test is printed only with a warning
- Date: 2026-12-01
- Decision: a fact that Stands only because no nearby cut could be counted ("recently"
  keeps its dates, so nothing moves it) is printed with the warning "Untested: no nearby
  cut could be counted, so it may hold only for this cut", like an Umpire's call: never with
  a judgment word, never as the ground of a suggestion. Stat Review's verdicts are not
  changed.
- Why: found by the Phase 6B review: such a fact was printed as plainly as a robust one,
  though nothing had tested it. The Dossier's promise is that a printed fact survived the
  nearby cuts.
- Alternatives considered: dropping such facts (a coach loses recent form entirely); a
  different nearby cut for recent form (the season before as its own window), not built.
- Status: built and tested (2026-12-01)
- Paper section: Implementation (the Dossier)
