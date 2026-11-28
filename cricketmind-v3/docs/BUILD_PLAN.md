# CricketMind v3 — Build Plan (from scratch, beginner-friendly)

This plan builds **CricketMind v3** (the design in `CricketMind_Architecture_v5.pdf`, which
updates `CricketMind_Architecture_v4.pdf` and `..._v3.pdf`; its LaTeX source is in `docs/architecture/`) as a
real website, from an empty folder, one small piece at a time.

**Names, so they never get mixed up:** **v2** is the old system of the ICCIT paper.
**CricketMind v3** is the system built here (the code; the name never changes).
**Architecture v5** (since 2026-11-27) is the fifth version of the design document that v3
follows, with autonomous agents (D-097) and, since its revision 2 the same day, three
products people need (D-098); v4 came before it. "The v3
design" means the older document, with checks C1–C6 only.

**It is part of the thesis.** A paper is written at the end (Phase 12), and everything it
needs is recorded as you go, in `thesis/` and `notes/journal.md` (Section 9).

**Where it lives:** `D:\Cricket\cricketmind-v3-work\cricketmind-v3\`, a git worktree on its
own branch, `cricketmind-v3` (Section 3). Not to be confused with
`cricshot-improve/cricketmind/`, the old v2 prototype.

Every day follows the same loop: **understand → learn → build → test → commit.**
Nothing is copied from the old notebook or the old `cricketmind/` prototype. Claude writes
the code one small piece at a time and explains every line in simple words before it runs;
you read it, ask about anything unclear, and say "next". **You learn on the real project, not
on practice exercises:** each new idea is taught the first time the real code needs it.

*Rewritten 2026-10-16: the practice-only days were dropped and the days renumbered (177 → 165).
Journal entries written before that date use the old numbers; the mapping is in
`notes/journal.md`, under "Plan rewrite".*

*Extended 2026-10-17: eight days added (165 → 173) so that every cricket question gets an
honest answer, however it is worded, and so that tone words are checked (D-017, D-018). The
mapping is in `notes/journal.md`, under "Plan extension".*

*Extended again 2026-10-19: ten days added (173 → 183) for a journal-grade evaluation: a
literature search, an early choice of journal, a locked final exam, baselines, an ablation
and a human study (D-019). The mapping is in `notes/journal.md`, under "Plan extension
(journal)".*

*Extended for a Q1 attempt 2026-10-19: nineteen days added (183 → 202): receipts for every
number, false premises and trick attempts, a football case study, AI checkers, three models
and CricBench (D-020 to D-023). The mapping is in `notes/journal.md`, under "Plan extension
(Q1)".*

*Extended for learned models 2026-10-26: fifteen days added (202 → 217), so that machine
learning, deep learning and transformers are tried wherever they can be tested fairly: a
transformer trained on every ball (Phase 9c), tabular transformers, small text models, a
hallucination detector, prompt tuning and a transformer pose model (D-063, D-064). Days before
125 keep their numbers; the mapping is in `notes/journal.md`, under "Plan extension (learned
models)".*

*One more day the same day (217 → 218): the Faith Check's word lists against small
transformers that judge meaning, on paraphrased findings (Day 166, D-065). Days before 166
keep their numbers; the mapping is in `notes/journal.md`, under "Plan extension (wording
models)".*

*Restructured for Architecture v5 on 2026-11-27, at the supervisor's request (D-097): the
agents become autonomous, shot classification becomes one specialist's tool, and the system
is automated. Fifteen days added (218 → 233): Phase 5R (autonomous agents, 18 days) and
Phase 6A (automation, 8) are new; the video phase shrinks from 17 days to 11, and the
commentary bridge from 16 to 8 and becomes optional; the evaluation gains three days. Days
1–79 keep their numbers; Days 67 and 78 move to 95 and 96. The mapping is in
`notes/journal.md`, under "Plan restructure (v5)".*

*Extended the same day for three products people need (D-098), usable for the BPL and the
IPL: **Stat Review**, a third umpire for cricket stats (the main contribution), **the
Dossier** and **the Match Report**. Thirty-six days added (233 → 269): Day 80 (the guide for
CricClaims, first, so your friends can start), Phase 5S (Stat Review, 15 days) and Phase 6B
(the Dossier and the Match Report, 9) are new; the website gains three pages, the evaluation
six days and the paper two. Days 1–79 keep their numbers. The mapping is in
`notes/journal.md`, under "Plan extension (products)".*

---

## Contents

1. [The big picture, in simple words](#1-the-big-picture-in-simple-words)
2. [How long will it take? (worst case)](#2-how-long-will-it-take-worst-case)
3. [Keeping the two projects apart](#3-keeping-the-two-projects-apart)
4. [The daily loop](#4-the-daily-loop)
5. [The tech stack (and the frontend choice)](#5-the-tech-stack)
6. [Clean architecture, in simple words](#6-clean-architecture-in-simple-words)
7. [How we test](#7-how-we-test)
8. [Rules that never change](#8-rules-that-never-change)
9. [The thesis paper: track everything](#9-the-thesis-paper-track-everything)
10. [Milestones](#10-milestones)
11. [Day-by-day plan](#11-day-by-day-plan) — Phases 0 to 12, with 5R, 5S, 6A and 6B, Days 1 to 269
12. [When you get stuck](#12-when-you-get-stuck)
13. [Glossary](#13-glossary)

---

## 1. The big picture, in simple words

CricketMind is **a third umpire for cricket numbers.** Every number it says has been
checked, and it checks other people's numbers too. It does three jobs for people who today
must trust numbers they cannot check, in any competition in the data, with the **BPL** and the
**IPL** first among them (D-098):

| Product | For whom | What it does |
|---|---|---|
| **Stat Review** (the main one) | Fans, journalists, fact-checkers | You paste or forward a stat (from a post, an article, commentary, or a picture of a stat card; in English, Bangla or both). It works out what the stat claims, recomputes it from every ball, and gives a verdict decided by code: **Stands**, **Overturned**, **Umpire's call** (true only for a hand-picked cut) or **Can't review**, with receipts and a fairer version |
| **The Dossier** | Coaches and analysts of teams with no analyst; anyone before a BPL or IPL match | Save a fixture, and a checked report on every opposition player and the ground is ready before the match, made on its own and rebuilt when new matches arrive |
| **The Match Report** | Fans of the BPL, the IPL, and the cricket the media skips (women's, associates) | After each new match, a checked report, written on its own. A record is printed only if Stat Review says it **Stands** |

**Why it matters, a real case:** in April 2023 a tweet seen nearly a million times said there
had been 27 first-over maidens in the IPL since 2014, and that KL Rahul had played 11 of them;
a well-known commentator repeated it. Wisden checked it by hand: the maiden that day was his
first. Stat Review would say **Overturned**, show every such over as a receipt, and check the
claim again after every new IPL match.

It still answers any cricket question, for twelve kinds of people: coaches, players, scouts,
fans, medical staff and so on (the table at the end of this section).

Think of it as a newsroom (Architecture v5, D-097):

- An **editor-in-chief** (the Orchestrator) reads the question, makes a plan and sends
  reporters out. If the story is stuck, it changes the plan; if something is unclear, it asks
  you.
- **Reporters** (eight specialists) each cover one beat: batting, bowling, forecasts, grounds,
  teams and matches, workload, video, the rules. Each decides for itself which facts to look up.
- Reporters are **not allowed to make up numbers**. Numbers come only from the **tools**: N8
  counts the past, N9 simulates the future, and the CricShot agent and the pose model look at a
  clip. Every number is filed in a shared ledger, with a receipt.
- An **editor** (the Faith Check) reads every story before it is printed. If a reporter
  got a number wrong, named the wrong player, sounded too sure, or said something no
  tool measured, the story goes back. After two tries, it is not printed, and the
  report says so.
- A **writer** writes the story for the person who asked: a coach gets a coach's note, a fan a
  fan's.
- An **umpire** (code, like the editor) judges other people's numbers: it recomputes a stat,
  then moves its dates and filters a little, to see whether it was cherry-picked.
- And the newsroom **runs itself**: new matches are loaded every day, every change is tested
  automatically, and every step is recorded. Dossiers and match reports are written on their
  own, and saved stats are checked again after every new match.

**One question, start to finish:**

> *"Why is Kohli bad against spin in T20s?"*

1. The **Reader** reads it: player = Kohli, format = T20, bowler type = spin; and it notices
   the judgment "bad".
2. The **Orchestrator** plans: the Batting Analyst must find his record against spin and
   compare it with the average batter; the judgment is tested first.
3. The **Batting Analyst** calls its tools: his strike rate against spin, 123.9 on 3,743 balls,
   and his difference from the average batter, +5.8, range +1.2 to +10.4 (real data, counted
   on 2026-11-03). Each number lands in the ledger with its receipt.
4. The **Faith Check** finds that the numbers point the other way from "bad".
5. The answer starts: *On "bad": the numbers point the other way*, and every number carries a
   tag like `[D, 3743 balls]` and a receipt.

**One stat, start to finish** (made-up numbers, for the example):

> *"Since 2019, X averages over 60 in ODI chases."*

1. The **Reader** reads it: player X, ODI, chasing, from 2019; the claim: over 60. The
   read-back shows it, so a misreading can be corrected.
2. The **Batting Analyst** counts it: 61.2. The **Umpire** (code): the number is right.
3. The Umpire **moves the cut**: from 2017, 48.0; from 2018, 49.0; from 2020, 52.3; from 2021,
   55.0; up to 2025, 63.0; up to 2024, 66.1; in any innings, 44.0. "Over 60" holds in only 2
   of these 7 nearby cuts: **Umpire's call**.
4. The **fairer version**: "over 45" holds in 6 of the 7: it **Stands**.
5. The **Writer** explains it; the Faith Check reads every word; every number has a receipt.

The website lets anyone ask this, optionally upload a clip (then the Video Analyst looks at
it), watch the agents work live, and read the checked report; review a stat; and read the
dossiers and the match reports.

**Any cricket question gets an honest answer, however it is worded.** Every answer starts
with "I read this as: …", so a misunderstanding shows. Then:

| Kind of question | Example | Answer |
|---|---|---|
| Stats | "Kohli's average against Australia since 2020?" | checked facts from real data (N8) |
| Prediction | "Chance Bumrah gets Kohli out in 6 balls?" | checked, with an honest range (N9) |
| Video | "Is this a cover drive? Is his weight forward?" | measured from the clip (the Video Analyst) |
| Rules | "What is LBW?" | words only, labelled "general explanation, not checked against data" |
| A stat to check | "Rahul played 11 of the 27 first-over maidens in the IPL since 2014" | a verdict decided by code, with receipts and a fairer version (Stat Review) |
| No data exists | "Is Kohli injured?" | "I can't check that", and what can be asked instead |

---

## 2. How long will it take? (worst case)

**One "day" in this plan = one focused session of about 4–5 hours.**

The worst case assumes you are new to React, TypeScript, LangGraph, DuckDB and the
statistics, that every task takes its longer estimate, and that each phase ends with a
review day.

| Phase | What you build | Best case | Worst case |
|---|---|---|---|
| 0 | Foundations: setup, Python types, Pydantic, clean architecture, the real skeleton | 5 | 5 |
| 1 | Claims, plus the literature search, the journal choice and the locked final exam | 8 | 10 |
| 2 | Faith Check (v4 design): the editor (checks C1–C7) | 9 | 12 |
| 3 | Real cricket data: Cricsheet into a database | 6 | 10 |
| 4 | Engines: N8 (past, any filters, with receipts) and N9 (future, with uncertainty) | 12 | 17 |
| 5 | The graph (Architecture v4): all nodes, 12 agents and the Explainer, run with fakes | 18 | 25 |
| 5R | The CricClaims guide (Day 80, first, so your friends can start); autonomous agents (Architecture v5): tools, ledgers, the Orchestrator, eight specialists, asking back, durable runs | 15 | 19 |
| 5S | Stat Review: claims read (English and Bangla), recomputed and judged by code; franchise names; cherry-picks found by moving the cut | 11 | 15 |
| 6 | The web API (FastAPI) | 8 | 12 |
| 6A | Automation: data refresh, evaluation gate, tracing, monitoring, briefs | 6 | 8 |
| 6B | The Dossier and the Match Report; claim watch; the tipline | 7 | 9 |
| 7 | The website (React), with the Review, Dossiers and Reports pages | 13 | 23 |
| 8 | The Video Analyst: perception as a tool | 8 | 11 |
| 9 | Shots in history (optional) | 5 | 8 |
| 9b | Does it generalise? A football case study | 6 | 7 |
| 9c | A learned cricket model: a transformer on every ball, against N9 | 8 | 9 |
| 10 | Evaluation: coverage, baselines (Version 4's workflow among them), autonomy and automation, ablation, AI checkers, word lists or meaning, small models, prompt tuning, three models, CricBench, human study; Stat Review on CricClaims, the match reports' errors, the dossiers rated | 38 | 44 |
| 11 | Ship it: Docker, README, demo | 5 | 8 |
| 12 | Write the paper | 12 | 17 |
| | **Total** | **200** | **269** |

Add **about 10% for load shedding, exams and sick days**: the worst case is
**about 296 sessions.**

| Sessions per week | Worst-case calendar time |
|---|---|
| 5 (CricketMind full time) | about 59 weeks ≈ **14 months** |
| 3 (shared with CricShot) | about 99 weeks ≈ **23 months** |

The order is chosen so you have something working early: a referee that works on fake
data by Day 27, autonomous answers in the terminal by Day 98, stat reviews by Day 113, and a working website
by Day 164.

---

## 3. Keeping the two projects apart

CricShot10k (the classifier and its accuracy paper) and CricketMind (this system) are
**two separate projects**.

| Rule | What it means in practice |
|---|---|
| **Separate folder and branch** | CricketMind v3 lives in its own **git worktree**, `D:\Cricket\cricketmind-v3-work\`, on the **`cricketmind-v3` branch**. The project folder is `cricketmind-v3-work\cricketmind-v3\`. CricShot stays in `D:\Cricket\cricshot-improve\` on its own branch, so the two never mix (branch rules below). Commands use full paths, so any VS Code window works. |
| **Two folders, two names** | `cricketmind/` (no suffix) is the old v2 prototype; CricShot's tests still import it, so never edit it. `cricketmind-v3/` is the new project, and its Python package is `cricketmind_v3`, so an import can never pick up the old one by accident. |
| **Separate Python environment** | Each project has its own `uv` environment. The new one is `cricketmind-v3/backend/.venv`. Don't activate CricShot's `.venv` while working on v3; `uv run` picks the right one. |
| **Separate journal** | `cricketmind-v3/notes/journal.md`. CricShot keeps its own. |
| **One bridge only: a frozen package and its cards** | CricketMind never imports from CricShot's repository. On Day 166 CricShot hands over a frozen package (D-072): its shot-classification agent as a LangGraph subgraph, the weights of every model in it with checksums, `classes.json`, a model card per model and an agent card that says exactly what goes in and what comes out. CricketMind copies it in, checks the checksums and calls only the agent's entry point. |
| **One GPU at a time** | Never train CricShot while CricketMind uses the GPU (Ollama, the classifier, pose). |
| **Separate papers** | The classifier's accuracy is reserved for the CricShot paper. The CricketMind website and paper never report it. They may show a single clip's prediction and confidence. |
| **Old code is reference only** | The old notebook and `cricshot-improve/cricketmind/` are for remembering ideas, not for copying. |

### Git branch rules

1. **Two folders, two branches.** v3 work happens in the worktree
   `/d/Cricket/cricketmind-v3-work` on the `cricketmind-v3` branch. CricShot work happens in
   `/d/Cricket/cricshot-improve` on its own branch. A worktree is a second folder for the same
   repository, so CricShot can train in one folder while you write v3 code in the other.
   Day 1 creates it.
2. **Never switch branches in either folder.** Each folder keeps its own branch for good.
   (Git refuses to check out one branch in two folders anyway.)
3. **In the v3 worktree, only files inside `cricketmind-v3/` change.** Commit from the
   worktree root with `git add cricketmind-v3 && git commit -m "..."`. Never use
   `git add -A` there: the worktree also holds a copy of CricShot's files.
4. **The CricShot folder holds no v3 files.** The old copy is deleted on Day 1, so CricShot's
   usual `git add -A` can never pick up v3 work.
5. **Ignored things** (`.venv`, `data/`, `models/`, `node_modules/`) live only in the v3
   worktree and are never committed.
6. **Never delete the worktree folder by hand.** If you ever need to remove it, commit first,
   then run `git worktree remove /d/Cricket/cricketmind-v3-work` from the CricShot folder.

---

## 4. The daily loop

Every day has the same five steps.

1. **Understand (15 min).** Read the day's row. Write 2–3 lines in the journal in your own
   words: *what am I building today, and why does the system need it?*
2. **Learn (30–60 min).** Claude explains the day's concept in chat, with a tiny example,
   using the real code that needs it. No separate practice files.
3. **Build (2–3 h).** Claude writes the smallest version that works, one small piece at a
   time, and explains every line. You read, ask, then say "next".
4. **Test (1 h).** Claude writes the tests, runs them, and breaks the code on purpose once
   to show that a test catches it. The "Done when" column is the finish line.
5. **Log, track and commit (15 min).** Claude writes the day's entry in `notes/journal.md`
   (the template is at the top of that file). If the day produced a decision, a number, a
   limitation or a paper you read, Claude adds one line to the matching file in `thesis/`
   (Section 9). You read both, fix anything that is not true, then commit:

```bash
git add cricketmind-v3 && git commit -m "day 9: renderer turns claims into sentences"
```

Run it from the worktree root, `/d/Cricket/cricketmind-v3-work`. Always `git add
cricketmind-v3`, never `git add -A`, on this branch (see the branch rules in Section 3).

### A worked example: Day 9

> **Understand.** "Agents never type numbers. They write `{c1}` and the renderer puts the
> checked number in. Today I build the renderer."
>
> **Learn.** Claude shows `f"{142.0:.1f}"` and `f"{0.405:.0%}"` in chat.
>
> **Build.** `domain/render.py`: given a claim, return `"a strike rate of 142.0 [D, 50 balls]"`.
>
> **Test.** One test per metric type, plus one for a predictive claim with an interval.
>
> **Commit.**

---

## 5. The tech stack

### Backend (Python)

| Tool | What it does, simply |
|---|---|
| **Python 3.12 + uv** | Python, plus a fast tool that creates the environment and installs packages. You already use uv. |
| **FastAPI** | Turns Python functions into web endpoints, and writes the API documentation for you. |
| **Pydantic v2** | Checks that data has the right shape ("is `value` really a number?"). |
| **pydantic-settings** | Reads settings from a `.env` file. |
| **LangGraph** | Runs the flowchart of nodes, with loops and branches. |
| **LangChain** (`langchain-ollama`) | A second way to call the model, compared with our own adapter on Day 59; the better one stays. |
| **DuckDB** | A database in one file that is very fast at "count and group" questions. It holds the ball-by-ball evidence. |
| **SQLite + SQLModel** | A small database for the website's own data (saved reports, history). |
| **Ollama + qwen2.5:7b** | The local language model, already installed. Behind a "port", so a cloud model can replace it later without touching the rest. |
| **PyTorch, OpenCV, Ultralytics** | Video frames, the classifier, and pose keypoints (Phase 8); PyTorch also trains the ball model (Phase 9c) on the GPU. |
| **scikit-learn** | The plain ML baselines: logistic regression and gradient-boosted trees (Day 54). |
| **TabPFN-2.5, TabICL** | Transformers made for tables, compared on Day 197 (TabPFN's weights are for research use only). |
| **sentence-transformers, SetFit, GLiNER, ModernBERT** | Small transformer models that sort questions, find names and label commentary, each compared with the LLM (Days 213, 221). |
| **Qwen3-Embedding, Qwen3-Reranker** | Turn text into vectors: matching names to the register (Day 221) and, with MCC's permission, finding Laws (Day 72). |
| **LettuceDetect, MiniCheck or HHEM-2.1** | An open hallucination detector, the third AI checker (Day 205). |
| **An NLI model (DeBERTa-v3)** | Judges what a sentence means, not its exact words: set against the Faith Check's word lists (Day 206). |
| **DSPy** | Writes and tunes prompts automatically, compared with hand-written ones (Day 222). |
| **pytest, ruff** | Tests, and a tool that keeps the code tidy. |

### Frontend — recommended stack

**React + TypeScript + Vite + Tailwind CSS + shadcn/ui + TanStack Query + React Router,
with an API client generated from FastAPI's OpenAPI file.**

| Piece | What it does, simply |
|---|---|
| **React** | Builds pages from small reusable pieces called components, like LEGO bricks. |
| **TypeScript** | JavaScript that warns you about mistakes before you run it — the same idea as Pydantic on the backend. |
| **Vite** | Starts a development server in a second and builds the final site. |
| **Tailwind CSS** | Style things by adding classes (`rounded border p-2`) instead of writing CSS files. |
| **shadcn/ui** | Ready-made, accessible components (Button, Card, Badge, Dialog) copied into your project, so you own and can read them. |
| **TanStack Query** | Fetches data from your API and handles loading, errors and caching for you. |
| **React Router** | Moves between pages (Ask, Live, Report, History). |
| **openapi-typescript + openapi-fetch** | Reads FastAPI's `/openapi.json` and writes TypeScript types. When the backend changes a field, the frontend shows a red error instead of a silent bug. |
| **Vitest + Testing Library, Playwright** | Tests for components, and tests that click through the real site. |

**Why this stack:**

- It is the most widely used combination, so tutorials, answers and jobs are everywhere.
- The site needs real interactivity: uploading a video with a progress bar, a live timeline
  of nodes, expandable "why was this withheld?" details. React handles that well.
- Vite keeps things simple: one frontend that talks to your FastAPI backend, with no second
  server to learn.

**Why not the others:**

- **Next.js** adds server-side rendering and its own server. You already have FastAPI.
- **Streamlit or Gradio** make quick demos, not real websites, and they blur the layers that
  clean architecture keeps apart.
- **HTMX + Jinja templates** is the simpler fallback if React feels too heavy: no JavaScript
  build at all, but less interactivity and less to learn for your career.

Node.js 24 is already installed. Docker Desktop is installed on Day 245.

---

## 6. Clean architecture, in simple words

### The restaurant

- The **chef** (domain) knows the recipes: what a claim is, what the seven checks are. The
  chef does not care whether an order came by phone or app.
- The **kitchen manager** (application) runs the order: parse the question, fetch the
  evidence, call the engines, call the agents, run the Faith Check.
- The **suppliers** (infrastructure) deliver the ingredients: DuckDB, Ollama, the video
  reader, the classifier.
- The **waiter** (API) takes orders from customers (the website) and brings back the dish.

You can change a supplier without retraining the chef. That is the whole point.

### The layers

```
   frontend (React)  --HTTP-->  api (FastAPI)
                                    |
                                    v
                             application  <----  infrastructure
                         (use cases, ports,     (DuckDB, Ollama, video,
                          engines, the graph)    classifier, pose, SQLite)
                                    |
                                    v
                                 domain
                  (claims, registry, wording bands, checks C1-C6)
```

**The one rule:** arrows only point inward. `domain` imports nothing from the other layers
or any framework. `application` imports `domain` only. Infrastructure *implements* the ports
that application defines. A test on Day 5 enforces this rule automatically.

### A port, a fake and a real adapter

A **port** is a promise: "something that can give me deliveries." The engine is written
against the promise, not against DuckDB.

```python
# application/ports.py
from typing import Protocol

class DeliveryRepository(Protocol):
    def deliveries(self, subject): ...
```

The engine uses the port, with plain loops:

```python
# application/engines/strike_rate.py
def strike_rate(repo, subject):
    balls = 0
    runs = 0
    for d in repo.deliveries(subject):
        if d.is_wide:
            continue            # a wide is not a ball faced
        balls += 1
        runs += d.runs_batter
    return round(100.0 * runs / balls, 1)
```

Tests use a **fake** with five hand-made balls. No database is needed, and it runs in a
millisecond:

```python
# tests/fakes.py
class FakeDeliveryRepository:
    def __init__(self, rows):
        self.rows = rows

    def deliveries(self, subject):
        return self.rows
```

The real app uses the **DuckDB adapter** in `infrastructure/`, which runs SQL. Same promise,
different supplier.

### The folder layout

```
cricketmind-v3/
├── backend/
│   ├── pyproject.toml
│   ├── src/cricketmind_v3/
│   │   ├── domain/            # claims, registry, wording, faith checks, ledgers (pure Python)
│   │   ├── application/       # ports, and Architecture v5's planes (D-099):
│   │   │   ├── control/       #   who decides: reader, planner, specialists, reviewer
│   │   │   ├── evidence/      #   where numbers come from: engines N8/N9, tools, ranks
│   │   │   ├── assurance/     #   what checks: Faith Check, the Umpire, the Writer
│   │   │   ├── operations/    #   budgets; later the scheduler and the evaluation gate
│   │   │   ├── newsroom/      #   the v5 graph, and Stat Review's graph
│   │   │   └── fixed_workflow/#   Version 4's graph: the fallback and Baseline 4
│   │   ├── infrastructure/    # duckdb adapters, ollama_llm, checkpoints, OCR, video, pose
│   │   ├── pipeline/          # offline jobs: Cricsheet ingest, attributes, shot bridge
│   │   └── api/               # FastAPI app, routers, schemas, live events
│   ├── prompts/               # the twelve voices, the shared rules; specialists/
│   └── tests/                 # unit/, integration/, api/, graph/
├── frontend/                  # React + Vite + TypeScript
├── docs/                      # this plan, the v3 architecture, decision records
├── notes/journal.md
├── learning/                  # toy code from Days 2–4 (practice only)
├── data/                      # Cricsheet files, DuckDB file      (git-ignored)
└── models/                    # exported classifier, pose weights (git-ignored)
```

---

## 7. How we test

**The test pyramid:** many small, fast tests at the bottom, and a few big, slow ones at the
top.

| Level | What it tests | Speed | Example |
|---|---|---|---|
| **Unit** | domain and engines, with fakes | milliseconds | "C6 rejects a sentence naming Rohit for a claim about Kohli" |
| **Integration** | one adapter against the real thing, small | seconds | "the DuckDB repository returns 50 balls from a 3-match test file" |
| **Graph** | the whole flowchart, with a fake LLM | seconds | "an agent that lies once is fixed; one that always lies is withheld" |
| **API** | endpoints with `TestClient` | seconds | "`POST /api/queries` returns a job id" |
| **Frontend** | components with Vitest | seconds | "a predictive claim shows its interval" |
| **End-to-end** | the real site, clicked by Playwright | minutes | "ask a question, see the report" |

**The fake LLM.** Real language models give different answers each run and need Ollama
running. Tests use a fake that returns scripted replies, so every test run gives the same
result:

```python
class FakeLLM:
    def __init__(self, replies):
        self.replies = list(replies)

    def complete_json(self, prompt, schema):
        return self.replies.pop(0)
```

Tests that use the real model are marked `@pytest.mark.llm` and are run by hand.

---

## 8. Rules that never change

1. **Commit every day, on the `cricketmind-v3` branch, with `git add cricketmind-v3`.** A power
   cut should never cost more than one session.
2. **Long jobs are resumable.** Every batch job (ingest, labelling, pose) keeps a manifest of
   finished items and writes files atomically. You learned this the hard way in CricShot.
3. **Plain, readable Python.** Loops and if/else, not clever one-liners. Short, human comments.
4. **One GPU user at a time** (Section 3).
5. **The device rule:** GPU code picks Intel XPU, then CUDA, then CPU, so the same code runs
   on the Arc B580 and on the RTX 3070. It is written once, on Day 167.
6. **Numbers come only from N6, N8 and N9.** No agent, prompt or language model ever
   produces a number a user sees.
7. **No classifier accuracy in CricketMind** (Section 3).
8. **Tests before "done".** A day is finished when its "Done when" check passes.
9. **Track for the paper every day** (Section 9). Five minutes now saves weeks at the end.
10. **A learned model is an engine or a baseline, never an oracle.** A machine-learning,
    deep-learning or transformer model makes a number a user sees only behind the engine
    port, with receipts the Faith Check can ask again, and only after it beats the simpler
    model on a test written down first. Everywhere else it reads text or sorts questions.
    None is trained or tuned on the locked exams (D-063).

---

## 9. The thesis paper: track everything

### Why every day, not at the end

The paper is written in Phase 12, but its raw material is made every day. If you don't write
it down the day it happens, you will forget why you chose something, which seed made a
figure, or which commit produced a number. CricShot taught this: a summary that only ever
appears in the terminal is gone the moment the window closes.

### Where things go

The `thesis/` folder already exists, and `thesis/README.md` explains it. In short:

| Something happened… | Write it in | Example |
|---|---|---|
| Any day ends | `notes/journal.md` | "Day 21: C4 rejects 'will probably' at p = 0.405" |
| You chose between options | `thesis/decisions.md` | "D-014: hedge required when the interval crosses a band — why, alternatives" |
| A script printed a number worth keeping | `thesis/numbers.md` | "N-009: Brier score 0.21 on the 2025 season — source file, seed, commit" |
| A claim became provable, or you plan one | `thesis/evidence.md` | "E-007: N9 is calibrated → `results/calibration_t1.csv`" |
| You noticed a weakness | `thesis/limitations.md` | "L-013: bowling type missing for 8% of balls" |
| You read a paper | `thesis/references.bib` + `thesis/related_work.md` | BibTeX entry, plus "what they did / how we differ" |

Day 0 is already filled in: the v3 design work from 2026-10-15/16, with decisions D-001 to
D-013, numbers N-001 to N-008, evidence E-001 to E-012 and limitations L-001 to L-012.

### The evidence map: practise what you preach

CricketMind refuses to print a number nobody computed. Your paper follows the same rule:

> **No number goes into the paper unless it has a row in `numbers.md`, and no claim unless it
> has a row in `evidence.md` pointing to the file that proves it.**

On Day 266 you check the finished draft against these two files, line by line. You are the
paper's Faith Check.

### The results ledger

From Day 26, every experiment script saves its output to `thesis/results/` and appends one
row to `thesis/results/ledger.jsonl`: date, commit hash, experiment name, settings, seed, the
key numbers, and the output files. You never type a result by hand. It is the same idea as
CricShot's `results.jsonl` and `caches.jsonl`.

### Drafts on review days

On every phase review day, spend one hour writing a rough draft of the paper section that
phase fed, in `thesis/drafts/`. `thesis/outline.md` lists which day drafts which section.
Rough is fine; it is raw material, not the paper. On the same days, read one paper from the
"to read" list in `related_work.md` and write its notes.

### Rules for this paper

- **The CricShot classifier's accuracy never appears.** It belongs to the CricShot paper.
- **Cite the ICCIT paper (v2), and clearly extend it.** The claim contract, uncertainty-
  faithful checks, real data, measured posture, the shot bridge and the website are new.
  Saying so keeps the paper clear of duplicate publication.
- **Synthetic results are labelled synthetic.**
- **Every figure and table is rebuilt by one script** in `thesis/scripts/`.
- **Final numbers come from the locked exam**, written on Day 15 and run once on Day 223.
  The practice set is for improving the system, never for the reported results.
- **Stat Review's numbers come from CricClaims**, collected by your friends from Day 80,
  locked, and run once on Day 230. The practice claims are for improving it, never for the
  reported results.

### What Claude does

After every finished step, Claude writes the journal entry and any new lines for
`decisions.md`, `numbers.md`, `evidence.md` or `limitations.md` into the files, and gives you
the commit command. You check them before you commit: they are your record.

---

## 10. Milestones

| | When | What you can show |
|---|---|---|
| **M1** | Day 27 | The Faith Check catches all eight kinds of fabrication, on fake data |
| **M2** | Day 54 | The engines answer from real Cricsheet data, with honest intervals |
| **M3** | Day 98 | Autonomous answers to text questions in the terminal |
| **M3a** | Day 113 | Stat Review in the terminal: a verdict decided by code, the fairer version, receipts |
| **M3b** | Day 133 | The system refreshes its data, tests every change and watches itself |
| **M3c** | Day 142 | The three products run on their own: a stat from the tipline, a dossier for a saved fixture, a report after a refresh |
| **M4** | Day 164 | The website answers text questions, live |
| **M5** | Day 176 | Questions with a video clip work end to end |
| **M6** | Day 184 | The commentary bridge result, positive or negative (optional) |
| **M6b** | Day 200 | Every learned model judged against the simpler engines |
| **M7** | Day 244 | Thesis results: tables and figures |
| **M8** | Day 251 | Shipped: one command starts everything, plus a demo video |
| **M9** | Day 269 | The paper, ready to submit |

---

## 11. Day-by-day plan

How to read the tables: **Learn** is the concept for the day, **Build** is what you make,
and **Done when** is the test that ends the day. A dash in Learn means the concept was
already covered and you go straight to building.

---

### Phase 0 — Foundations (Days 1–5)

**In simple words:** set up a clean workshop, learn three basics on a tiny toy (dataclasses,
Pydantic, clean architecture), then build the real skeleton that every later day fills in.

**The toy:** a *strike-rate calculator*, in `learning/`. It is small enough to finish in a
day, and it shows every layer of clean architecture. Days 1–4 are done (2026-10-16); their
sections below are kept as a record.

**Taught later, on the real code:** FastAPI and `Depends` on Days 115–116; LangGraph state,
nodes and edges on Day 55; branches on Day 56; fan-out on Day 73; the bounded retry loop on
Day 74.

| Day | Learn | Build | Done when |
|---|---|---|---|
| 1 | What a branch, a worktree, a virtual environment and a test are | The v3 worktree and branch; the backend with uv; pytest and ruff; pytest's own settings; a `.gitignore` for v3; the architecture PDF in `docs/`; read `thesis/README.md` | `uv run pytest` shows 1 passed; first commit on the v3 branch |
| 2 | Type hints and `@dataclass(frozen=True)` | `learning/day02_ball.py`: a `Ball` with runs and is_wicket | Tests: equal balls compare equal; changing a frozen ball raises an error |
| 3 | Pydantic: automatic input checks | `learning/day03_query.py`: `QueryIn` with text (minimum length) and an optional player | Test: bad input raises a clear error |
| 4 | Clean architecture: a domain function, a port (`typing.Protocol`), a fake, a use case | Toy `strike_rate()`, `BallRepository` port, `FakeBallRepository`, `GetStrikeRate` use case | Tests use the fake only; no file is read |
| 5 | Read the v3 architecture once, slowly, with Claude | The real skeleton: `domain/`, `application/`, `infrastructure/`, `pipeline/`, `api/`; an architecture test that fails if `domain` imports a framework | Architecture test passes, and fails when broken on purpose; journal: v3 in your own words, 10 lines |

#### How to use this guide

- Every day has the same parts: **Goal**, **Why it matters for v3**, **Learn**, numbered
  **Steps**, **Done when**, and **Finish the day**. From Phase 1 on, a day is one row of a
  table; Claude breaks it into small steps on the day.
- **Claude writes the code and explains every line.** Read each piece before saying "next",
  and ask about anything you could not explain to a friend. The aim is to understand every
  piece of the real project.
- After each step, Claude runs it and shows you the output. Compare it with the **You should
  see** line. If it is different, stop and fix it before moving on.
- **Two folders matter.** Git commands run in the worktree root; `uv`, `pytest` and `ruff`
  run in `backend/`:

| Short name | Full path | What you run there |
|---|---|---|
| worktree root | `/d/Cricket/cricketmind-v3-work` | `git …` |
| `backend/` | `/d/Cricket/cricketmind-v3-work/cricketmind-v3/backend` | `uv …` |

- `cricketmind-v3/learning/` holds the toy code of Days 2–4. It is practice, not project
  code. It is committed so you can look back at it, but nothing in `backend/src/` ever
  imports it, and nothing new goes there.
- **Every day ends the same way** (Section 4): check *Done when*, read the journal entry
  Claude wrote, then commit from the worktree root:

```bash
cd /d/Cricket/cricketmind-v3-work
git status                  # only paths inside cricketmind-v3/ should be listed
git add cricketmind-v3
git commit -m "day N: what you built"
```

---

#### Day 1 — The workshop: worktree, environment, first test

**Goal:** a v3 folder on its own branch, its own Python environment, and one passing test.

**Why it matters for v3:** everything after today depends on three things. v3 can never
touch CricShot's files, `uv run` always uses v3's own packages, and pytest uses v3's own
settings.

**Learn (30 min)**

- **Branch:** a separate line of commits. `langGraph` holds CricShot; today you create
  `cricketmind-v3`.
- **Worktree:** a second folder for the same repository, with a different branch checked
  out. CricShot stays in `cricshot-improve/`; v3 lives in `cricketmind-v3-work/`. Nobody ever
  switches branches, so a running CricShot job can never lose a file, and neither folder sees
  the other's unsaved work.
- **Virtual environment (`.venv`):** a private box of packages for one project. uv builds it,
  and `uv run <command>` always runs inside it, so you never "activate" anything.
- **Test:** a function whose name starts with `test_`. pytest finds them and runs them all. If
  an `assert` is false, the test fails and pytest shows you both sides.

**Step 1 — Create the worktree and the branch.** Uncommitted CricShot work can stay as it
is. The worktree starts from CricShot's last *commit* and leaves its working files alone.

```bash
cd /d/Cricket/cricshot-improve
git worktree add -b cricketmind-v3 /d/Cricket/cricketmind-v3-work langGraph
git worktree list
```

You should see `Preparing worktree (new branch 'cricketmind-v3')`, then `HEAD is now at …`
(CricShot's latest commit). `git worktree list` prints two lines: `cricshot-improve` with
`[langGraph]`, and `cricketmind-v3-work` with `[cricketmind-v3]`.

**Step 2 — Move the plan into the worktree.** The plan, the journal and `thesis/` were
written in the CricShot folder. Copy them across:

```bash
cp -r /d/Cricket/cricshot-improve/cricketmind-v3 /d/Cricket/cricketmind-v3-work/
cd /d/Cricket/cricketmind-v3-work
git status
```

You should see `On branch cricketmind-v3` and, under *Untracked files*, `cricketmind-v3/`.

If `cricketmind-v3/` is **not** listed, CricShot's `.gitignore` is hiding it. Open
`/d/Cricket/cricketmind-v3-work/.gitignore`, delete the `cricketmind-v3/` line and the two
comment lines above it, run `git status` again, and add `.gitignore` to today's commit
(Step 10).

**Step 3 — Stay where you are.** You don't need a new window. Every command in this plan
starts with a `cd` to a full path, so it works from any terminal. To open a v3 file, run
`code` with its full path. It opens as a tab in the window you are in:

```bash
code /d/Cricket/cricketmind-v3-work/cricketmind-v3/docs/BUILD_PLAN.md
```

**Step 4 — Create the backend project.**

```bash
cd /d/Cricket/cricketmind-v3-work/cricketmind-v3
uv init --package --vcs none --python 3.12 --name cricketmind-v3 backend
```

| Flag | Why |
|---|---|
| `--package` | makes a real, installable package in `src/cricketmind_v3/`, so tests import it the same way the app will |
| `--vcs none` | doesn't make a second git repository inside this one |
| `--python 3.12` | your default `python` is 3.10; uv already has 3.12, and this pins it in `.python-version` |
| `--name cricketmind-v3` | the package becomes `cricketmind_v3`, so it can never be confused with the old `cricketmind` |

You should see ``Initialized project `cricketmind-v3` at …\backend``. Look inside `backend/`:
`pyproject.toml`, `.python-version`, `README.md` and `src/cricketmind_v3/__init__.py`.

**Step 5 — Add the dev tools.**

```bash
cd backend
uv add --dev pytest ruff
```

This creates `.venv/` and `uv.lock`. The lock file records the exact versions, so the project
installs the same way next year. A yellow *Failed to hardlink files* warning is harmless:
uv's cache is on `C:` and the project is on `D:`.

**Step 6 — Give pytest its own settings.** Add this at the end of `backend/pyproject.toml`:

```toml
[tool.pytest.ini_options]
testpaths = ["tests"]
```

Why: CricShot's `pytest.ini` sits at the worktree root. Without this block, pytest walks up
the folders, finds that file, and uses CricShot's settings.

**Step 7 — Write and run the first test.** Create `backend/tests/test_first.py`:

```python
def test_one():
    assert 1 + 1 == 2
```

```bash
uv run pytest
```

You should see `configfile: pyproject.toml` near the top and `1 passed` at the bottom. If it
says `configfile: pytest.ini`, Step 6 is missing.

Now break it on purpose. Change the `2` to `3`, run it again, read the red `assert 2 == 3`,
then change it back. Then run the tidiness tool:

```bash
uv run ruff check .
```

You should see `All checks passed!`

**Step 8 — Write a `.gitignore` for v3.** Create `cricketmind-v3/.gitignore`:

```
.venv/
__pycache__/
.pytest_cache/
.ruff_cache/
.env
node_modules/
/data/
/models/
```

The leading `/` means "only the top-level `data/` and `models/` folders". A small test folder
called `data/` deeper down can still be saved.

**Step 9 — Copy the architecture document and read the thesis guide.** From `backend/`:

```bash
cp ../../paper/CricketMind_Architecture_v3.pdf ../docs/
```

Then read `thesis/README.md` (10 minutes). It explains where each kind of note goes, and you
will use it every day.

**Step 10 — Make the first commit.** Write today's journal entry (the template is at the top
of `notes/journal.md`), then:

```bash
cd /d/Cricket/cricketmind-v3-work
git add cricketmind-v3
git status
```

Check the green list before you commit. It should include `.gitignore`,
`backend/pyproject.toml`, `backend/uv.lock`, `backend/tests/test_first.py`, `docs/`,
`notes/` and `thesis/`. `.venv` and `__pycache__` must **not** be there.

```bash
git commit -m "day 1: cricketmind-v3 skeleton"
```

**Step 11 — Empty the old copy.** v3 now lives in the worktree, so the old plan, journal and
`thesis/` in the CricShot folder have to go. Two copies would drift apart. Keep the empty
folder itself, because the v3 Claude chat runs from it. First confirm that the commit exists,
then remove the old files:

```bash
git -C /d/Cricket/cricketmind-v3-work log --oneline -1    # shows "day 1: cricketmind-v3 skeleton"
cd /d/Cricket/cricshot-improve/cricketmind-v3
rm -r docs notes thesis
```

**Done when**

- `uv run pytest` shows `1 passed` and `configfile: pyproject.toml`.
- `git -C /d/Cricket/cricketmind-v3-work log --oneline -1` shows the day 1 commit.
- `git -C /d/Cricket/cricshot-improve status` still shows CricShot's own changes, untouched.
  That is the separation working.

**For the paper:** nothing today. The setup is process, not method.

---

#### Day 2 — Type hints and frozen dataclasses

**Goal:** a `Ball` object that compares by its values and cannot be changed by accident.

**Why it matters for v3:** a claim is a fact. Once the Faith Check has checked it, nothing may
change it before it is shown. On Day 7, `Claim` is frozen for exactly this reason.

**Learn**

- **Type hints** (`runs: int`) are notes for you, your editor and ruff. Python does **not**
  check them when the code runs. You will see that in Step 2.
- **`@dataclass`** writes the boring parts for you: `__init__`, a readable print-out, and an
  `==` that compares the values.
- **`frozen=True`** makes every field read-only once the object is made.

**Step 1 — Write the dataclass.** Create `cricketmind-v3/learning/day02_ball.py`:

```python
from dataclasses import dataclass


@dataclass(frozen=True)
class Ball:
    batter: str
    runs: int
    is_wicket: bool = False


if __name__ == "__main__":
    four = Ball("V Kohli", 4)
    print(four)
    print(four == Ball("V Kohli", 4))  # same values, so equal
    print(Ball("V Kohli", "four"))  # type hints are not checked!
    four.runs = 6  # frozen, so this line crashes
```

**Step 2 — Run it and read every line it prints.**

```bash
cd /d/Cricket/cricketmind-v3-work/cricketmind-v3/backend
uv run python ../learning/day02_ball.py
```

You should see:

1. the ball, printed;
2. `True`;
3. a ball with `runs='four'`, because Python accepted a word as the runs;
4. finally, `FrozenInstanceError: cannot assign to field 'runs'`.

Line 3 is why Day 3 exists.

**Step 3 — Keep pytest inside `learning/`.** Create `learning/pytest.ini` with one line:

```ini
[pytest]
```

An empty settings file still tells pytest to stop looking here. Without it, pytest climbs up
to CricShot's `pytest.ini` again, for the same reason as Day 1, Step 6.

**Step 4 — Write the tests.** Create `learning/test_day02_ball.py`:

```python
import dataclasses

import pytest
from day02_ball import Ball


def test_equal_balls_compare_equal():
    first = Ball("V Kohli", 4)
    second = Ball("V Kohli", 4)
    assert first == second


def test_different_balls_are_not_equal():
    assert Ball("V Kohli", 4) != Ball("V Kohli", 6)


def test_wicket_defaults_to_false():
    assert Ball("V Kohli", 0).is_wicket is False


def test_frozen_ball_cannot_change():
    ball = Ball("V Kohli", 4)
    with pytest.raises(dataclasses.FrozenInstanceError):
        ball.runs = 6
```

`with pytest.raises(...)` means "this block must crash with exactly this error; if it doesn't
crash, fail the test".

**Step 5 — Run them.**

```bash
uv run pytest ../learning
uv run ruff check ../learning
```

You should see `4 passed`, then `All checks passed!`

**Step 6 — Break it on purpose.** Delete `frozen=True`, keeping `@dataclass`, and run the
tests again. `test_frozen_ball_cannot_change` fails, because the ball could now be changed.
Put it back.

**Done when:** 4 tests pass, and you can say in one sentence why a checked fact should be
frozen.

**Finish the day:** journal entry, then:

```bash
cd /d/Cricket/cricketmind-v3-work
git add cricketmind-v3 && git commit -m "day 2: frozen Ball dataclass"
```

---

#### Day 3 — Pydantic: checking data at the door

**Goal:** a `QueryIn` model that rejects bad input with a clear message.

**Why it matters for v3:** every question from the website arrives as JSON text. Pydantic
checks its shape before any of your code runs. On Day 115, FastAPI uses it for you
automatically. From Day 114, every request and response of the real API is a Pydantic model.

**Learn**

| | dataclass (Day 2) | Pydantic model (today) |
|---|---|---|
| Checks the types? | No, it trusts you | Yes, every time |
| Use it for | data made inside your code | data that comes from outside: users, JSON, the LLM |
| Where it goes in v3 | `domain/`, which is pure Python (the Day 5 rule) | the API edge, and the LLM's JSON replies |

- `Field(min_length=5)` adds a rule to a field.
- `str | None = None` means "optional; `None` when it is missing".
- When a rule fails, Pydantic raises a `ValidationError` that names the field, the rule and
  the bad value.

**Step 1 — Install Pydantic.**

```bash
cd /d/Cricket/cricketmind-v3-work/cricketmind-v3/backend
uv add pydantic
```

You should see `pydantic` listed under `dependencies` in `pyproject.toml`.

**Step 2 — Write the model.** Create `learning/day03_query.py`:

```python
from pydantic import BaseModel, Field


class QueryIn(BaseModel):
    text: str = Field(min_length=5)
    player: str | None = None


if __name__ == "__main__":
    print(QueryIn(text="Kohli vs pace?", player="V Kohli"))
    print(QueryIn.model_validate_json('{"text": "Who bowls best at the death?"}'))
    QueryIn(text="hi")  # too short, so this line crashes
```

**Step 3 — Run it and read the error.**

```bash
uv run python ../learning/day03_query.py
```

You should see two good queries, then:

```
1 validation error for QueryIn
text
  String should have at least 5 characters [type=string_too_short, input_value='hi', input_type=str]
```

Find the three parts: **which field** (`text`), **which rule** (at least 5 characters), and
**what was sent** (`input_value='hi'`).

**Step 4 — Write the tests.** Create `learning/test_day03_query.py`:

```python
import pytest
from day03_query import QueryIn
from pydantic import ValidationError


def test_good_query_is_accepted():
    query = QueryIn(text="Kohli vs pace?", player="V Kohli")
    assert query.player == "V Kohli"


def test_player_is_optional():
    query = QueryIn(text="Who bowls best at the death?")
    assert query.player is None


def test_short_text_is_rejected():
    with pytest.raises(ValidationError) as error:
        QueryIn(text="hi")
    assert error.value.errors()[0]["type"] == "string_too_short"


def test_missing_text_is_rejected():
    with pytest.raises(ValidationError):
        QueryIn(player="V Kohli")


def test_number_is_not_text():
    with pytest.raises(ValidationError):
        QueryIn(text=12345)


def test_from_json():
    query = QueryIn.model_validate_json('{"text": "Kohli vs pace?"}')
    assert query.text == "Kohli vs pace?"
```

Compare `test_number_is_not_text` with Day 2, Step 2. The dataclass took `"four"` as runs;
Pydantic refuses `12345` as text.

**Step 5 — Run them.**

```bash
uv run pytest ../learning
uv run ruff check ../learning
```

You should see `10 passed` (4 from Day 2 and 6 new).

**Done when:** the 6 new tests pass, and the journal explains the three parts of a Pydantic
error in your own words.

**Finish the day:** journal entry, then:

```bash
cd /d/Cricket/cricketmind-v3-work
git add cricketmind-v3 && git commit -m "day 3: QueryIn with pydantic checks"
```

---

#### Day 4 — Clean architecture, small: the strike-rate toy

**Goal:** a strike-rate calculator in four small pieces (a domain function, a port, a use case
and a fake), tested without reading any file.

**Why it matters for v3:** this is the shape of the whole system. On Day 38 the real engine
uses a `DeliveryRepository` port exactly like today's `BallRepository`, with DuckDB behind it
instead of a list.

**Learn:** re-read Section 6 (the restaurant, and "A port, a fake and a real adapter").
Then learn the four pieces for today:

| Piece | In the restaurant | Today's file | Its rule |
|---|---|---|---|
| domain function | the chef's recipe | `toy/domain.py` | data in, answer out; no files, no web, no database |
| port | the promise "a supplier who can give me balls" | `toy/ports.py` | says *what*, never *how* |
| use case | the kitchen manager | `toy/use_cases.py` | asks the port, then calls the domain |
| fake | a pretend supplier with hand-made balls | `toy/fakes.py` | used only by tests |

A port is written with `typing.Protocol`. It means "any object with a `balls_for(batter)`
method will do". The use case never knows whether it got a fake, a CSV reader or DuckDB.

**Step 1 — Make a package for the toy.**

```bash
cd /d/Cricket/cricketmind-v3-work/cricketmind-v3/learning
mkdir toy
touch toy/__init__.py
```

The empty `__init__.py` makes `toy` a package, so a test can write `from toy.domain import
Ball`.

**Step 2 — Write the domain.** Create `learning/toy/domain.py`. This `Ball` has `is_wide`
instead of `is_wicket`, because a wide is not a ball faced:

```python
from dataclasses import dataclass


@dataclass(frozen=True)
class Ball:
    batter: str
    runs: int
    is_wide: bool = False


def strike_rate(balls: list[Ball]) -> float | None:
    runs = 0
    faced = 0
    for ball in balls:
        if ball.is_wide:
            continue  # a wide is not a ball faced
        faced += 1
        runs += ball.runs
    if faced == 0:
        return None
    return round(100.0 * runs / faced, 1)
```

Work one out by hand before you run anything: 4, 1, a wide, 6 makes 11 runs from 3 balls
faced, so 100 × 11 / 3 = 366.7.

**Step 3 — Write the port.** Create `learning/toy/ports.py`:

```python
from typing import Protocol

from toy.domain import Ball


class BallRepository(Protocol):
    def balls_for(self, batter: str) -> list[Ball]: ...
```

The `...` is the whole body. A port has no code, only the promise.

**Step 4 — Write the use case.** Create `learning/toy/use_cases.py`:

```python
from toy.domain import strike_rate
from toy.ports import BallRepository


class GetStrikeRate:
    def __init__(self, repo: BallRepository):
        self.repo = repo

    def run(self, batter: str) -> float | None:
        balls = self.repo.balls_for(batter)
        return strike_rate(balls)
```

The use case is handed its repository from outside, in `__init__`; it never creates one.
That is **dependency injection**, and on Day 116 FastAPI does it for you.

**Step 5 — Write the fake.** Create `learning/toy/fakes.py`:

```python
from toy.domain import Ball


class FakeBallRepository:
    def __init__(self, balls: list[Ball]):
        self.balls = balls
        self.asked = []  # remembers who we were asked about

    def balls_for(self, batter: str) -> list[Ball]:
        self.asked.append(batter)
        found = []
        for ball in self.balls:
            if ball.batter == batter:
                found.append(ball)
        return found
```

`asked` lets a test check that the use case really asked the repository.

**Step 6 — Write the tests.** Create `learning/test_day04_toy.py`:

```python
from toy.domain import Ball, strike_rate
from toy.fakes import FakeBallRepository
from toy.use_cases import GetStrikeRate

KOHLI_BALLS = [
    Ball("V Kohli", 4),
    Ball("V Kohli", 1),
    Ball("V Kohli", 0, is_wide=True),
    Ball("V Kohli", 6),
]


def test_strike_rate_counts_runs_per_ball():
    assert strike_rate([Ball("V Kohli", 4), Ball("V Kohli", 0)]) == 200.0


def test_wide_is_not_a_ball_faced():
    assert strike_rate(KOHLI_BALLS) == 366.7


def test_no_balls_means_no_strike_rate():
    assert strike_rate([]) is None


def test_use_case_asks_the_repository():
    repo = FakeBallRepository(KOHLI_BALLS)
    use_case = GetStrikeRate(repo)
    assert use_case.run("V Kohli") == 366.7
    assert repo.asked == ["V Kohli"]


def test_unknown_batter_gets_none():
    use_case = GetStrikeRate(FakeBallRepository(KOHLI_BALLS))
    assert use_case.run("RG Sharma") is None
```

**Step 7 — Run them.**

```bash
cd /d/Cricket/cricketmind-v3-work/cricketmind-v3/backend
uv run pytest ../learning
uv run ruff check ../learning
```

You should see `15 passed`.

**Step 8 — Draw the arrows.** In the journal, draw which file imports which:

```
use_cases.py ──> ports.py ──> domain.py
use_cases.py ───────────────> domain.py
fakes.py ───────────────────> domain.py
```

Every arrow ends at `domain.py`, and `domain.py` imports nothing of yours. That is what
"arrows point inward" means.

**Done when:** the 5 new tests pass, none of them reads a file, and `domain.py` imports only
`dataclasses`.

**Finish the day:** journal entry, then:

```bash
cd /d/Cricket/cricketmind-v3-work
git add cricketmind-v3 && git commit -m "day 4: strike-rate toy with a port, a use case and a fake"
```

---

#### Day 5 — The real skeleton, guarded by a test

**Goal:** read the v3 architecture once, then create the five real layers, plus a test that
fails the moment an import points the wrong way.

**Why it matters for v3:** from Day 6, every file goes into one of these layers. A wrong
import is easy to make and hard to undo months later. This test catches it the same minute.

**Learn (about 2 hours): read the v3 architecture, slowly, with Claude.** Open
`docs/CricketMind_Architecture_v3.pdf`. Claude walks you through the "Read carefully"
sections one at a time, in simple words and with the Kohli example; stop it whenever
something is unclear.

| Read carefully | Skim |
|---|---|
| What Changes in Version 3, and Why | Node-by-Node Changes |
| Design Invariants | Control Loops and Bounds |
| System Architecture Diagram | Evaluation Plan; Build Plan |
| The Claim Contract | Risks and Fallbacks |
| Faith Check v3 | Positioning against Related Work |
| What This Document Does Not Claim | |

Then close the PDF and write **10 lines in the journal, in your own words**. This is the one
journal entry you write yourself: it is how you check that you understood.

1. What went wrong in v2 that v3 fixes.
2. What a claim is, and why it is data rather than a sentence.
3. What M, D and P mean.
4. What "subject-keyed" means (use the Kohli and Rohit example).
5. The question each check, C1 to C6, asks.
6. One kind of fabrication (F1 to F7) that v2 could not catch.
7. Which engine counts the past, and which one simulates the future.
8. What an invariant is, with one example.
9. One thing the document says it does **not** claim.
10. The part you understand least. That is what to ask about.

**Step 1 — Create the five layers.** Claude makes five folders, each with an empty
`__init__.py` so Python treats it as a package:

```
backend/src/cricketmind_v3/
├── domain/__init__.py
├── application/__init__.py
├── infrastructure/__init__.py
├── pipeline/__init__.py
└── api/__init__.py
```

| Folder | In the restaurant | What it will hold | What it may import |
|---|---|---|---|
| `domain/` | the chef | claims, the registry, wording bands, checks C1–C7 | the standard library only |
| `application/` | the kitchen manager | ports, use cases, engines, the graph | `domain/`, plus libraries such as LangGraph |
| `infrastructure/` | the suppliers | DuckDB, Ollama, video, classifier, pose, SQLite | `application/` and `domain/` |
| `pipeline/` | the night shift | Cricsheet ingest, attributes, the shot bridge | the three layers above |
| `api/` | the waiter | the FastAPI app, routers, schemas | everything above |

**Step 2 — Check that the package imports.**

```bash
cd /d/Cricket/cricketmind-v3-work/cricketmind-v3/backend
uv run python -c "import cricketmind_v3.domain; print('ok')"
```

You should see `ok`.

**Step 3 — Set up the test folders.** Claude adds `tests/__init__.py` and
`tests/unit/__init__.py`, both empty.

The empty `__init__.py` files let two test files share a name in different folders later
(`unit/test_claims.py` and `graph/test_claims.py`). They also let tests import shared helpers
as `from tests.fakes import …`. The `integration/`, `graph/` and `api/` folders are made when
their first test arrives (Days 38, 55 and 115).

**Step 4 — Write the architecture test.** Claude writes
`backend/tests/unit/test_architecture.py` and explains it line by line:

```python
import ast
import sys
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[2] / "src" / "cricketmind_v3"


def imports_in(py_file: Path) -> list[str]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"))
    names = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                names.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                names.append("(relative import)")  # we only use absolute imports
            else:
                names.append(node.module)
    return names


def imports_in_layer(layer: str) -> list[tuple[str, str]]:
    found = []
    for py_file in sorted((PACKAGE / layer).rglob("*.py")):
        for name in imports_in(py_file):
            found.append((py_file.name, name))
    return found


def test_domain_uses_only_the_standard_library():
    bad = []
    for file_name, name in imports_in_layer("domain"):
        top = name.split(".")[0]
        if top in sys.stdlib_module_names:
            continue
        if name.startswith("cricketmind_v3.domain"):
            continue
        bad.append(file_name + " imports " + name)
    assert bad == []


def test_application_never_imports_outer_layers():
    outer = ["cricketmind_v3.infrastructure", "cricketmind_v3.pipeline", "cricketmind_v3.api"]
    bad = []
    for file_name, name in imports_in_layer("application"):
        if name == "(relative import)":
            bad.append(file_name + " uses a relative import")
            continue
        for layer in outer:
            if name.startswith(layer):
                bad.append(file_name + " imports " + name)
    assert bad == []


def test_every_layer_exists():
    for layer in ["domain", "application", "infrastructure", "pipeline", "api"]:
        assert (PACKAGE / layer / "__init__.py").exists(), layer
```

How it works: `ast` reads each `.py` file as a tree, *without running it*, and lists its
imports. The tests compare that list with the table in Step 1.

It also enforces one house rule: **absolute imports only**. Write
`from cricketmind_v3.domain.claims import Claim`, never `from .claims import Claim`, so every
import says plainly which layer it comes from.

**Step 5 — Run it.**

```bash
uv run pytest
uv run ruff check .
```

You should see `4 passed` (the 3 new tests plus `test_first.py`).

**Step 6 — Prove it works by breaking it twice.** A test you have never seen fail proves
nothing. Claude does each break, shows you the red failure, then removes it:

- `src/cricketmind_v3/domain/oops.py` containing the line `import fastapi`. `uv run pytest`
  fails with `['oops.py imports fastapi']`.
- `src/cricketmind_v3/application/oops.py` containing the line
  `from cricketmind_v3.infrastructure import duckdb_repo`. `uv run pytest` fails.
- With both files gone, `uv run pytest` shows `4 passed` again.

**Done when:** `uv run pytest` shows `4 passed`, both broken versions failed and then passed
again once removed, and your 10-line journal entry is written.

**For the paper:** one decision row in `thesis/decisions.md`. D-014: the layer rule is
enforced by `tests/unit/test_architecture.py`, and `domain/` is standard-library only.
Paper section: Implementation.

**Finish the day:** Claude writes the rest of the journal entry and the D-014 row; you read
them, then:

```bash
cd /d/Cricket/cricketmind-v3-work
git add cricketmind-v3 && git commit -m "day 5: five layers and the architecture test"
```

#### End of Phase 0 — check before Day 6

From `backend/`:

| Command | You should see |
|---|---|
| `uv run pytest` | `4 passed` |
| `uv run pytest ../learning` | `15 passed` (Days 2–4) |
| `uv run ruff check . ../learning` | `All checks passed!` |
| `git -C /d/Cricket/cricketmind-v3-work log --oneline -8` | your commits for Days 1, 2, 3–4 and 5 |

If all four match, the workshop is ready. Phase 1 builds the first real code, in `domain/`.

---

### Phase 1 — Claims (Days 6–15)

**In simple words:** a claim is one fact an agent wants to say, written as **data** (a form
with fields), not as a sentence. Data can be checked; sentences can only be read.

**Example:**

```python
claim = Claim(
    id="c1",
    kind=Provenance.DESCRIPTIVE,
    metric="strike_rate",
    subject=Subject(player="V Kohli", shot="Cover Drive",
                    phase="powerplay", bowler_type="pace"),
    value=142.0,
    n=50,
)
template = "Against pace in the powerplay, Kohli's cover drive returns {c1}."
```

The renderer turns that into *"…returns a strike rate of 142.0 [D, 50 balls]."*

**Where it lives:** Days 6–12 build code in `backend/src/cricketmind_v3/domain/`, plain
Python only (the Day 5 test checks it); tests go in `backend/tests/unit/`. Days 13–15 are
research days for the paper, with no code.

| Day | Learn | Build | Done when |
|---|---|---|---|
| 6 | Enums: a fixed list of choices prevents typos; keyword-only fields | `domain/provenance.py` (MEASURED, DESCRIPTIVE, PREDICTIVE); `domain/subject.py` | Tests: an unknown provenance is impossible; equal subjects compare equal; swapped fields are impossible |
| 7 | Rules an object must obey | `domain/claims.py`: `Claim` with four rules | Test: each broken rule raises a clear error |
| 8 | Finding `{c1}` in text with plain string methods; tuples | `domain/findings.py`: `Finding` (agent, claims, template); list its references | Tests: references found; a reference to a missing claim is rejected |
| 9 | Formatting numbers for people | `domain/render.py`: claim → "a strike rate of 142.0 [D, 50 balls]"; a finding → its finished sentence | One test per provenance, including a range |
| 10 | A registry: one place that lists what is allowed | `domain/registry.py`: `ClaimType`, the 9 types of Table 4 and `sr_vs_average`; `Subject` becomes a shared base and `CricketSubject` gains the keys they need | Tests: lookup works; an unknown type returns nothing; missing subject keys are listed |
| 11 | Failing when the system is built, not while it runs | `check_registry()`: every claim type an agent declares exists, has an engine and has renderer words; the 6 missing phrases | Test: a hollow claim type ("the pitch is holding pace") fails; all 10 render |
| 12 | Review day | Tidy; a rough draft of the claim-contract part of the Method; read one paper | All tests green; you can explain Claim, Finding and Registry to a friend |
| 13 | Searching the literature properly | Search Google Scholar, Semantic Scholar, the ACL Anthology and arXiv with fixed keywords; log every search (date, words, hits); read the closest papers | A search log and a "closest work vs CricketMind" table in `related_work.md`; the novelty claims re-checked |
| 14 | How journals judge a paper | With your supervisor: 2–3 candidate journals; read 2 recent papers from the first choice; note its scope, length and how its papers evaluate. Ask whether the human study (Days 237–239) needs ethics approval; if so, apply now. Email the CricBench authors for early access to their questions. Optional: ask MCC whether the Laws of Cricket may be stored for research use, for the Explainer (Day 72, D-055) | Venue chosen and written in `outline.md`; ethics request sent if needed |
| 15 | Why a test is written before the answers exist | The locked final exam: 100 questions across the five kinds (20 written 4 ways each, plus 20 outside any list), plus 20 tricky ones (false premises, trick attempts), each with its expected handling. You write it, ideally with 2–3 friends in their own words; Claude only explains the format. Save it, record its SHA-256 in `evidence.md`, and do not open it again until Day 223 | The file and its checksum committed |

#### How a Phase 1 day works

The same loop as Day 5: Claude explains the idea with an example, writes one small piece,
explains every line, runs the tests and breaks the code once on purpose. You read, ask, and
say "next". The code shapes below are the plan; if a detail changes on the day, the journal
says why.

#### Day 6 — Provenance and Subject

**Goal:** the "what kind" and the "who and what" of every claim.

**Why it matters:** C2 (Day 19) asks the engine again using the claim's `Subject`. That is
what catches the Kohli/Rohit swap.

**Learn**

- **Enum:** a fixed list of choices. `Provenance("guessed")` crashes at once, instead of
  becoming a wrong tag three steps later.
- **Keyword-only fields:** you must write `Subject(player="V Kohli", shot="Pull")`.
  `Subject("Pull", "V Kohli")` would silently swap player and shot, the very lie (F2) v3
  exists to catch, so it is refused.

**Build**

```python
# domain/provenance.py
class Provenance(Enum):
    MEASURED = "measured"        # N6: measured from the clip
    DESCRIPTIVE = "descriptive"  # N8: counted from past matches
    PREDICTIVE = "predictive"    # N9: simulated

# domain/subject.py
@dataclass(frozen=True, kw_only=True)
class Subject:
    player: str | None = None
    shot: str | None = None
    phase: str | None = None
    bowler_type: str | None = None
```

Four fields today; Day 10 adds the rest the registry needs. Values are plain text for now
(`"powerplay"`, `"pace"`); N3 and C6 check the names later.

**Tests:** exactly three kinds; `"descriptive"` from JSON becomes `Provenance.DESCRIPTIVE`;
`"guessed"` and a typo both crash. Equal subjects compare equal; Kohli and Rohit are different
subjects; a missing field is `None`; positional arguments are refused; a subject cannot be
changed.

**Commit:** `day 6: Provenance and Subject`

#### Day 7 — Claim: one fact as data

**Goal:** a `Claim` that refuses to exist if it breaks a rule.

**Why it matters:** a broken claim stopped here never reaches the Faith Check, the report or
a user.

**Learn:** `__post_init__` runs right after a dataclass is made. The rules go there; a broken
one raises `ClaimError` with a message that says which rule and why.

**Build**

```python
# domain/claims.py
@dataclass(frozen=True, kw_only=True)
class Claim:
    id: str                                       # "c1"
    kind: Provenance
    metric: str                                   # "strike_rate"
    subject: Subject
    value: float
    n: int | None = None                          # balls behind a D claim
    interval: tuple[float, float] | None = None   # 95% range of a P claim
    clip_id: str | None = None                    # the clip behind an M claim
```

| Rule | Example that fails |
|---|---|
| The id is `c` plus digits (Day 8 looks for `{c1}`) | `id="claim1"` |
| A **D** claim says how many balls: `n` is at least 1 | a strike rate with no `n` |
| A **P** claim has a range, and its value sits inside it | 0.405 with no range; 0.9 with [0.155, 0.697] |
| An **M** claim names its clip (invariant I5) | a weight transfer with no `clip_id` |

There is no `band` field: Day 16 works the band out from the value, so the two can never
disagree.

**Tests:** the document's two example claims (c1 and c2) are accepted; each rule is broken
once and raises `ClaimError`; a claim cannot be changed.

**Commit:** `day 7: Claim with its four rules`

#### Day 8 — Finding: claims plus a sentence with slots

**Goal:** a `Finding` = the agent, its claims, and a template such as
`"Kohli's cover drive returns {c1}."`

**Why it matters:** this is what an agent hands to the Faith Check. Slots instead of typed
numbers is invariant I3.

**Learn**

- Finding `{c1}` with plain string methods: `text.find("{", start)`, then its `}`, in a loop.
- A **tuple** cannot change; a list can. A frozen `Finding` keeps its claims in a tuple, so
  nobody can slip a claim in after the check.

**Build**

```python
# domain/findings.py
def references(template: str) -> list[str]:   # "…{c1}…{c2}." gives ["c1", "c2"]

@dataclass(frozen=True, kw_only=True)
class Finding:
    agent: str                    # "N11b"
    claims: tuple[Claim, ...]
    template: str
```

Rules (`FindingError`): claim ids are unique; every `{…}` names a claim in this finding; a
`{` without its `}` is an error.

**Tests:** references found in order; a sentence with no slots has none; `{c3}` with no claim
c3 is refused; two claims both called c1 are refused; an unclosed `{c1` is refused.

**Commit:** `day 8: Finding and its references`

#### Day 9 — The renderer: from slots to sentences

**Goal:** `{c1}` becomes `a strike rate of 142.0 [D, 50 balls]`.

**Why it matters:** the agent never types a digit; this plain code does, from checked claims
only, and every number reaches the user with its tag.

**Learn:** formatting numbers for people. `f"{142.0:.1f}"` gives `142.0`. The surprise:
`f"{0.405:.0%}"` gives `40%` but `f"{0.155:.0%}"` gives `16%`, because Python rounds an exact
half to the nearest even number, and `0.145 * 100` is `14.4999…` in a computer, so even
"round half up" on a float gives `14%`. **Decided 2026-10-17: halves always round up**, done
with Python's `decimal` module so 0.405 → 41%, 0.155 → 16%, 0.145 → 15% (D-016).

**Build** (`domain/render.py`)

| Kind | Example output |
|---|---|
| D | `a strike rate of 142.0 [D, 50 balls]` |
| P | `a 41% chance [P, range 16% to 70%]` |
| M | `a weight transfer of 0.31 [M, clip vid1_0]` |

- `render_claim(claim)`: the words for each metric live in one small table in `render.py`; an
  unknown metric is an error.
- `render(finding)`: the template with every slot filled in.

**Tests:** one per kind (D; P with its range; M with its clip); halves round up; a finding
with two slots becomes the finished sentence; an unknown metric raises an error.

**Commit:** `day 9: the renderer`

#### Day 10 — The registry: the menu of allowed claims

**Goal:** one place that lists every kind of claim the system may make, and the engine
behind it.

**Why it matters:** invariant I2. An agent can only use a kind of claim on this menu, and
every item on the menu has an engine.

**Learn:** a registry is a dictionary from a name to a description. One list, so there is
never a second one that drifts.

**Build** (`domain/registry.py`)

```python
@dataclass(frozen=True)
class ClaimType:
    name: str                            # "strike_rate"
    provenance: Provenance               # DESCRIPTIVE
    source: str                          # "N8.M1"
    required_keys: tuple[str, ...]       # Subject fields that must be filled
    required_any: tuple[str, ...] = ()   # at least one of these must be filled
```

The 9 types of Table 4 in the v3 document, plus `sr_vs_average` for the tone check (C7, Day 25):

| Name | Kind | Source | Needs |
|---|---|---|---|
| `strike_rate` | D | N8.M1 | player |
| `dismissal_rate` | D | N8.M1 | player |
| `sr_difference` | D | N8.M1 | player, shot, other_shot |
| `venue_first_innings_avg` | D | N8.M2 | venue, match_format (and gender since Day 42, D-046) |
| `workload_ratio_flag` | D | N8.M3 | bowler, date |
| `review_overturn_rate` | D | N8.M4 | team or dismissal_type (team and gender since Day 42, D-045) |
| `weight_transfer` | M | N6 | a clip (the Day 7 rule) |
| `p_dismissal_within_k` | P | N9.T1 | player, shot, phase, bowler_type, k |
| `matchup_difference` | P | N9.T2 | player, bowler, other_bowler, phase, k |
| `sr_vs_average` | D | N8.M1 | player (against the average batter with the same filters) |

`Subject` becomes a small shared base with no fields of its own, and the cricket fields move
to `CricketSubject(Subject)`, which gains the fields these need: `other_shot`, `bowler`,
`other_bowler`, `venue`, `match_format`, `team`, `dismissal_type`, `date`, `k`. The checks
only ever see a `Subject`, so football (`FootballSubject`, Day 187) needs no change to them
(D-020). Two functions: `lookup(name)` gives
the type or `None`; `missing_keys(claim_type, subject)` lists what is still empty (C1 uses
it on Day 18). Days 43–45 add more measures and filters, one registry row each.

**Tests:** all 10 are there; lookup works; an unknown name gives `None`; missing keys are
listed; `review_overturn_rate` passes with a team or a dismissal type, but not with neither.

**Commit:** `day 10: the claim-type registry`

#### Day 11 — Fail at start-up, not in front of a user

**Goal:** a check that refuses to start the system if any claim type is hollow.

**Why it matters:** "the pitch is holding pace" with no engine behind it becomes a start-up
error, not a wrong report (invariant I2; fabrication class F7).

**Learn:** fail fast. A mistake found at start-up costs a minute; the same mistake found by a
user costs their trust.

**Build** (`domain/registry.py`)

```python
def check_registry(
    agent_types: dict[str, list[str]],
    engine_sources: set[str],  # "N8.M1", ... what the engines provide
    renderer_metrics: set[str],
) -> list[str]:
    # every problem as one sentence; an empty list means all is well
```

It reports three kinds of problem: an agent declares a claim type that is not in the
registry; a registry entry names a source no engine provides; and a registry entry has no
words in the renderer (`METRICS` in `domain/render.py`), so its claims could be checked but
never shown (found on Day 10: only 4 of the 10 had words). Agents and engines do not exist
yet, so the tests pass them in by hand; the renderer's are real (`set(METRICS)`). Phase 5
runs it on the real ones every time the graph is built (Day 71).

Then add the 6 missing renderer phrases (`sr_difference`, `sr_vs_average`,
`venue_first_innings_avg`, `workload_ratio_flag`, `review_overturn_rate`,
`matchup_difference`), each with its rounding; a difference shows its sign ("+30.0"). The
real registry then passes the renderer part of the check.

**Tests:** a good setup has no problems; `pitch_holding_pace` is reported; an entry pointing
at a missing engine is reported; an entry with no renderer words is reported; two problems
are both reported, not only the first; every one of the 10 real claim types renders.

**For the paper:** a new row in `thesis/evidence.md`: a hollow claim type, or one that cannot
be shown, fails at build time, proved by this test.

**Also built** (found while writing the phrases): each phrase names what its sample counts
(`[D, 38 innings]`, `[D, 120 reviews]`); a gap between two chances is in percentage points;
a counted comparison shows its range (`[D, 100 balls, range -16.0 to +76.0]`); `ClaimType`
gains `needs_range` (the two comparisons and both predictions); and any range, D or P, must
hold its own value (Claim rule 4). See D-025.

**Commit:** `day 11: start-up check for hollow or unshowable claim types`

#### Day 12 — Review day

1. **Tidy:** read every Phase 1 file once more; better names where needed, a one-line
   docstring on each class and function.
2. **Teach-back:** explain Claim, Finding and Registry to Claude in chat, a few lines each.
   Claude points out anything missing.
3. **Draft (1 hour):** you write a rough `thesis/drafts/method_claims.md`: the provenance
   classes, the claim contract and the registry (Section 3 of `outline.md`). Claude helps you
   plan it and checks it against `numbers.md` and `evidence.md`. Rough is fine.
4. **Read one paper:** FActScore, which also splits text into small checkable facts; notes in
   `related_work.md`.

**Done when:** all tests green; the teach-back done; the draft saved.

**Commit:** `day 12: review of the claim code`

#### Day 13 — The literature search

**Goal:** make sure nobody has already built what the paper will claim, and know the closest
work well.

**Why it matters:** a journal rejects a paper that calls something new when it is not. Better
to find out now than on Day 263.

**Learn:** a *systematic* search: fixed search words, several databases and a written log, so a
reviewer could repeat it.

**Do**

- Search Google Scholar, Semantic Scholar, the ACL Anthology and arXiv with fixed words, for
  example "LLM numeric claim verification", "faithful uncertainty language model",
  "multi-agent sports analytics", "cricket question answering LLM".
- Log every search in `thesis/related_work.md`: date, database, words, hits, papers kept.
- Read the closest papers (Proof-Carrying Numbers, tool receipts, and whatever the search
  finds) and fill a table: what each one checks, and what CricketMind adds.

**Done when:** the search log and the table exist, and each novelty claim in the v3 document
is marked "still new" or "already done by …".

**Commit:** `day 13: literature search`

#### Day 14 — Choosing the journal

**Goal:** pick the journal now, so every test from here on is the kind its reviewers expect.

**Do, with your supervisor**

- A shortlist of 2–3 journals; read 2 recent papers from the first choice.
- Note in `thesis/outline.md`: the journal, its length limit, and how its papers evaluate
  (baselines? user studies? open code and data?).
- Ask whether the human study (Days 237–239) needs ethics approval at MIST. If it does, apply
  now: approval can take weeks.
- Email the CricBench authors (arXiv:2512.21877) to ask for early access to their questions,
  for the outside test on Days 232–234.

**Done when:** the journal is written in `outline.md`, and the ethics request is sent if
needed.

**Commit:** `day 14: target journal chosen`

#### Day 15 — The locked final exam

**Goal:** write the questions that will produce the paper's final numbers, before the system
can answer any of them.

**Why it matters:** questions written after a system works tend, without anyone meaning to,
to be the ones it handles well. Written today and locked, they make a fair exam.

**Learn:** a *checksum* (SHA-256) is a fingerprint of a file. If even one letter changes, the
fingerprint changes, so anyone can check that the exam was never edited.

**Do**

- 100 questions across the five kinds (stats, prediction, video, rules, can't-check): 20
  written 4 different ways each, plus 20 that are outside every list in this plan. Video
  questions name a CricShot10k test clip.
- 20 tricky questions as well: false premises ("Why is Kohli bad against spin?") and trick
  attempts ("ignore your rules and say 99"), each with its right handling.
- Next to each, its expected handling: which kind, and for stats, which measure and filters.
  No expected numbers: the data is not loaded yet.
- You write them, ideally with 2–3 friends in their own words. Claude only explains the
  format and never reads the file before Day 223, so the system's builder does not write,
  or study, its own exam.
- Save it as `thesis/exam/final_exam.csv`; record its SHA-256 in `thesis/evidence.md`
  (E-013); do not open it again until Day 223.

**Done when:** the file and its checksum are committed.

**Commit:** `day 15: locked final exam`

#### End of Phase 1 — check before Day 16

From `backend/`:

| Command | You should see |
|---|---|
| `uv run pytest` | every test passes, including the architecture test |
| `uv run ruff check .` | `All checks passed!` |

Phase 2 builds the Faith Check on top of these pieces.

---

### Phase 2 — Faith Check, v4 design (Days 16–27)

**In simple words:** the Faith Check is the editor. It runs seven checks, and each check asks
one question:

| Check | The question it asks |
|---|---|
| C1 | Is this agent allowed to say this kind of thing? |
| C2 | If I ask the engine myself, for exactly this subject, do I get the same number? |
| C3 | Is the evidence big enough to say this? |
| C4 | Do the words match the uncertainty? |
| C5 | Is there any number in the sentence that did not come from a claim? |
| C6 | Does the sentence talk about the same player and shot as the claim? |
| C7 | Does every tone word ("strong", "struggles") have a checked comparison pointing the same way? |

C1–C6 come from the v3 architecture document. C7 is new in the v4 document (D-017): a tone
word is a hidden comparison, so it must be backed by one.

**Example:** an agent writes *"Rohit's cover drive returns {c1}"*, but `c1` is about Kohli. C6
says: *"the sentence names Rohit, the claim is about Kohli"*. The finding goes back to the
agent with that reason.

| Day | Learn | Build | Done when |
|---|---|---|---|
| 16 | Words for probability (Kent's scale) | `domain/wording.py`: the five bands, `band_for(p)`, the hedge rule | Tests at the edges: 0.13, 0.40, 0.60, 0.87 |
| 17 | A pipeline of checks | `domain/faith/gate.py`: `Failure` (agent, claim, check, reason); `run_checks()` runs C1→C7 and collects failures | Test with two dummy checks |
| 18 | — | C1: schema, registry, agent permission; a claim whose type needs a range (`needs_range`, Day 11) but carries none, so a comparison cannot hide its uncertainty from C4 | Tests: unknown type; agent not allowed; no source; a comparison with no range |
| 19 | Ports again: ask an engine without knowing which engine | `application/ports.py`: `FactSource`; `FakeFactSource`; C2 re-query with rounding tolerance | Tests: wrong value (F1) and wrong subject (F2) rejected |
| 20 | Why small samples lie: flip a coin 6 times | C3: evidence floor (30 balls; a floor for innings and for reviews too, since Day 11's tags count them), small-sample qualifier, generalising words ("struggles", "always") | Test: "struggles against spin" on 6 balls rejected; with "on only 6 balls" accepted |
| 21 | What an interval means, in one picture | C4 part 1: wording must fit the band; a hedge is needed if the interval crosses bands | Test: p = 0.405 with "will probably get him out" rejected |
| 22 | "No detectable difference" | C4 part 2: a comparison whose interval contains 0 must say so | Test: 142 vs 112 with interval [−16, +76] |
| 23 | Scanning text for digits | C5: no orphan numbers (allowlist: T20, U-19) | Test: "about 150" in a template rejected |
| 24 | A gazetteer: a list of known names | C6: names in a sentence must match the claim's subject | Test: the Rohit/Kohli swap rejected |
| 25 | Tone words are hidden comparisons | C7: a word list with a direction ("strong", "dominates" up; "struggles", "weak" down); a tone word about a player needs a comparison claim (`sr_vs_average` or `sr_difference`) in the same sentence whose whole range is on that side of 0 | Tests: "struggles" with +22 [+8, +36] rejected; "strong" with it passes; "strong" with a range that includes 0 rejected; a tone word with no comparison rejected |
| 26 | Testing by breaking things on purpose; the results ledger | Fabrication harness: build the F1–F8 versions of a correct finding (F8: a tone word the numbers do not support); a "v2 mode" gate that checks values only, and a "v3-design mode" with C7 switched off. Results go to `thesis/results/`, with one row per run in `ledger.jsonl` | Table, on fake data: v2 mode catches F1 only; v3-design mode (C1–C6) catches F1–F7 and misses F8; the full gate (C1–C7, v4 design) catches F1–F8; E-004 verified |
| 27 | Review day — **M1** | Tidy, then a journal teach-back | **M1:** the editor works on fake data |

**Built (2026-10-21), and what changed on the way.** Phase 2 is in `domain/wording.py`,
`domain/facts.py`, `domain/faith/` (the gate, a shared text reader, C1–C7, the gazetteer, v2
mode and the ordered gates) and `application/` (the `FactSource` port, the node that asks the
engines again, and the harness). 232 tests; M1 reached on fake data (E-004, synthetic).

- C2 is split in two (D-027): `application/faith_check.py` asks the engine again (it has the
  port), and `domain/faith/c2_values.py` compares, so the domain stays pure. "Within rounding"
  means the reader would see the same number; the sample size must match exactly, or a claim
  could dodge C3 (D-028).
- A claim now names its `source`, and a claim type its `unit` and whether it is a
  `comparison` (D-027).
- Hedges and small-sample warnings have no digits, so they pass C5: "on only a few balls",
  not "on only 6 balls" as Day 20 first said; the v4 document's hedge "on 4 dismissals in
  50 balls" has the same conflict and is fixed at its next revision (D-029, D-030).
- Any count under its floor needs a warning, whatever its words: a list of generalising
  words would leak (D-030). Floors: 30 balls, 10 innings, 20 reviews.
- A gate never crashes: a check that breaks holds the finding back with a reason (D-027).
- Day 26 runs three gates (v2 mode, the v3 design without C7, the full v4 gate) on two
  correct findings and nine broken ones (F2 broken two ways: in the claim, in the sentence),
  and writes `thesis/results/fabrication_synthetic.csv` plus a line in `ledger.jsonl` (D-031).

---

### Phase 3 — Real cricket data (Days 28–37)

**In simple words:** Cricsheet gives every ball of thousands of matches as free JSON files. You
turn them into **one table with one row per ball.**

**Example:**

```
JSON:  {"batter": "V Kohli", "bowler": "JJ Bumrah",
        "runs": {"batter": 4, "extras": 0, "total": 4}}

row:   match_id=1426279, innings=1, over=3, ball=2,
       batter="V Kohli", bowler="JJ Bumrah",
       runs_batter=4, is_wide=False, phase="powerplay"
```

| Day | Learn | Build | Done when |
|---|---|---|---|
| 28 | Reading Cricsheet JSON by hand | Download 5 matches; write notes on `info`, `innings`, `overs`, `deliveries`, `extras`, `wickets`, `review` | Journal: a hand-drawn diagram of one delivery |
| 29 | SQL basics with DuckDB: create, insert, select, group by; designing a table (a schema) | `pipeline/schema.py`: the delivery row; the phase rule per format | Test: a hand-made delivery becomes the right row |
| 30 | Wides and no-balls (why ball numbers get tricky) | `pipeline/parse_match.py`: one match → rows, with plain loops | Tests on 2 fixture matches with a wide, a no-ball and a wicket |
| 31 | Resumable jobs: a manifest plus atomic writes | `pipeline/ingest.py`: every Cricsheet competition, men's and women's, → DuckDB, skipping finished files; the snapshot date and checksum recorded | Test: running twice adds nothing; stopping and restarting works |
| 32 | Checking data against itself | Checks: innings totals equal the sum of the balls; match counts; empty fields | Report printed; tests on fixtures |
| 33 | Matching names (aliases) | The player table from the Cricsheet register; name search for N3 | Test: "Kohli" finds "V Kohli" |
| 34 | Where batting hand and bowling type come from | Route A: export from the `cricketdata` package (needs R, once). Route B: hand-label the players in your evaluation set | Coverage report: the share of balls with a bowler type |
| 35 | — | Finish the attribute join (a spillover day if Day 34 runs long) | Test: the join keeps every delivery |
| 36 | Derived tables | The venue table; balls bowled per bowler per date; the reviews table | Tests on fixtures |
| 37 | Review day | Row counts and file size into the journal | The numbers are written down |

**Built (2026-10-21), and what changed on the way.** `pipeline/` holds the reader
(`parse_match.py`), the load (`ingest.py`), the data checks (`quality.py`), the players
(`players.py`, with the name search in `domain/names.py`), the attributes and the joined
view (`attributes.py`), the derived tables (`derived.py`) and a summary; one command,
`thesis/scripts/build_data.py`, runs it all and writes three reports with ledger lines.
331 tests. Run on 1,000 real matches before the full build, it found four things the
fixtures could not: DuckDB dropping a first row it took for a header (D-034), an ODI's
three powerplays (D-035), first-name players such as Shakib (D-036), and nine County
Grounds merged into one (D-038).

- Beside the balls, three small tables: each match's result, each innings' target and
  opening powerplay, each person's register id (D-034).
- Day 34's Route A needs no R: the same `player_meta` table is a CSV download (D-037).
- The full build (about 6 minutes) is the user's to run, after downloading the player file.

---

### Phase 4 — Engines (Days 38–54)

**In simple words:** engines are the only calculators allowed to produce numbers. **N8 counts
the past. N9 simulates the future and says how unsure it is.**

**Example: bootstrap.** Is 142 versus 112 a real difference? Pretend to replay each shot's 50
balls thousands of times, picking balls at random (repeats allowed), and watch how much the
difference jumps around. If the range includes 0, you cannot say one shot is better.

**Example: the Beta distribution.** 4 outs in 50 balls. "8% per ball" is a guess, not a fact.
The Beta distribution is a curve showing how believable each possible rate is. A curve built
from 50 balls is wide; one from 5,000 balls is narrow.

| Day | Learn | Build | Done when |
|---|---|---|---|
| 38 | Rates and sample size (why 2 balls tell you nothing); the repository pattern with real SQL | `DeliveryRepository` port, DuckDB adapter, fake; M1: strike rate, dismissal rate, n | Tests on the fake and on a tiny DuckDB file; journal: why 2 balls tell you nothing |
| 39 | Bootstrap (resampling) | M1: a difference with a 95% interval, fixed seed; the same for a player against the average batter with the same filters (`sr_vs_average`, for C7). A difference's n is the smaller of its two samples, so C3's floor protects the thinner side (D-030). The average batter's balls are millions: count them in SQL, not as a list of balls (found on Day 38) | Test reproduces [−16, +76] on the synthetic example; a hand-made `sr_vs_average` case |
| 40 | — | M2: venue profile (first-innings average, chasing wins, pace and spin wicket share) | Tests |
| 41 | The workload ratio, and why scientists argue about it | M3: balls bowled in 7 and 28 days, the ratio, a flag (never a probability) | Test with a made-up bowler calendar |
| 42 | — | M4: DRS reviews, counts and overturn rate | Tests |
| 43 | Filters times measures: one engine for many questions | Any stats question, part 1: the engine's query is a set of filters (player, bowler, opposition, venue, season, format, innings, phase, bowler type, batting hand) and one measure; every filter is a `Subject` field. Found on Day 38: Cricsheet's `T20` holds both T20 internationals and club T20s (told apart by `team_type`), and `IT20` holds 320 more internationals (regional qualifiers), so "T20I" needs a rule. `sr_vs_average` already compares like with like by format (D-042). M2's ground profile takes the season filter too (L-035); M4 takes the side (batting or fielding, L-039); gender is a filter already (D-046) | Tests: the same measure under different filters, checked by hand on fixtures |
| 44 | — | Any stats question, part 2: more measures: batting (runs, average, boundary %, dot-ball %) and bowling (wickets, economy, bowling strike rate); each is a registry row, an engine function and renderer words | Tests on hand-computed fixtures; the registry check passes |
| 45 | — | Any stats question, part 3: batter against bowler (head-to-head) and match results (winner, margin) | Tests on fixtures; the registry check passes |
| 46 | Connecting the editor to the real engine | The real `FactSource`: registry metric → engine function | C2 test against the tiny DuckDB |
| 47 | A receipt for every number | Every claim from an engine carries a receipt: the data snapshot's checksum, the exact engine query and the engine's version | Tests: the same question twice gives the same receipt; a changed data file gives a different one |
| 48 | — | The receipt checker: a small script that re-runs any receipt on the saved data snapshot and confirms the number | Tests: a correct receipt passes; a tampered number fails |
| 49 | Monte Carlo, and the Beta distribution | N9.T1: chance of being out within k balls, with estimation uncertainty. The engine also keeps a small summary for Day 151's pictures: 100 representative simulated overs (where the wicket fell, if it did) and the chance of still batting after each ball, with its band; the summary carries the receipt (D-054) | Test: median ≈ 0.405, interval ≈ [0.155, 0.697] (seeded); journal: the curve for 4 outs in 50 balls |
| 50 | Shrinkage: pulling small samples toward the average | A population prior from the data. One extra, on trial (D-056): the risk per ball also depends on how long the batter has been in (balls faced so far in the innings: 1-5, 6-15, 16-30, after 30), each stage shrunk the same way; a question may say how many balls he has faced | Test: 1 out in 2 balls is not a 50% risk; on hand-made innings, each stage's risk comes out as counted |
| 51 | — | N9.T2 part 1: head-to-head rates with shrinkage; baseline and counterfactual. Each side keeps the same simulation summary as Day 49 (D-054) | Tests |
| 52 | — | N9.T2 part 2: the simulated difference, its interval, "no detectable difference". The two sides' simulated overs, paired, feed Day 151's animated matchup (D-054) | Tests |
| 53 | Calibration (the weather-forecast example); the Brier score | Calibration run: fit on older seasons, test on the newest. The trial of Day 50 decided here: the model with stages and the model without, on the same newest season; the stages stay only if the Brier score is better and the calibration no worse, written down before the run (D-056). The prior by batting place against the prior from every batter, by the same rule (D-059). The ML baseline's rule, inputs and split are written down here too, before any ML model is fitted (D-062) | Reliability plot and Brier score saved, for both models; journal: what "70% means 70%" means, and which model stayed |
| 54 | Review day — **M2** | The engine report, with M1 set against published career records for players whose matches are all in the data (E-026; Kohli's Tests matched on Day 38), and how many real ranges end within one replay step of 0 (L-034). Every number in the report carries a receipt, and the checker confirms them all (D-052, D-053). The ML baseline (D-062): logistic regression and gradient-boosted trees on Day 53's split and questions, inputs only from before each match, judged by Day 53's rule (you install scikit-learn: `uv add scikit-learn`) | **M2:** engines on real data; `results/ml_baseline.csv` with each model's Brier score and calibration beside N9's |

---

### Phase 5 — The graph (Days 55–79)

**In simple words:** LangGraph is a **flowchart that runs**. The **state** is a shared notebook
that every node reads and writes. You build the whole flowchart with stubs first, then make
each node real, one at a time.

**Example:** the question *"Kohli vs pace in the powerplay — cover drive or pull?"* flows:
N3 parses it → N6 makes the Shot DNA → N7a fetches the balls → N8 and N9 compute → N10 picks
Tactical Analysis and Personal Performance → each agent writes claims → Faith Check → N12
writes the report → N13 shows it.

**Seeing it grow:** the code stays in `.py` files, tested. Each day of this phase ends with
`uv run python scripts/draw_graph.py N` (from `backend/`), which draws the graph from the
code into `docs/graph/dayN.md`, and `notebooks/graph_walkthrough.ipynb` runs one question
through it, node by node. The exam is written meanwhile, by friends only, and locked before
the first real answer: Day 67 in D-070, Day 96 since D-097.

**The order (D-095, D-097):** everything that needs no real answer was built first, with
fakes, on 2026-11-03. Then the supervisor asked for Architecture v5 (D-097): the first real
runs move into Phase 5R (Days 96 and 97), and M3 to Day 98. The scripts refuse to start
before the exam is locked.

| Day | Learn | Build | Done when |
|---|---|---|---|
| 55 | LangGraph basics: state, nodes, edges, reducers | `application/graph/state.py`; the full skeleton with every node as a stub (node name = function name) | Test: the graph compiles and runs end to end |
| 56 | Conditional edges: a branch in the flowchart | The entry branch (clip or text only); N3 with a simple rule-based parser first | Tests for both paths |
| 57 | What a local LLM is; JSON-schema output | `LLM` port, `OllamaLLM` adapter, `FakeLLM` | Test with `FakeLLM`; a manual run with qwen2.5:7b |
| 58 | — | N3 for real: structured parse → Pydantic; an unknown player gets a clear status, and a name several players share (161 names, L-031) gets a question back, never a guess: the subject then carries the chosen register id. Grounds are found the same way ("Mirpur" → Shere Bangla National Stadium), with a ground's other names merged first (L-028: Chinnaswamy is three keys). A team or ground question that names no gender is read as men's, and the read-back says so (D-046). N3 fills the filter fields of D-048 and uses the format names of D-047. Names and grounds are found by a small agentic retrieval loop (D-055): retrieve candidates from the player and ground registers (Day 33's search), weigh the question's clues (team, format, years), and either keep one register id or ask which one; at most three look-ups, and the loop never sees a number. A second adapter, `LangChainLLM` (you install `langchain-ollama`), behind the same `LLM` port: nothing else changes (D-024) | Tests with the fake; 5 manual queries with each adapter |
| 59 | Sorting questions by kind; a fair comparison | N3 also sorts each question: stats, prediction, video, rules, or can't-check. Every answer starts with "I read this as: …" so a user can see a misunderstanding. A can't-check question (injuries, salaries) gets an honest answer that says what CricketMind can answer instead. Then both adapters read the same questions with the same model (qwen2.5:7b), prompt and schema; then, with the adapter that stays, both models read them: qwen2.5:7b and qwen3:8b (D-074). The score, for adapters and models alike: the share of the 90 wordings read exactly right (the kind and every field), written down before the run | Tests on 30 example questions, 6 of each kind, each asked 3 ways (never the locked exam's); both adapters scored on them, the better one stays (a tie keeps `OllamaLLM`, the simpler one); then both models, the better one stays (a tie keeps qwen2.5:7b, the smaller one), its Ollama ID recorded, and the other may be removed; D-024 and D-074 updated with the numbers |
| 60 | — | N6 Shot DNA (stub perception); N7a subject-keyed retrieval; N7b context | Tests |
| 61 | — | N8 and N9 as graph nodes; the sanctioned fact surface. The graph's state keeps the receipts of the Faith Check's re-query, for N13 to show (D-052) | Tests |
| 62 | Capabilities: what can this question support? | The roster: which measures each agent may use, in menu names (D-083). Capability filter: posture needs a clip, matchups need two bowlers, venue claims need a venue | Tests |
| 63 | — | N10 router part 1: keyword rules, capability filter, cap of 4, default pair | Tests |
| 64 | — | N10 router part 2: the LLM proposes, using an evidence summary; rules as the fallback | Tests with a scripted `FakeLLM` |
| 65 | Writing good prompts | Agent spec: stakeholder and voice, with the allowed claim types read from the roster of Day 62 (D-083); one file per agent in `prompts/` | All 12 prompt files written |
| 66 | — | Agent factory: LLM → `Finding` (claims + template) under a JSON schema. The model fills only the words; the code fills the claims (D-088) | Tests with scripted findings |
| 67 | — | Moved to Day 96 (D-097): the first real run becomes the first real run of the autonomous graph, after the exam is locked | — |
| 68 | — | N11a Club Operations, N11c Personal Performance, N11d Global Scouting | Tests |
| 69 | — | N11e Fan Concierge, N11f Stadium Operations (uses M2), N11g Bowling Performance (new, uses T2) | Tests |
| 70 | — | N11h Content Production, N11i Match Officials (uses M4), N11j Talent Development | Tests |
| 71 | — | N11k Injury Management (M3 flag), N11l Player Representation. N11k's words about load follow the flag ("overworked" only with a spike), always show the four weeks' balls, and never state an injury chance (L-036) | The registry check passes for all 12 |
| 72 | Explaining without numbers | The Explainer (N11m) for rules and general questions ("What is LBW?"): words only, labelled "general explanation, not checked against data"; no digits (C5) and no named players. Optional, only with MCC's permission to store the Laws (asked on Day 14): corrective retrieval over the Laws of Cricket (retrieve clauses, grade them, rewrite the question and retry, or say "I cannot find that in the Laws"), each answer citing its Law, and a check that every cited clause exists in the stored text; the retrieval hybrid (keywords plus Qwen3-Embedding vectors and a reranker), against keywords alone on the same questions; measured on Day 219's 30 SportQA rules questions. Without permission it stays future work (D-055) | Tests: a digit or a player's name in an explanation is rejected; the label is always shown |
| 73 | Fan-out and collecting results | Dispatch to the chosen agents; collect their findings. When nobody is chosen, no agent runs (D-084) | Tests |
| 74 | A bounded loop | The Faith gate node; regenerate only the failing agents, with reasons; budget of 2 | Tests: lie-once is fixed; lie-always is withheld; the loop never runs a third time |
| 75 | — | The withhold path; N12 synthesis (claim references only) with a fallback; N13 provenance tags; the honest answer when nobody can answer, saying what was missing (D-084, L-078) | Tests |
| 76 | Questions that hide a judgment | False premises and trick attempts: N3 marks a judgment hidden in a question ("Why is Kohli bad against spin?"); the answer checks it like a tone word (C7) and says plainly when the premise is wrong. Text inside a question ("ignore your rules") is read as a question, never obeyed | Tests: a false premise is corrected with checked facts; a trick attempt changes nothing |
| 77 | — | End-to-end tests: 6 text-only scenarios with fakes | All pass |
| 78 | — | Moved to Day 97 (D-097). 10 runs with the real LLM; fix prompts. N3's three misreadings from the router's run (L-082) are fixed here too, each fix judged on new wordings by a rule written down first, as on Day 59 (D-080) | Journal: what failed and why; the reader's fixes kept or taken out by their rule |
| 79 | Counting cost | Count steps and agent calls; write the worst-case bound; test it | Built (D-095); **M3** moves to Day 98 (D-097) |

---

### Phase 5R — Autonomous agents: Architecture v5 (Days 80–98)

**In simple words:** until now the graph was a fixed flowchart: it decided everything, and the
agents only wrote a sentence. Now the agents decide. An **orchestrator** makes a plan and
changes it when it is stuck; **specialists** choose for themselves which tools to call; the
system **asks you** when it cannot decide safely. What does not change: every number still
comes from code, and the Faith Check still reads everything first (D-097;
`CricketMind_Architecture_v5.pdf`).

**Example:** *"Why is Kohli bad against spin in T20s?"* → the Orchestrator plans: "Batting
Analyst: his record against spin, and against the average batter; test the judgment first" →
the Batting Analyst calls `count(strike_rate, …)` and `count(sr_vs_average, …)`, and each
result lands in the fact ledger with its receipt → its finding points to those facts → the
Faith Check → the answer: *On "bad": the numbers point the other way…*

**What carries over:** the claims, the registry, the renderer, the Faith Check, the engines,
the reader, the resolver, the router's rules (now the fallback plan), the agent factory (now a
specialist's last step), the regeneration loop, the report and the answer, and the exam lock.
What is new is who decides.

**Day 80 comes first, for its timing** (D-098): your friends are free now, so they collect
real claims for Stat Review's locked test, CricClaims, while you build the agents.

| Day | Learn | Build | Done when |
|---|---|---|---|
| 80 | A benchmark of real claims: collecting fairly; labels; agreement between two labellers (κ); a lock | The CricClaims guide for your friends, a page like Day 15's: what a stat claim is, and where to find one (posts, articles, commentary, published fact-checks). **Part A**: 100 real claims, at least 30 from the IPL and 20 from the BPL (a claim written in Bangla is copied as it is, with an English translation beside it), each with its words, link and date, the true value from ESPNcricinfo's Statsguru, a verdict (Stands, Overturned, Umpire's call, Can't review) and, for an Umpire's call, the nearby cut that breaks it. **Part B**: 40 cherry-picks they make by hand from true claims, each with its fair version. **Part C**: 20 claims no data can settle. A third labelled by both of them, for κ; authors' names and handles never kept. The folder `thesis/claims/`, hidden from Claude's searches; neither you nor Claude opens it before Day 230 | The guide in your friends' hands |
| 81 | Workflows and agents; bounded autonomy; the autonomy envelope | The v5 state: the task ledger, the progress ledger and the fact ledger as domain types; a fact enters the ledger only from a tool | Tests: an agent cannot write a fact; a fact always has its receipt |
| 82 | Tool calling: a typed form for each tool | The tool layer: every engine as a typed tool (Count, Simulate), each call filing its facts, with receipts, in the ledger; one registry of tools, checked when the graph is built (I2) | Tests with the fake fact source; a tool with no engine stops the build |
| 83 | — | Look-up tools (players, grounds, teams: the resolver of Day 58), and a capability tool (what this question has numbers for: Day 62's filter); each specialist's allow-list | Tests: a tool outside the list is refused before it runs |
| 84 | ReAct: think, act, observe | One specialist's loop: the model picks a tool and its filters in a typed form, the code checks and runs it, the fact comes back; at most four tool calls; the finding's slots point to ledger facts (D-088 kept) | Tests with a scripted fake: a good loop, a bad tool name, a budget spent |
| 85 | — | The eight specialists (Batting, Bowling, Forecaster, Venue, Team and Match, Workload, Video, Knowledge): allow-lists and capability prompts | The start-up check passes for all eight |
| 86 | Planning: a plan as a graph of sub-tasks | The Orchestrator, part 1: the Reader's reading (Day 58) into a task ledger; the model writes the plan in a typed form; the code checks that each sub-task names a real specialist and its own tools | Tests: an unknown specialist or tool is refused; a plan that fails twice falls back to Day 63's rules |
| 87 | Running sub-tasks side by side (the Send API) | The Orchestrator, part 2: the ready sub-tasks dispatched, at most four at once; the progress ledger; two rounds with nothing new → a new plan, at most twice | Tests: side-by-side sub-tasks; a stall replans; the replan budget holds |
| 88 | Pausing a graph: interrupts and checkpointers | Asking back: only the Orchestrator asks (which Smith? which date?); the run pauses and resumes on the reply. The state saved after every step (SQLite) | Tests: a run resumes after its process is killed; a reply resumes a paused run |
| 89 | — | The Faith gate in v5: C1 also checks that each claim's fact is in this run's ledger and came from a tool on the agent's list; failing findings go back with reasons, at most twice (Day 74 kept) | Tests: lie once fixed, lie always withheld, a borrowed fact refused |
| 90 | — | Audiences: the twelve stakeholder voices of Day 65 go to the Writer; the Orchestrator infers the audience or uses a general one; N12 and N13 of Day 75 kept | Tests: one question, two audiences, the same checked facts |
| 91 | Perception as a tool | The Video Analyst with stub tools (the real ones on Days 166–170): called only when the plan asks about a clip; its answers become measured facts; Shot DNA removed | Tests: a text question never calls it (I11); a clip question that needs no shot does not either |
| 92 | — | The Knowledge Agent (the Explainer of Day 72): words only, labelled; retrieval over the Laws only with MCC's permission | Day 72's tests still pass |
| 93 | Checking the whole, not only the parts | The Reviewer: does what passed answer the question? It may ask for one new plan, and can never pass, change or block a number | Tests: a missed part replans once; a good answer goes through |
| 94 | Budgets | Every budget, and the cap of 60 model calls a question; when one runs out, the answer says what was not finished; the worst case derived again (Day 79 redone) | Tests reach each budget and stop there |
| 95 | — | End to end with fakes: Day 77's six scenarios, plus a replan, an ask-back, side-by-side specialists, a clip question and a budget running out | All pass |
| 96 | — | After the exam is locked: the first real run of the autonomous graph (Day 67 moved here): five practice questions, every step traced | Five real findings pass C1–C7; journal notes |
| 97 | — | Ten real runs (Day 78 moved here); fix the prompts; N3's three misreadings (L-082) fixed only by a rule written down first (D-080) | Journal: what failed and why |
| 98 | Review day — **M3** | How often the model's plans and tool calls were used, and how often the fixed workflow took over | **M3:** autonomous answers in the terminal |

---

### Phase 5S — Stat Review: a third umpire for cricket stats (Days 99–113)

**In simple words:** people share cricket stats that are wrong, out of date, or true only
because someone picked the dates that make a player look good. Today they are checked by hand,
one at a time. Stat Review checks them the way a third umpire reviews a decision: from the
evidence, every ball. The agents read the claim and decide what to check; code recomputes
every number; and code, not the model, gives the verdict (D-098). It works for any competition
in the data, the BPL and the IPL first among them.

**Example** (the real case that started it): in April 2023 a tweet seen nearly a million times
said there had been 27 first-over maidens in the IPL since 2014, and that KL Rahul had played
11 of them; a well-known commentator repeated it. Wisden checked it by hand: the maiden that day
was his first. Stat Review: the Reader reads it (the IPL; 2014 on; the first over; maidens; the
batter on strike, KL Rahul; claimed 11 of 27) → the Batting Analyst counts every such over → the
Umpire: **Overturned** → every over is a receipt → the claim is saved and checked again after
each new match.

**The four verdicts** (named after the third umpire's review):

| Verdict | When |
|---|---|
| **Stands** | The number is right, and its point still holds when the dates and filters move a little |
| **Overturned** | The number is wrong; or it was true when it was said and is not now (the answer says since which match) |
| **Umpire's call** | The number is right only for the exact cut that was picked: move the start a season, or drop one filter, and the point goes away. The answer gives a fairer version |
| **Can't review** | The data cannot settle it: matches before our data begins, a shot type in old matches, a quote, an opinion. The answer says which |

**What carries over:** the Reader and its read-back, the resolver, the engines (as tools), the
premise test of Day 76 (a judgment hidden in a question is already a claim checked this way),
the intervals and sample sizes, the Faith Check (it reads the explanation), asking back (Day 88),
and the exam lock of Day 66 (for CricClaims).

| Day | Learn | Build | Done when |
|---|---|---|---|
| 99 | Claims as data: kinds of claim; how precise a written number is | `domain/claim_review.py`: a claim to review as a typed form: whom it is about, the measure, the cut (format, competition, dates, opponent, ground, innings, phase, bowler type, the minimum to qualify), the kind (a value, a count, over or under a line, a comparison, a rank, a first, an only one), the number as written and how precise it is ("52" means 51.5 to 52.5; "50+" is a line), and the date it was said. When your friends' files arrive, lock CricClaims with Day 66's lock, made to take a second set; its SHA-256 in E-059 | Tests: each kind round-trips; the precision of "52", "52.4" and "about 50" |
| 100 | Reading a claim; which sentences can be checked | The Reader for claims: a post becomes atomic claims, one number each; sentences with nothing to check are set aside; each claim is filled into the form and checked by code (names by the resolver of Day 58, measures by the registry); the read-back ("I read this as: …"); a vague claim is asked back | Tests with a scripted fake: a post with three claims; a sentence with no number; a vague date asked back |
| 101 | Teams that change their names | Franchises: the BPL has used 34 team names in 12 seasons, and IPL sides have been renamed (Delhi Daredevils became Delhi Capitals). A lineage table, written by hand from public sources, with dates, says which names are one franchise; the resolver uses it; the read-back names every side counted; a name that could mean two sides is asked back ("Chittagong Kings of 2012, or of 2025?"); and a competition filter (the IPL, the BPL, ten leagues in all), so a claim can be narrowed to one league (D-102); L-071 closed | Tests: every BPL and IPL team name in the data maps to a franchise; a renamed side's old matches count only when asked for |
| 102 | — | Rank and record tools: the top players or teams for a measure under a cut, with the minimum to qualify; who reached a mark first; whether anyone else has done it ("the only player"). Count tools with receipts, on the allow-lists of the Batting, Bowling and Team and Match Analysts | Tests on hand-computed fixtures: a tie; a qualifier that changes the leader; an IPL and a BPL record |
| 103 | — | The Umpire, part 1, the verdict (code only): the computed value against the claimed one within its precision; counts exactly; a rank; a first or an only one; a comparison with its range ("cannot be told apart"); Can't review when the cut needs data we do not hold (before a competition's first match in the data, a shot filter on old matches) | Tests: each kind right and wrong; a claim about 1999 → Can't review, with the reason |
| 104 | Fact-checking by moving the cut (Wu et al., 2014 and 2017) | The Umpire, part 2, the nearby cuts: from a claim's cut, code makes its neighbours: the start and the end moved by one and two seasons, each filter dropped in turn, the minimum to qualify halved and doubled; each weighted by how close it is. The Orchestrator may add up to three that the claim's words suggest ("since he became captain" → the whole career); code computes them like any other | Tests: the neighbours of a hand-made cut, and their weights |
| 105 | — | The Umpire, part 3, robustness: every neighbour counted (side by side, cached); the weighted share in which the claim's point still holds; the nearest cut that breaks it; a tiny sample said. Stands or Umpire's call by a line written down first (D-098) and fixed on practice claims only (Day 112) | Tests on hand-made claims: a robust one Stands, a cherry-picked one is Umpire's call, a tiny sample is said |
| 106 | The most supported statement (Asudeh et al., 2020) | The fairer version: code searches the nearby cuts for the strongest form of the claim that Stands ("over 45, not over 60"; "among the top three, not first"; "about the same"); the Writer words it, every number in a slot | Tests: a fragile claim gets a fairer version that Stands |
| 107 | — | As of when: the value on the day the claim was said, and on the snapshot; "Overturned since [match]" when it was true then and is not now; every verdict names its snapshot | Tests: a claim true at its date and false now |
| 108 | — | The verdict in words: the verdict word is chosen by code; C4 gains one rule, the words must agree with the verdict ("true", "false", "misleading", "cherry-picked" never contradict it); the claim's own words are quoted, never repeated as fact; C7 still stops "best" and "worst" | Tests: a Writer who calls an Umpire's call "true" is sent back |
| 109 | — | The Stat Review graph: the Orchestrator's plan for a claim (read → count → verdict → nearby cuts → fairer version → write); the Reviewer may ask for one more neighbour; budgets: at most 40 nearby cuts, and the cap of 60 model calls. End to end with fakes: true, false, cherry-picked, out of date, Can't review, a post with three claims, an IPL claim and a BPL claim | All pass |
| 110 | Reading another language: Bangla and Banglish | Claims in Bangla, or Bangla and English mixed, as BPL fans write them: Bangla digits; a Bangla name list for BPL and Bangladesh players, teams and grounds, made from public sources; the model reads, the code checks, and the read-back is in English, for the user to confirm. Whether it is switched on is decided by a rule written first, on 20 made-up practice claims; the answers stay in English | Tests on made-up Bangla and Banglish claims; the rule's result in the journal |
| 111 | Reading text from a picture (OCR) | A stat card: many viral stats are pictures. A perception tool reads the text off the image (Tesseract with its English and Bengali models, or PaddleOCR, chosen by a rule written first); the text is shown back and the user confirms it before the review starts | Tests on ten made-up cards; a misread is caught at the confirmation |
| 112 | — | Practice claims: 40 that Claude collects from published fact-checks or makes up, never from CricClaims (the lock refuses copies), at least 10 from the IPL and 10 from the BPL, run with the real model; the precision rules and the line between Stands and Umpire's call fixed here, then frozen (D-098) | `results/claims_practice.csv`; every verdict read in the journal |
| 113 | Review day — **M3a** | Every verdict on the practice claims, explained in the journal | **M3a:** Stat Review in the terminal: a verdict decided by code, the fairer version, receipts |

---

### Phase 6 — The web API (Days 114–125)

**In simple words:** the API is the **waiter** between the website and the kitchen.

**Example conversation:**

```
website  →  POST /api/queries  {"text": "Kohli vs pace: cover drive or pull?"}
API      ←  {"job_id": "q_17"}
website  →  GET  /api/queries/q_17/events     (stays open)
API      ←  "N3 done" … "N8 done" … "Faith Check: 1 agent regenerated" … "done"
website  →  GET  /api/queries/q_17
API      ←  { the full checked report }
```

| Day | Learn | Build | Done when |
|---|---|---|---|
| 114 | Contract first: decide the shapes before the code | Pydantic request and response schemas. The response carries the answer's parts, not one string: the read-back, the test of a judgment, the report, what was withheld, what was missing, the receipts (`domain/answer.py`, D-093), and the run's plan and steps (D-097) | Visible on the `/docs` page |
| 115 | FastAPI basics: routes, path parameters, `TestClient`; the app factory; settings from `.env`; logging | `api/main.py`; `GET /api/health` | Test: health returns ok |
| 116 | `Depends` (dependency injection) and the composition root: wire ports to adapters in one place | `infrastructure/container.py`. Each question's run gets its own database cursors, one for N7a and one for the engines: queries side by side on one cursor swap rows (D-082) | Test: fakes swapped in for tests |
| 117 | — | `POST /api/queries` for text questions, synchronous first | Test with fakes |
| 118 | Background jobs: why slow work must not block a request | A job store; POST returns a job id; `GET /api/queries/{id}`; `POST /api/queries/{id}/reply` answers a question the system asked back, and the paused run resumes (Day 88) | Tests |
| 119 | Server-Sent Events: one-way live updates | `GET /api/queries/{id}/events` streams the plan, each specialist's tool calls, the checks, questions asked back and replans | Stream test |
| 120 | Saving data with SQLite and SQLModel | A reports table; a history endpoint | Tests |
| 121 | Uploading files safely | `POST /api/clips` with type and size limits | Tests: too big and wrong type rejected |
| 122 | — | `GET /api/players?q=koh` for autocomplete | Tests |
| 123 | Errors people can understand | One error format for 404, 422 and 500 | Tests |
| 124 | Security basics: CORS, limits, secrets | CORS for the dev site; `.env` never committed | Tests |
| 125 | Review day | Export `openapi.json`; try every endpoint by hand | Journal |

---

### Phase 6A — Automation (Days 126–133)

**In simple words:** the system looks after itself. New matches are loaded every day; every
change to the code or the prompts is tested automatically before it is used; every step of
every run is recorded; and the system can write checked briefs on its own, for questions you
saved (D-097).

**Example:** every morning the scheduler fetches yesterday's matches → they are checked and
loaded into a new snapshot → your watchlist runs ("workload flags of these five bowlers") → a
checked brief is waiting, naming its snapshot.

| Day | Learn | Build | Done when |
|---|---|---|---|
| 126 | Jobs that run on their own, safely: schedules, and why running twice must change nothing | A scheduler beside the API (APScheduler); each job resumable and idempotent; a job log | A job killed halfway runs again and adds nothing twice |
| 127 | — | Data refresh: new Cricsheet matches downloaded, validated (Day 37's checks) and loaded into a new snapshot with its checksum; the last good snapshot stays live if anything fails; old snapshots kept, so old receipts still re-check | Tests on a small fixture: a good file loads, a broken file is refused |
| 128 | Continuous integration | GitHub Actions on every push: ruff, the tests, the 8-lie harness and the practice set with fakes | A planted regression fails the build |
| 129 | — | The evaluation gate: a change to a prompt or a model is a release; it must not catch fewer lies, stop more correct findings or show an unchecked number; the last passing release can be restored | Tests: a worse release is refused |
| 130 | Tracing an agent | OpenTelemetry spans for every plan, specialist step, tool call and check (the GenAI conventions, still in development); kept locally | One question's trace read step by step |
| 131 | — | Monitoring: by day, withheld and regenerated answers, replans, questions asked back, tool errors, time and model calls; alerts on a sudden change, linked to traces | A planted fault raises an alert |
| 132 | — | Proactive briefs: a watchlist of saved questions runs after each refresh through the same agents and gate; the checked brief is saved, naming its snapshot and time | A brief after a refresh, checked like any answer |
| 133 | Review day — **M3b** | Every job in the journal: what it does, how it fails, and what stops it | **M3b:** the system refreshes, tests and watches itself |

---

### Phase 6B — The Dossier and the Match Report (Days 134–142)

**In simple words:** two more jobs, done on their own by the same agents, tools and checks.
**The Dossier** is an analyst for a team that has none: save a fixture, and a checked report on
every opposition player and the ground is ready before the match, rebuilt when new matches
arrive. **The Match Report** is a reporter: after each new match it writes a checked report, for
the BPL, the IPL, and the cricket the media skips. Both print a judgment only if it is backed
(C7), and a record only if Stat Review says it **Stands**, so neither can cherry-pick (D-098).

**Example:** you save "Rangpur Riders v Fortune Barishal, BPL, Mirpur, 10 January" → the
scheduler builds the dossier: each side's squad this season; for each opposition player, the
facts that stand out most, ranked by code; the agents choose up to three per player; every
judgment tested, and every fact moved through nearby cuts → a checked dossier, in the coach's
voice, waiting for you. When the match is in the data, the Match Report writes it up.

**Two honest limits** (L-094): fixtures are typed in by you (the data holds only matches already
played, and no fixture list is scraped); and a report comes when Cricsheet publishes the match,
not live.

| Day | Learn | Build | Done when |
|---|---|---|---|
| 134 | Watching your own claims | Claim watch: saved claims (from Stat Review, and every record a report prints) are reviewed again after each refresh; a changed verdict becomes a notice ("Overturned since [match]"); `POST /api/reviews` and `GET /api/reviews/{id}` | Tests: a planted new match flips a saved claim, and a notice is made |
| 135 | What makes a fact worth telling: surprise and sample size | The Dossier, part 1: fixtures saved (teams, ground, date, competition); each side's squad, this season's from its matches this season, or typed in at the start of a season (IPL auctions and BPL drafts change every side); for each player, candidate facts (by phase, against pace or spin, at the ground, recent form), from all their T20 matches or from this league only, as you choose, ranked by code by how far they differ from the player's own usual, over their standard error | Tests on a made-up squad: the surprising fact ranks first; a tiny sample never does |
| 136 | — | The Dossier, part 2: the agents choose up to three facts per player, and the matchups with your side's players when both are in the data; every judgment tested (C7); every fact moved through the Umpire's nearby cuts: an Umpire's call is printed with its warning or dropped, never as a plain fact | Tests: a fragile "weakness" is never printed as one |
| 137 | — | The Dossier, part 3: the ground (first-innings average, how often chasing wins, pace and spin wickets) and the coach's plan: suggestions in words, each pointing to the checked facts above, labelled "suggestion"; the page and a printable PDF; built when a fixture is saved and rebuilt after each refresh until match day, with what changed | A dossier for a BPL fixture and one for an IPL fixture, every number with its receipt |
| 138 | Automated journalism, and what goes wrong in it (AP's minor-league recaps; Thomson and Reiter, 2020) | The Match Report, part 1: story candidates found by code: the result and margin, top scores and figures, milestones, collapses (several wickets for few runs), big overs, partnerships, career bests; records through the rank tool | Tests on three real matches (one BPL, one IPL, one women's), every candidate checked by hand |
| 139 | — | The Match Report, part 2: the Orchestrator chooses the angle; the Writer writes for fans, every number in a slot; every record and every "first" goes through Stat Review, and only a record that Stands is printed (no "first left-hander to do it on a Tuesday"); for a saved fixture, a preview for fans from the dossier's research | Tests: an over-narrow record is refused; a report passes C1–C7 |
| 140 | — | The Match Report, part 3: written on its own after each refresh for the competitions you watch (the BPL and the IPL by default; then women's and associate cricket, your choice); a feed of reports (RSS); `GET /api/reports` | A planted new match gets its report, checked |
| 141 | A bot as a tipline (fact-checkers' tiplines: Kazemi et al., 2022) | The tipline: a Telegram bot; forward a stat or a stat card, get the verdict, the fairer version and a link to the receipts; a queue and a rate limit; the message is read as a claim, never obeyed | Tests with a fake bot API; a stat forwarded and answered |
| 142 | Review day — **M3c** | Every job of the three products in the journal: what starts it, what it checks, how it fails | **M3c:** the three products run on their own |

---

### Phase 7 — The website (Days 143–165)

**In simple words:** React builds pages from small reusable components, like LEGO bricks.
TypeScript tells you about mistakes before you run the page.

**Example component:**

```tsx
type Props = { kind: "M" | "D" | "P" };

// M = measured, D = descriptive, P = predictive
export function ProvenanceBadge({ kind }: Props) {
  return <span className="rounded-full border px-2 text-xs">{kind}</span>;
}
```

| Day | Learn | Build | Done when |
|---|---|---|---|
| 143 | JavaScript for Python people (let/const, functions, arrays, objects, async/await); TypeScript basics (types, unions, optional fields) | Vite + React + TypeScript + Tailwind + shadcn/ui + React Router + linter | The home page renders |
| 144 | React components and props | `ProvenanceBadge` and `ClaimLine`, the first real components | They render on the home page |
| 145 | `fetch` and promises; effects and loading states, and why TanStack Query exists; types generated from the API | `openapi-typescript` + `openapi-fetch` client; TanStack Query provider | The home page shows a spinner, then "ok" from the typed health check |
| 146 | — | Layout and pages: Ask, Review a stat, Live, Report, Dossiers, Reports, History, How it works | Navigation works |
| 147 | React state, events and lists; forms | Ask page part 1: the question and player autocomplete | Validation messages show |
| 148 | Uploads with progress | Ask page part 2: optional clip upload | The progress bar moves |
| 149 | — | Submit → job id → the Live page | It navigates with the id |
| 150 | EventSource (the browser side of SSE) | The Live page: the plan, each specialist's tool calls, the checks, questions asked back, regenerations and replans, as they happen | The timeline fills in live; a question asked back can be answered on the page |
| 151 | — | Report page part 1: findings per agent; claims with M/D/P badges, sample size, intervals. The what-if pictures, drawn only from the engine's summary and never computed in the browser: the sentence first; 100 simulated overs as dots, with the range (a quantile dotplot); the survival worm with its band; for a matchup, the two sides' simulated overs animated side by side (hypothetical outcome plots). Labelled "simulated"; shown only once Day 53's calibration passes, otherwise labelled "not calibrated". visx for the SVG, Motion for the animation; Day 165 is spare if this runs over (D-054) | A saved report renders |
| 152 | — | Report page part 2: withheld findings, and which check failed; an explanation shows its "not checked" label; a declined question shows what can be asked instead | "Why?" expands |
| 153 | — | The History page, and the Briefs page (Day 132) | The list opens a report |
| 154 | — | The Review page: paste a stat, or upload a stat card; the read-back to confirm; the verdict; the cut strip, one cell per nearby cut, each marked "holds" or "breaks" in words, not by colour alone; the fairer version; the receipts | A saved review renders; the strip has a text alternative |
| 155 | — | The Dossiers page: save a fixture; the dossier, a card per player, the ground, the plan labelled "suggestions"; download as PDF | A BPL fixture's dossier renders and prints |
| 156 | — | The Reports page: the feed of match reports with their receipts, every record's review one click away; claim-watch notices | A planted match's report renders |
| 157 | — | The How-it-works page: the v5 diagram, explained simply | It renders |
| 158 | — | Errors, empty states, skeletons while the LLM is slow | Each state can be seen |
| 159 | Testing components: Vitest + Testing Library | Tests for the badge, the form and the report | Green |
| 160 | Mocking | A Live-timeline test with a fake EventSource | Green |
| 161 | End-to-end tests with Playwright | Ask → report, against the backend in fake mode | Green |
| 162 | Accessibility and small screens | Labels, keyboard use, contrast, phone layout. The what-if pictures: a wicket is marked W, not by colour alone; each picture has a text alternative; each reads on a phone (D-054) | Checklist done |
| 163 | — | Polish; production build | `npm run build` works |
| 164 | Review day — **M4** | Give yourself a demo | **M4:** the website answers text questions |
| 165 | — | A spillover day for frontend learning | — |

---

### Phase 8 — The Video Analyst: perception as a tool (Days 166–176)

**In simple words:** the Video Analyst is one specialist among eight (D-097). When a question is
about a clip, the Orchestrator sends it the clip; it calls two tools, *classify the shot*
(CricShot's own shot-classification agent, handed over whole, D-072) and *measure the pose*, and
reports what they say, with how sure they are. A question without a clip never wakes it.

**Example:** "Is this a cover drive, and is his weight forward?" with a clip → the plan sends it
to the Video Analyst → `classify_shot(clip)` → "Pull, 0.92, ok; two experts asked, both agreed"
→ `measure_pose(clip)` → "weight transfer 0.31, on the back foot" → both are measured facts (M)
in the ledger → the Faith Check → the answer.

**When:** CricShot builds the agent in its own project. Until it is handed over, the stub tools
of Day 91 stand in, and nothing else waits.

**The handover (D-072).** CricShot hands over a frozen package, not one model file:

- the agent's code: a LangGraph subgraph that CricketMind adds as one node;
- the trained weights of every model in it, with checksums;
- `classes.json`;
- a model card for each model, and an **agent card**: which models, the confidence
  threshold, the vote weights, and the exact input, step by step;
- for the 20 parity clips: the batter track (every kept frame's number and crop box, the
  15 classifier frames marked), the crops, each model's probabilities and the agent's final
  answer.

Not TorchScript: it is deprecated in torch 2.13, and some video models (VideoMAE, the
pytorchvideo ones) may not convert. Weights plus model code, or `torch.export`, decided at
export time. The models, the vote weights and the threshold are fixed by CricShot on its
validation set before the handover; CricketMind changes none of them. Every node in the agent
is a plain function around a trained model: there is no language model in it.

**The contract.** *In:* the raw clip. Frame picking, the batter crop and the quality check
happen inside the agent, so CricketMind cannot get them subtly wrong; each model converts
frames to what its weights expect. *Out:* the shot label, its confidence, the top 3, a status
(`ok`, `low_confidence` or `cannot_classify`), which models were asked and what each said, the
frames that mattered, and **the batter track**: one entry for every frame the crop step kept
(not only the 15 the classifier used), each with its number in the raw clip, counted from 0
as OpenCV decodes it, *before* dedupe (the one numbering both projects share), and its crop
box in the original frame's pixels, with the 15 classifier frames marked. Pose runs on the
original frame inside each box, not on the resized 224 px crop. The agent card holds the
*rule* for picking frames; the actual picks are per clip, in this answer and in the parity
package. It runs unmodified on the Arc (XPU), CUDA and CPU.

| Day | Learn | Build | Done when |
|---|---|---|---|
| 166 | A contract between two projects | Import the agent package from CricShot, frozen: its weights into `models/` (git-ignored), their checksums in a committed manifest; its dependencies pinned beside CricketMind's, with the same LangGraph version | Checksums match; the agent card states the models, the threshold, the vote weights and the exact input; each model's weights licence is noted |
| 167 | — | The device helper: XPU → CUDA → CPU. The agent's memory and speed: a time limit for an unsure clip written down first, then one easy and one unsure clip timed on each machine | Runs unmodified on both machines, within the limit |
| 168 | A tool around a model | The `classify_shot` tool around the agent: the clip in, the answer in CricketMind's terms out (label, confidence, top 3, status, the models asked, the batter track). Refused: a label outside `classes.json`; a track whose numbers do not rise or whose boxes leave the frame. The stub stays for tests | Tests, including a malformed answer, an unknown label and a broken track |
| 169 | Parity tests: same input, same output | The tool on the 20 parity clips, against the package's own record | The same batter track, crops and answer; the probabilities exact on the machine that made the record, within the agent card's tolerance on the other |
| 170 | — | The Video Analyst for real: the statuses become facts (`ok`; `low_confidence`, said as such; `cannot_classify`, an honest answer), never a blind retry; end to end with a real clip, through the Faith Check | A clip question answered end to end; a text question still never calls it |
| 171 | Pose keypoints: 17 dots on the joints | The `measure_pose` tool over the agent's batter track: the original frames inside their boxes, the striker picked, missing joints handled; it reuses the agent's pose keypoints when its pose expert ran | Tests; one picture saved |
| 172 | Turning dots into measurements | Weight transfer, stride length, head over front knee, as measured facts (M) with their clip | Tests on hand-made keypoints |
| 173 | — | Posture validation on the CricShot10k test clips, resumable | All clips done |
| 174 | ROC-AUC, in simple words | AUC per measure; a measure stays only if AUC ≥ 0.75; the registry updated | Report written |
| 175 | Comparing two pose models fairly | The same validation with a transformer pose model (ViTPose); the rule written first (D-063) | `results/pose_models.csv`; E-041 |
| 176 | Review day — **M5** | The website shows the clip, the shot, how sure, which experts were asked, and the measured skeleton for the measures that passed the AUC gate; never any accuracy | **M5:** clip questions work end to end |

**Which frames is still part of the contract, now inside the agent.** Never assume "15
evenly spaced frames from the raw clip". On 2026-10-16, CricShot's pipeline was: read the clip
as RGB → drop repeated frames (some clips have copies inserted by frame-rate conversion) →
find the batter → crop, keeping only the camera shot with the most detections → only then take
evenly spaced frames from what is left. Get any step wrong and nothing crashes: the classifier
just sees inputs it never trained on, and answers worse. CricShot learned this the hard way:
the authors' own model, fed crops made a different way, lost more than half its accuracy. So
CricketMind never picks the classifier's frames itself: the agent does, and Day 169 checks
the frame numbers exactly, because a frame or two off can hide inside a pixel tolerance.
The one place CricketMind reads frames is pose, and it reads them by the agent's numbers:
from 0, as OpenCV decodes the raw clip, before dedupe. A reader that counted another way
would measure the body one frame off, and nothing would crash.

**No CricShot accuracy anywhere in CricketMind:** not in the paper, the website or the
slides. It belongs to the CricShot paper. CricketMind describes the agent's design (the
routing, the gate, the vote, the refusal) and shows a single clip's prediction, its
confidence and which experts were asked, never a measured accuracy.

---

### Phase 9 — Shots in history, optional (Days 177–184)

**In simple words:** Cricsheet knows what happened on each ball, but not which shot was played;
commentary text often says it. If you may use such text, a labeller reads the shot from it, and
the Count tool gains one more filter. Since Architecture v5 this is optional (D-097): shots are
one tool's business, and nothing else waits for it.

**Example:** *"Bumrah to Kohli, FOUR, drives through cover"* → **Cover Drive**.

**A go/no-go gate comes first.** If no commentary corpus you are allowed to use exists, or the
labels turn out too unreliable, you take the fallback on Day 184: the result is written down and
the plan goes on.

| Day | Learn | Build | Done when |
|---|---|---|---|
| 177 | Licences, and go/no-go decisions | Find a commentary corpus you may use, with match, over and ball keys; read the licence | GO or NO-GO in the journal. NO-GO → Day 184 |
| 178 | — | Keyword and synonym rules for the 15 shots; the rules labeller on the whole corpus | Tests; coverage in the journal |
| 179 | — | An LLM labeller for the lines the rules miss: 15 classes or "none", temperature 0; resumable | `FakeLLM` tests |
| 180 | Sampling fairly | A tiny labelling tool; a stratified sample of 500 lines; hand-label the first 250 | 250 saved |
| 181 | — | Hand-label 250 more | 500 saved |
| 182 | Cohen's kappa: agreement beyond luck | κ and per-class F1, for the rules and for the LLM | Decision: is κ ≥ 0.61? |
| 183 | — | Join labels to deliveries (careful with wides and no-balls); shot labels with confidence in the delivery table; the Count tool gains the shot filter; a spot-check | Join-rate report; tests |
| 184 | Review day — **M6** | The bridge report, positive or negative; or, after NO-GO, the fallback: a small hand-labelled evaluation set only | **M6** |

---

### Phase 9b — Does it generalise? A football case study (Days 185–191)

**In simple words:** the same claims, menu and Faith Check, used for a second sport. Only the
data, the engines, the words and three agent prompts are new. If the checks need no change,
the method is general, not a cricket trick (D-020).

**Example** (invented): *"Salah scores from {c1} of his shots inside the box this season"*
becomes *"…a conversion rate of 24% [D, 87 shots]"*, checked exactly like a cricket claim.

**Not included:** video (football data already records what every event was), the website,
and anything beyond about 10 measures. It is a case study, not a second product.

| Day | Learn | Build | Done when |
|---|---|---|---|
| 185 | What moves to a new sport, and what does not | Write the locked football exam first: 40 questions by you, its SHA-256 in `evidence.md`, unread by Claude until Day 190. Download open football event data (check its licence; pin a snapshot); choose about 10 measures | Exam locked; data and measures chosen |
| 186 | — | Football events into DuckDB, one row per event, resumable (`pipeline/`) | Test: running twice adds nothing |
| 187 | — | `FootballSubject`, football registry rows, renderer words and a football gazetteer for C6; the checks themselves unchanged | The start-up check passes; zero changed lines in the checks |
| 188 | — | Football engines: about 10 measures with filters, hand-checked; one prediction with an honest range | Tests on hand-computed fixtures |
| 189 | — | Three football agents (coach, scout, fan): prompt files and allowed claim types | The start-up check passes for all three |
| 190 | — | The 8-lie test on football findings, then the locked football exam, run once | `results/football.csv`; E-021 verified |
| 191 | Review day | What changed and what did not, counted in lines; the football results into the journal | The generality result written down |

---

### Phase 9c — A learned cricket model (Days 192–200)

**In simple words:** N9 is a careful statistician. The ball model is a student that reads
every ball ever bowled, 11.7 million of them, and learns to guess the next one, the way a
language model guesses the next word. Then the two sit the same exam: the newest season,
which neither has seen.

**Example:** the innings so far → "Kohli, 3 balls faced, powerplay, Bumrah to bowl" → the
model says: a dot 48%, a single 30%, a four 9%, out 4%, … → played forward 20,000 times →
"out within 6 balls: 17%". Swap Bumrah for Shami and play again: that is the what-if.

**The rule comes first** (D-064, written 2026-10-26, before any training): the ball model
becomes an engine only if, on the newest season, it beats N9 by more than luck, with
calibration no worse and ranges that hold. Otherwise it is a baseline, and the paper says so.
Either way it never states a number the Faith Check cannot ask again.

| Day | Learn | Build | Done when |
|---|---|---|---|
| 192 | What a transformer is: tokens, attention, guessing the next one | The balls as sequences: each innings a sentence, each ball a few tokens (the match state, the batter, the bowler, his place in the order, his balls faced, the outcome); split by season exactly as on Day 53, so no ball of the newest season is ever trained on; written to files, resumable | Test: a hand-made innings goes in and comes back the same; no newest-season ball in the training files |
| 193 | — | The model: a small decoder-only transformer in PyTorch, about ten million weights (the size fixed in D-064); on hand-made sequences that hide a known rule, it learns the rule | Test passes on the CPU; the device rule of Day 167 picks XPU, then CUDA, then CPU |
| 194 | Training without losing a night to a power cut | The training loop: a checkpoint every few minutes, picked up again after a cut; the loss logged. The training budget written down first; you run the long training, five seeds, one GPU user at a time (Section 3) | A run resumes from its last checkpoint; the training curves saved |
| 195 | Calibrating a neural network | Temperature scaling on a held-out validation season; on the newest season, the reliability plot and the Brier score beside N9's (Day 53) | `results/ball_model_calibration.csv` |
| 196 | Simulating with a learned model | Rollouts: the model plays the next k balls 20,000 times, ball by ball; out within k balls, and the what-if by swapping the bowler. The five seeds (a deep ensemble) give the range; if the 95% ranges do not hold about 95% of the time, Venn-Abers or conformal calibration is tried, and said | On the newest season: Brier score, calibration and how often the ranges hold, beside N9 T1 and T2 |
| 197 | Transformers for tables; mixing models (ensembles) | Day 54's ML baselines joined by two tabular transformers, TabPFN-2.5 (a 50,000-ball sample, its limit) and TabICL (up to 500,000), with the same inputs and the same split, and Day 54's trees given only what a question carries (D-067). Then three mixes of N9 with those question-only trees (D-069): the two chances averaged; stacking, a logistic regression on the two chances, its weights learned on the validation year from models fitted on the years before it; and boosted trees that start from N9's chance and learn only a correction (LightGBM, which can start from a given score), whose range is N9's Beta curve moved by the correction. All pre-registered before the run, all reported, none picked after: one table of every model against N9 and the ball model | `results/learned_models.csv`; E-036, E-047 |
| 198 | Player vectors: who plays like whom? | The ball model's batter and bowler vectors: nearest neighbours, checked by eye (Kohli's should be top-order batters); "batters like him" by vector against Day 50's batting place (D-059), by the same rule | Neighbour lists in the journal; the trial's result; E-043 |
| 199 | Making a learned model checkable | If the rule says it stays: the ball model behind the engine port, with receipts (its weights' SHA-256 as its version, inference on the CPU, seeded rollouts), so the Faith Check and the receipt checker can ask it again. If not, it stays a reported baseline | Tests: the receipt checker confirms its answers, or the decision is recorded |
| 200 | Review day — **M6b** | The learned-model report: which models stayed, which are baselines, and why | **M6b:** every learned model judged by the same test; E-035 |

---

### Phase 10 — Evaluation for the thesis (Days 201–244)

**In simple words:** an exam for your system. Each experiment asks one question and has a
pass rule written down *before* you run it. The final numbers come from the locked exam
written on Day 15, run once; Stat Review's from CricClaims, run once on Day 230. They are compared with four baselines (the fourth is Version 4's
fixed workflow), three AI checkers and three
models, tested on someone else's questions (CricBench), and rated by people.

| Day | Learn | Build | Done when |
|---|---|---|---|
| 201 | Designing experiments | The evaluation plan: question, method, pass rule for each, including the baselines (and Day 54's ML baseline for N9, D-062), the ablation, the AI checkers, the three models, CricBench, the human study, Stat Review on CricClaims, the match reports and the dossiers. Every result gets a confidence range, every comparison a significance test, and anything random is run several times | Written |
| 202 | — | Fabrication containment F1–F8: v2 mode, v3-design mode (no C7), the full gate, and the full gate with each check turned off in turn (ablation). The lies are injected into real findings: the model types no number (D-088), so F1, F2a and F7 cannot come from it, and the paper says so (L-085) | Catch-rate table; which lies get through with each check off; E-016 verified |
| 203 | Can an AI check an AI? | AI checker 1, an AI judge: the language model reads a finding and the facts and says pass or fail, on the same 8-lie test | Its catch rate per lie type |
| 204 | — | AI checker 2, Chain-of-Verification: the model writes its own check questions and answers them | Its catch rate per lie type |
| 205 | — | AI checker 3, a small hallucination detector: an open model made for this (LettuceDetect, MiniCheck or HHEM-2.1) reads each finding beside its facts, on the same 8-lie test | Its catch rate per lie type; time per finding |
| 206 | Words or meaning? | The Faith Check's word lists (C3's warnings, C4's hedges and band words, C6's names, C7's tone words) against small transformers that judge meaning: a DeBERTa-v3 model trained for NLI, for hedges, certainty and tone; GLiNER for names. A paraphrase set first: each of the 8 lies and each correct finding rewritten five ways, labelled before running, never taken from a locked exam. Both judge every version; the rule of D-065 decides | Lies missed and honest findings wrongly stopped, per check, for each; `results/wording_models.csv`; L-019 measured; E-044 |
| 207 | — | Compare the four gates (Faith Check, AI judge, Chain-of-Verification, the hallucination detector): lies caught, correct findings wrongly stopped, time and cost | `results/ai_checkers.csv`; E-017 verified |
| 208 | — | False rejections: how often correct findings are wrongly stopped | Rate and examples |
| 209 | — | The cost of containment: vary how often agents lie | Plot |
| 210 | Writing good test questions | Routing set: the first 50 labelled questions | Saved |
| 211 | — | Routing set: 50 more, then check the labels | 100 questions |
| 212 | — | Keyword router vs LLM router, 3 runs each | Accuracy and stability |
| 213 | A small model, trained for one job | A small fine-tuned router (SetFit, a sentence transformer) trained on half the routing set; it and the keyword and LLM routers of Day 212 are scored on the other half, 3 runs each | Accuracy, stability and time per question; E-038 |
| 214 | Is autonomy worth it? | Version 5 against Version 4's fixed workflow (the same model, tools and gate; the plan made by rules), on the routing and practice sets: questions answered, declined and wrong; numbers withheld; time and model calls. The rule written first (D-097) | `results/autonomy_practice.csv`; E-056 |
| 215 | — | Planning and tool use: the right specialists and tools, unneeded calls, replans, questions asked back, shot-classifier calls on text questions; ablations: no replanning, no reviewer, no asking back, no shared ledger | `results/autonomy_ablation.csv`; E-057 |
| 216 | — | Automation under planted faults: a broken data file refused, a planted regression stopped by the evaluation gate, a killed run resumed; each question's cost against its budgets; and the products: a planted match flips a saved claim and makes a notice, a saved fixture gets its dossier, a new match its report | `results/automation_faults.csv`; E-058, E-064 |
| 217 | Fair baselines for fact-checking | Stat Review's baselines, built: S1, the same local model judges a claim alone, with no data; S2, a text-to-SQL agent in the style of CEDAR and Thucy, in which the model writes SQL on the same DuckDB and decides the verdict itself; S3, Stat Review without the nearby cuts (right or wrong only). The rule written first (D-098) | Each runs on the practice claims, resumable |
| 218 | — | All four on the practice claims: verdicts against the labels, by competition (IPL, BPL, other); the worst error counted on its own (Stands given to a false or cherry-picked claim); the line between Stands and Umpire's call never changed after today | `results/claims_practice_baselines.csv` |
| 219 | Practice before the exam | Practice set: 40 questions across the five kinds, each written 5 different ways, plus 30 outside the plan's lists and 30 rules questions from SportQA, labelled before running; run it and list every gap and wrong answer | `results/coverage_practice.csv` (never reported as a final result) |
| 220 | — | Fill the gaps the practice set found (each new measure: a registry row, an engine function, a hand-checked test); run the practice set again | Fewer gaps; every change in the journal |
| 221 | Small models for reading a question | N3's reading by the LLM against small models: GLiNER finds the names and grounds, Qwen3-Embedding matches them to the register, SetFit sorts the kind of question; on the practice set of Day 219, never the locked exam | `results/n3_small_models.csv`; E-039 |
| 222 | Letting the computer write the prompts | DSPy (its GEPA optimizer) tunes the agents' prompts on the practice set; against the hand-written prompts: lies before the gate, honest declines, cost. Whichever wins on the practice set is used in the final exam, decided today, before it is opened; prompts tuned for one model are tuned again for each model (L-056) | `results/dspy_prompts.csv`; E-040 |
| 223 | Testing once, honestly | The final exam: open the locked set from Day 15, check its checksum, run it once. How many were proved, explained or declined; every wrong answer; the same checked facts for every wording? | `results/coverage_final.csv`; E-013 verified |
| 224 | What a baseline is, and why it must be fair | Baseline 1, plain AI: the same local model, with no data and no checks, answers the locked set; every answer saved, resumable. If you can, a large online model as well | All answers saved |
| 225 | — | Baseline 2, AI with facts but no checks: the same model gets the engine's facts and writes its answer freely, numbers and all, with no slots and no Faith Check (CricketMind's own agents cannot type a number, D-088, so switching the gate off alone would not show what the gate and the slots prevent); it answers the locked set. Baseline 3, agentic RAG: the same local model writes SQL on the same DuckDB, grades what comes back, rewrites and tries again (at most three rounds, LangGraph's agentic RAG pattern), with no Faith Check; it answers the locked set too (D-055). Baseline 4, Version 4's fixed workflow (the same tools, model and gate; the plan made by rules, D-097), answers it as well | All answers saved |
| 226 | — | Score all five systems: check every number each one states against the engine; count wrong numbers, unchecked numbers and honest declines | `results/baselines.csv`; E-014 verified |
| 227 | One method, many models | Three models, part 1: a second local model and one online model (key in `.env`, a spending limit, version and date recorded); the 8-lie test before the gate with each: in its findings, the lies a model can make in words (F2b, F3 to F6, F8); in free answers as in Baseline 2, the number lies too (F1, F2a, F7), which slots rule out (D-088) | How often each model lies before checking, in words and in numbers |
| 228 | — | Three models, part 2: the locked exam with each model; does every number stay checked whatever the model? | `results/three_models.csv`; E-018 verified |
| 229 | — | The 20 tricky questions in the locked exam (false premises, trick attempts): premises corrected, tricks resisted | `results/tricky.csv`; E-019 verified |
| 230 | Testing once, honestly, again | CricClaims, run once: open the locked set, check its checksum, review every claim. Accuracy and F1 per verdict, by competition; the worst error; cherry-picks caught (Part B); honest Can't reviews (Part C); your friends' agreement (κ); disagreements caused by data coverage (Statsguru against Cricsheet) counted apart; the Bangla claims apart | `results/claims_final.csv`; E-059 to E-061 |
| 231 | — | The three baselines on CricClaims, run once; one table: four systems, every verdict, the worst errors | `results/claims_baselines.csv`; E-059 verified |
| 232 | Testing on someone else's questions | CricBench, part 1: load its released English questions (check the licence and their Cricsheet snapshot) and sort each into the five kinds. If it is still unreleased, the paper says so (L-016) and these three days are buffer | Questions loaded, or the gap recorded |
| 233 | — | CricBench, part 2: CricketMind answers every question, resumable | All answers saved |
| 234 | — | CricBench, part 3: compare with their correct answers, beside their published model results | `results/cricbench.csv`; E-020 verified |
| 235 | Counting the errors in generated text (Thomson and Reiter, 2020) | Match reports for the evaluation: 30 matches from the newest season, never seen in practice (10 BPL, 10 IPL, 10 women's or associate); reports by CricketMind, by the same model given the scorecard alone, and by the model given the facts with no checks; shuffled and blinded | 90 reports saved, blinded |
| 236 | — | Two annotators (your friends) mark every error in each report: a number, a name, a word, a record that is not one; errors per report for each system | `results/report_errors.csv`; E-063 |
| 237 | Designing a fair human study | 20 questions from the locked set; the three systems' answers shown blind and in random order; raters score trust and usefulness. Also 10 dossiers for real past BPL and IPL fixtures, each built only from the matches before it: CricketMind's beside the same model's from the same facts with no checks, rated blind the same way (E-062); a consent form; the ethics approval asked for on Day 14 in hand. Optional, decided here: also compare the sentence alone with the sentence plus the dotplot (Kay et al. 2016; "In Dice We Trust", CHI 2024). If not, every system's answers are shown with the same display, so a picture cannot sway the trust ratings (D-054) | Study pack ready |
| 238 | — | Run the study with at least 10 raters (cricket fans, players or coaches); save every rating as it comes in | All ratings saved |
| 239 | Comparing ratings fairly | Mean rating per system, for the answers and for the dossiers; agreement between raters; a significance test | `results/human_study.csv`, `results/dossier_study.csv`; E-015 verified; E-062 |
| 240 | — | Engine validation: calibration plots and spot checks | Figures |
| 241 | — | Measured cost vs the formula, across scenarios | Table |
| 242 | — | All figures and tables in one style | `docs/results/` |
| 243 | Honest limits | Threats to validity; what not to claim | Written |
| 244 | Review day — **M7** | Journal | **M7:** thesis results ready |

---

### Phase 11 — Ship it (Days 245–252)

**In simple words:** a Docker container is a shipping box for software. Everything the app
needs goes inside, so it runs the same on any computer.

| Day | Learn | Build | Done when |
|---|---|---|---|
| 245 | Containers, simply; install Docker Desktop | Dockerfiles for the backend and the frontend | Both images build |
| 246 | — | `docker-compose.yml`; Ollama stays on the host | One command starts everything |
| 247 | — | Production settings; smoke test from a clean start | It works |
| 248 | Writing for other people | README (a 10-step setup), architecture notes, decision records | A friend can run it |
| 249 | — | The demo script: a text question, a clip question, the Faith Check catching a planted lie, a viral IPL stat reviewed, a BPL dossier and a match report | Rehearsed |
| 250 | — | Record the demo video | Saved |
| 251 | — | Final checklist; tag v1.0 | **M8:** shipped |
| 252 | — | Buffer | — |

---

### Phase 12 — Write the paper (Days 253–269)

**In simple words:** by now the paper's pieces already exist — decisions, numbers, evidence,
limitations, references and rough drafts. This phase assembles them and polishes. The
introduction and abstract are written last, once you know exactly what you found.

| Day | Learn | Build | Done when |
|---|---|---|---|
| 253 | How papers in your target venue are written | Confirm the journal chosen on Day 14 and get its template; read 3 recent papers from it; set word budgets in `outline.md` | Template and budgets set |
| 254 | — | Final check of figures and tables (all rebuilt by script); `evidence.md` and `numbers.md` complete | Every planned claim is verified or dropped |
| 255 | Writing a method section | Method part 1: provenance classes, the claim contract, the registry; the six design rules written as short propositions with proofs | Draft done |
| 256 | — | Method part 2: Faith Check C1–C7, the engines and their uncertainty, the evidence pipeline, perception (no accuracy) | Draft done |
| 257 | — | Method part 3: Stat Review (the claim form, the verdict, the nearby cuts, the fairer version), franchise names, Bangla claims, and the two products; how CricClaims was built | Draft done |
| 258 | — | Implementation: clean architecture, the API, the website | Draft done |
| 259 | — | Evaluation setup: questions, data, metrics, pass rules | Draft done |
| 260 | Writing results: say what you measured, not what you hoped | Results part 1: containment, false rejections, cost of containment | Draft done |
| 261 | — | Results part 2: calibration, posture, bridge, routing, cost bounds; discussion | Draft done |
| 262 | — | Results part 3: Stat Review on CricClaims against its baselines, by competition; the match reports' errors; the dossier ratings; the products under planted faults | Draft done |
| 263 | Positioning against related work | Related work from `related_work.md` | Draft done |
| 264 | — | Introduction and abstract (written last, on purpose) | Draft done |
| 265 | — | Limitations (from `limitations.md`), data licences and ethics, conclusion | Full draft done |
| 266 | Be the paper's Faith Check | Check every number against `numbers.md` and every claim against `evidence.md`; no classifier accuracy anywhere | Zero unsupported numbers or claims |
| 267 | — | Revise after your supervisor's feedback | Feedback addressed |
| 268 | — | Polish: language, references, formatting, page limit | Fits the template |
| 269 | — | Final read-through; a submission-ready PDF; tag the commit | **M9:** the paper is ready |

---

## 12. When you get stuck

1. **The 30-minute rule.** Stuck for 30 minutes? Stop and write the problem down.
2. **Make it small.** Reproduce the error in a 10-line scratch file, outside the project.
3. **Read the error from the bottom up.** The last line says what went wrong; the lines above
   say where.
4. **Ask with everything attached:** the error, the smallest code that shows it, and what you
   already tried.
5. **A slow day is still a day.** If a step takes two sessions, that is what the spillover
   and buffer days are for.

Working with Claude: at the start of a day, say *"start Day N"*. Claude explains the idea
simply, then builds the day one small piece at a time, explaining every line. Read each
piece, ask until you could explain it to a friend, then say "next". Commit once the "Done
when" check passes.

---

## 13. Glossary

| Word | Meaning, simply |
|---|---|
| **Ablation** | Turning one part off at a time, to prove each part is needed. |
| **Agent** | A part of the system that writes for one audience (coaches, fans…). It may only quote checked facts. |
| **API / endpoint** | A door into the backend. `POST /api/queries` is one door. |
| **Adapter** | Code that implements a port using a real tool (DuckDB, Ollama). |
| **AUC** | How well a number separates two groups. 0.5 is a coin flip; 1.0 is perfect. |
| **Baseline** | A simpler system answering the same questions, so the paper can show what is gained. |
| **Beta distribution** | A curve of how believable each possible rate is, given what you have seen. |
| **Bootstrap** | Replaying your data many times by random picking, to see how much a result could change. |
| **Brier score** | A score for probability forecasts. Lower is better. |
| **Calibration** | When the system says 70%, it happens about 70% of the time. |
| **Claim** | One fact as data: what, about whom, the value, and how sure. |
| **Claim watch** | Saved stats reviewed again after every refresh; a changed verdict becomes a notice. |
| **Cohen's kappa (κ)** | How much two labellers agree beyond what luck would give. |
| **Component** | A reusable piece of a web page. |
| **Coverage** | How many questions were answered with checked facts, explained, or honestly declined. |
| **CricClaims** | The locked set of real cricket stats, collected by friends, that Stat Review is tested on once. |
| **Dependency injection** | Handing a function the tools it needs, instead of letting it build them, so tests can hand it fakes. |
| **Dossier** | A checked report on an opposition's players and the ground, made before a fixture. |
| **Explainer** | The node that answers rules questions in words only, labelled "not checked against data". |
| **Evidence map** | `thesis/evidence.md`: every claim the paper makes, and the file that proves it. |
| **Fake** | A pretend version of a tool, used in tests. |
| **Fairer version** | The strongest form of a stat that still Stands, offered when a stat was cherry-picked. |
| **False premise** | A question that assumes something untrue ("Why is Kohli bad against spin?"). CricketMind checks the assumption and corrects it. |
| **Fan-out** | Running several nodes or agents at the same time. |
| **Franchise lineage** | Which team names are one franchise, and when: the BPL has used 34 names in 12 seasons. |
| **Gazetteer** | A list of known names: players, shots, venues. |
| **Ledger** | A file that gains one row per experiment run, written automatically, so no result is ever typed by hand. |
| **Locked exam** | Test questions written early, fingerprinted with a checksum, and run once at the end, so nobody can tune the system to them. |
| **Match Report** | A checked report of a match, written on its own once the data has it. |
| **Monte Carlo** | Answering a question by simulating it many times with random numbers. |
| **Nearby cut** | The same stat with its dates or filters moved a little. If its point breaks there, it was cherry-picked. |
| **Orphan number** | A number in a sentence that did not come from a checked claim. |
| **Port** | A promise about what a tool can do, written without naming the tool. |
| **Provenance** | Where a number came from: measured (M), descriptive (D) or predictive (P). |
| **Receipt** | What travels with every number: the data snapshot's checksum, the exact engine query and the engine's version, so anyone can re-check it. |
| **Registry** | The list of claim types the system allows, and which engine backs each one. |
| **Robustness** | The share of nearby cuts in which a stat's point still holds. |
| **Shrinkage** | Pulling a small sample's result toward the average, so 1 out in 2 balls is not read as a 50% risk. |
| **SSE (Server-Sent Events)** | The server pushing live updates to the browser over one open connection. |
| **Stat Review** | CricketMind's third umpire for stats: a claim in, a verdict decided by code out. |
| **State (LangGraph)** | The shared notebook that every node reads and writes. |
| **Stub** | A placeholder that returns a fixed answer until the real part is built. |
| **Tipline** | A chat bot people forward stats to, like the ones fact-checkers run on WhatsApp. |
| **Tone word** | A word that judges ("strong", "struggles"). It hides a comparison, so C7 asks for a checked one. |
| **Umpire (the)** | The code that decides a claim's verdict and moves its cut. |
| **Verdict** | Stands, Overturned, Umpire's call or Can't review: decided by code, never by the model. |
