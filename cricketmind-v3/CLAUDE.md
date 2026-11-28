# CricketMind v3: rules for this chat

The user is a CSE student at MIST, Bangladesh. CricketMind v3 is their thesis
project, built from scratch. They learn by building the real project and want to
understand every piece of its code. The plan is `docs/BUILD_PLAN.md`; work one day at
a time: understand, learn, build, test, repeat.

## Where things live

- This folder is a git worktree on the `cricketmind-v3` branch:
  `D:\Cricket\cricketmind-v3-work\cricketmind-v3`.
- Only files inside `cricketmind-v3/` change here. The worktree root also holds a
  copy of CricShot's files: never edit them.
- Commit from the worktree root, path-limited:
  `cd /d/Cricket/cricketmind-v3-work && git add cricketmind-v3 && git commit -m "day N: ..."`.
  Never `git add -A`. Never switch branches.
- CricShot (the classifier) lives in `D:\Cricket\cricshot-improve` on `langGraph`, in a
  different chat. Never touch it from here. v3 never imports from CricShot's
  repository; the only bridge is the frozen agent package handed over on Day 166 (D-072; it was Day 112 before v5, D-097, and Day 138 before the products, D-098).
- `cricketmind/` (no suffix) is the old v2 prototype: reference only, never edit.

## How to work with this user

- Explain in very simple language, short, with an example. They are a beginner.
- Claude writes the project code, one small piece at a time, and explains every line
  in simple words before it runs. The user reads, asks, then says "next".
- No practice exercises: each concept is taught on the real code the first time it is
  needed (the user's choice, 2026-10-16; the plan was rewritten to 165 days to match, then
  extended to 173 on 2026-10-17 so every question gets an honest answer, to 183 on
  2026-10-19 for a journal-grade evaluation, to 202 the same day for a Q1 attempt, and to
  218 on 2026-10-26 to try learned models wherever they can be tested fairly, and to 233 on
  2026-11-27 for Architecture v5: autonomous agents, shot classification as one tool, and
  automation, D-097, and to 269 the same day for three products people need, usable for the
  BPL and the IPL: Stat Review, the Dossier and the Match Report, D-098).
  `learning/` keeps Days 2-4 as they are; nothing new goes there.
- The user runs commits, installs, long runs and downloads; Claude gives the commands.
  Claude may write project files, run tests and do quick read-only checks.
- After every finished step, hand over a commit command. No `Co-Authored-By` or any
  attribution line in commits.
- Do every plan step. Never suggest skipping or deferring one to save effort.
- Power cuts happen (load shedding): anything long must be resumable.

## Code style

- Plain, readable Python: loops and if/else, not comprehensions or clever one-liners.
- Comments very short and human. Long explanations go in chat, not in the code.
- GPU code runs unchanged on Intel Arc (XPU), then CUDA, then CPU.

## Thesis tracking (every step)

- Before each commit command, Claude writes the `notes/journal.md` entry and any new
  rows for `thesis/decisions.md`, `numbers.md`, `evidence.md`, `limitations.md` into
  the files. The user reads them before committing.
- No number in the paper without a row in `numbers.md`; no claim without a row in
  `evidence.md`. Synthetic results are labelled synthetic.
- The CricShot classifier's accuracy never appears in the v3 paper, website or slides.
  It belongs to the separate CricShot paper.
- The paper must cite the ICCIT (v2) paper and clearly extend it.
- The locked sets in `thesis/exam/` and `thesis/claims/` are written by the user or their
  friends and never read, opened or summarised by Claude before the day they are run: the
  final exam (written Day 15, run Day 223), the football exam (written Day 185, run Day 190)
  and CricClaims, Stat Review's set of real claims (collected by friends from Day 80, run
  Day 230). Final numbers come only from them.
