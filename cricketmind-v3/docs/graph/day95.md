# The newsroom on Day 95

Drawn from the code by `backend/scripts/draw_graph.py`; dotted arrows are branches.

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	read(read)
	ask_back(ask_back)
	plan(plan)
	schedule(schedule)
	specialist(specialist)
	gate(gate)
	reviewer(reviewer)
	write(write)
	answer(answer)
	__end__([<p>__end__</p>]):::last
	__start__ --> read;
	ask_back -.-> answer;
	ask_back -.-> plan;
	ask_back -.-> read;
	gate --> schedule;
	plan --> schedule;
	read --> ask_back;
	reviewer -.-> plan;
	reviewer -.-> write;
	schedule -.-> plan;
	schedule -.-> reviewer;
	schedule -.-> specialist;
	specialist --> gate;
	write --> answer;
	answer --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```
