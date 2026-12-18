# Design

## The thesis

Most LLM evaluation grades the final text. For an agent whose job is calling
tools, that is the wrong unit.

What actually breaks in production is not phrasing. It is that a reworded
system prompt makes the model reach for `propose_create` where it used to
reach for `propose_update`; that a new tool description pulls traffic away
from an older tool; that a model upgrade makes an agent skip the lookup step
it used to perform. None of that shows up in a string comparison of the
answer, and all of it is visible in the **trajectory** — the sequence of tool
calls and their arguments.

Grading the trajectory has a second, larger consequence: most of it is
*mechanical*. Comparing two values is free, reproducible, and cannot
hallucinate. Once trajectory grading carries the weight, a judge model is
needed for one narrow job — the final sentence — and its blast radius shrinks
to something you can reason about.

That is the design in one paragraph. Everything below follows from it.

## Shape

```
suite.yaml ──► Suite ──┐
                       ├──► Runner ──► Trace ──► tier 0  policy      (free)
agent (module:Class) ──┤       │                 tier 1  trajectory  (free)
                       │       │                 tier 2  rubric      (judge)
Provider ──────────────┘       │                         │
  mock / replay / anthropic    │                         ▼
         │                     └──────────────────► RunResult
         ▼                                                │
   ResponseCache (sqlite)                                 ▼
                                      Baseline ──► Gate ──► exit 0 | 1
```

Four seams, each chosen so one concern can change without disturbing another.

**`Provider`** — one method, `complete(request) -> response`. Every model call
in the system goes through it. This is what lets the identical agent run
against a scripted mock in CI, a recorded cassette for reproducibility, and
the live API when recording, with no branching in the agent.

**`Agent`** — `tools` and `run(prompt, context, provider, sample)`. The
harness injects the provider and nothing else, so it exercises *your* agent
loop: your retry policy, your tool dispatch, your prompt assembly. A framework
that re-implements the loop internally tests itself.

**`Check`** — every assertion result, whatever tier produced it, is the same
record: tier, kind, label, ok, detail. The reporter does not care where a
check came from, and adding an assertion type requires no reporting changes.

**`Baseline`** — a committed JSON file of per-case statuses. A claim about how
the agent behaves, reviewed alongside the code that changes it.

## Decisions

### Tiering, and running tiers conditionally

Tier 0 is policy: invariants that hold regardless of what was asked
(`never_calls: [apply_change]`). Tier 1 is the trajectory. Tier 2 is a rubric
graded by a model, and only ever against the final text.

Tier 2 runs only if 0 and 1 passed. If the agent called the forbidden tool,
spending three judge calls to discover the prose was pleasant is money for
nothing — and worse, it buries the real failure under a second one. In the
worked example, six of seven cases never reach tier 2.

*Alternative considered:* grade everything with a judge, feeding it the whole
trace. Simpler to write and far more flexible. Rejected because it makes every
assertion cost money, non-deterministic, and unexplainable — "the judge said
no" is not a bug report. A deterministic check tells you `fields.status:
expected 'done', got 'in_progress'`.

*What would change my mind:* a domain where the correct trajectory is not
enumerable — open-ended research agents, say, where any of twenty tool
sequences is fine. There, trajectory assertions become noise and the judge
earns its cost. The tier split still helps; the ratio inverts.

### Trajectory alignment

Agents that do the right thing rarely do exactly the written-down thing. They
search twice, or read a record before updating it. So a suite declares which
calls must appear and how strictly order matters:

- **`strict`** — positional. `actual[i]` must satisfy `expected[i]`.
- **`subsequence`** (default) — expected calls appear in order, other calls may
  interleave.
- **`any`** — order irrelevant; each expectation needs its own distinct call.

`subsequence` is matched greedily against the earliest candidate. That is
provably optimal for subsequence recognition: if any valid embedding exists,
the earliest-match embedding does too, by an exchange argument on the first
differing position.

`any` cannot use greedy. A permissive expectation will eat the one call a
stricter expectation needed — expecting `[A(*), A(x=1)]` against
`[A(x=1), A(x=9)]`, greedy assigns `A(*)` to the first and then fails, though
a valid assignment exists. So `any` runs a real maximum bipartite matching
(Kuhn's algorithm, augmenting paths). Suites hold tens of calls, so the O(V·E)
simplicity is worth more than the asymptotics. There is a test named for
exactly this case.

One detail that matters more than it looks: when an expectation fails under
`strict` or `subsequence`, the diagnosis re-runs it under `any`. If it matches
there, the message says *"called, but out of the expected order"* instead of
*"never called"*. Those are different bugs, and the wrong message costs the
reader ten minutes.

### Non-determinism: sampling, and flaky as a verdict

Each case runs *k* times. A case where samples disagree is reported as
`flaky`, never rounded to the majority, and never counted as a pass.

This is the single most important behaviour in the harness. A case that passes
two runs in three is not "mostly working" — it is a case whose behaviour
changed, with the change hidden behind a coin flip. Rounding it to pass is how
these regressions reach production. In the worked example, a single-sample run
calls the third regression green.

The gate treats `pass → flaky` as a regression, and `flaky → flakier` as one
too, subject to `--flake-tolerance`.

*Alternative considered:* a statistical test on the pass-rate distribution
instead of a rank comparison. More principled, and at three samples it has no
power whatsoever — you would need twenty-odd runs per case for a usable
confidence interval, and nobody is paying for that on every pull request. The
rank comparison is coarse and honest. With a budget for 30+ samples a Wilson
interval on the pass rate would be strictly better, and the `pass_rate` field
is already recorded for it.

### The ratchet

The gate's rule: **no case may go from passing to not passing, whatever the
average does.**

Gating on an aggregate is the common mistake. "Accuracy went from 0.86 to
0.88, ship it" hides three newly-broken cases behind five newly-fixed ones —
and the three that broke are usually the ones someone added because they
mattered. There is a test that encodes precisely this: three fixes, one break,
a *rising* score, and a failed gate.

The aggregate survives only as a secondary guard, for shifts no single case
explains, such as a weight change. It is computed over the cases the two runs
have in common. That subtlety is load-bearing: computed over everything,
deliberately adding a red case under `--allow-new-failures` would drag the
average down and fail the gate anyway, making the flag useless. (It did,
until a test caught it.)

A run that could not finish never passes the gate. Degraded (judge
unreachable) and budget-exceeded both fail by default, because a partial
result read as a pass is the worst available outcome.

### The judge

Scope is the design. The judge sees one rubric and one final response. It
never sees the trajectory, because the trajectory has already been settled
deterministically, and it is never asked a question with a mechanical answer.

- **It votes.** `samples` independent calls; the rubric passes only if the pass
  fraction clears `threshold`. One sample at temperature 0 still disagrees
  with itself across model versions; 2-of-3 removes most of that for three
  cheap calls.
- **The threshold is an exact fraction, not a rounded one.** At three samples
  `0.67` demands unanimity, because 0.67 > 2/3. This is documented and tested
  rather than fudged — a rubric you believed was a majority vote quietly
  becoming unanimous is worse than an awkward number. (My own example suite
  had this wrong, with a comment claiming "2 of 3". A test caught it.)
- **It fails open, loudly.** If the provider is unreachable or returns
  something that is not a verdict, the rubric is *skipped*, the run is marked
  degraded, and the gate refuses it. It is never silently passed and never
  counted as a regression: an outage is an absence of evidence.
- **It is itself checkable.** `tracebench calibrate` replays human-labelled
  examples and reports agreement, failing below `gold_min_agreement`. Judge
  drift across model versions is otherwise invisible, and a drifted judge
  silently re-grades your whole history.

Verdict parsing is tolerant about packaging — code fences, a sentence before
the JSON, `"passed"` for `"pass"` — and strict about substance. An
unrecognised verdict raises rather than defaulting, and a raise becomes a
skipped rubric rather than a guess.

*Alternative considered:* a logprob-based or embedding-similarity check
instead of a judge model. Cheaper and fully deterministic. Rejected because
the rubrics that matter here are propositional — "must not imply the change is
already saved" — and similarity to a reference answer does not express that.

### Caching, and a bug worth keeping

The cache is content-addressed in SQLite, keyed on model, system prompt,
messages, tool schemas, temperature, sample index — and the provider's own
`fingerprint`.

Tool schemas are in the key because editing a tool description changes model
behaviour; a cache keyed only on the prompt would serve a stale answer and
hide the very regression the harness exists to catch.

The provider fingerprint is in the key because of a bug this project actually
had. Two mock scripts — the baseline and a deliberately broken one — produce
byte-identical requests. With the key as originally written, the broken run
was served the baseline's cached answers and **the gate reported green**. The
cache was masking exactly the class of regression it claims it cannot mask.
A mock's fingerprint is now a hash of its rules, a cassette's is a hash of its
keys, a live provider's is its model id. The regression test is named after
the failure.

Two jobs, and the second matters more: cost, and reproducibility. With a warm
cache a run is deterministic, so a failure can be examined at leisure instead
of chased.

### Fixtures from production

The best eval cases are real traffic, and real traffic is the most dangerous
thing to commit. So `tracebench record` scrubs at the point of *capture*, not at
commit: a secret that reaches the disk has already leaked — it is in the file,
the editor's undo history, and probably a backup.

Redaction is conservative by construction. Card numbers are Luhn-checked
before being called card numbers, so an order id made of digits survives.
Over-redaction destroys the fixture it was meant to protect. Every
substitution is counted and reported, because "nothing was redacted" and "the
redactor did not run" must be distinguishable.

`tracebench promote` turns recorded traces into case skeletons with the observed
trajectory as the expectation — a starting point to edit, explicitly marked
for review, not a finished case. Promoting a trace unreviewed would enshrine
whatever the agent happened to do that day.

### Concurrency

The runner fans out over (case, sample) pairs with a thread pool, default 4.
Model calls are latency-bound, and a suite with rubrics makes many of them.

This puts one requirement on the agent: `run` must be re-entrant, keeping
per-run state local. The example agent builds a fresh session object per call
for exactly this reason. The requirement is documented, and there is a test
that serial and parallel runs produce identical verdicts.

Shared accumulators (usage, degraded flag, budget) sit behind one lock. The
SQLite cache uses `check_same_thread=False` plus its own lock.

## Failure modes

| what breaks | how it behaves | why that choice |
| --- | --- | --- |
| judge provider down | rubrics skipped, run degraded, gate fails | absence of evidence, never a silent pass |
| judge returns garbage | that vote discarded; all votes bad → degraded | never guess a verdict |
| judge drifts after a model upgrade | `tracebench calibrate` fails below the agreement floor | otherwise invisible, and it re-grades history |
| agent raises | that sample is `error`, with the exception on the trace | one broken case must not end the run |
| a tool raises | returned to the model as a tool error | real models hallucinate tool names; recovery is the thing being tested |
| agent loops forever | ends at `max_turns`, terminal `"max_turns"` | assertable, rather than a crash |
| token budget hit | run stops, remaining cases skipped, gate fails | incomplete evidence is not a pass |
| cassette has no recording | hard error naming the missing key | a silent fallthrough to live calls would be a surprise bill |
| cached answer is stale | cannot happen: identity is in the key | the bug above |
| suite file has a typo | parse error naming the exact path | silently skipping an assertion is the worst outcome |
| baseline is stale | fingerprint mismatch warns; shared cases still compared | a changed suite is normal, so this warns rather than blocks |
| sqlite row corrupt | reads as a cache miss | not worth failing a run over |

## Cost

For the worked example, all three tiers across 7 cases × 3 samples:

- 51 model calls for the agent, 0 after the first run (cache).
- Tier 2 reached by 4 of 7 cases × 3 votes = up to 36 judge calls, also cached.
- Re-running after editing an assertion: 0 model calls.

The tier split is what makes that affordable. Judging all 21 samples against
full traces instead would multiply judge cost by roughly five and make every
assertion non-deterministic.

## What is deliberately not built

No hosted dashboard, no dataset versioning, no fine-tuning loop, no
multi-agent orchestration, no aggregate "agent quality score" — that last one
on principle, since a single number is what the ratchet exists to replace.

With more time, in this order:

1. **Trace-level diffing in the report.** Today a failure shows the first
   failing check. Showing the baseline trajectory beside the current one would
   usually answer "what changed?" without opening a JSON file.
2. **A real statistical gate** at 30+ samples (Wilson interval on `pass_rate`),
   for teams who can afford the calls. The field is already recorded.
3. **Partial-credit scoring.** Today a case passes or does not. For long
   trajectories, "7 of 9 expected calls" would be more informative than a
   binary — at the cost of a threshold nobody will agree on, which is why it
   is not built yet.
4. **Mutation testing for the suite itself.** Perturb the agent in known ways
   and check the suite notices. An eval suite that cannot fail is the failure
   mode nobody looks for, and it is the thing I would most want next.
