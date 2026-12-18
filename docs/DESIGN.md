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

## How a verdict is reached

```mermaid
flowchart TD
    START["case: prompt + expectations"] --> SAMPLE["run the agent k times<br/>default k = 3"]

    SAMPLE --> T0{"tier 0<br/>policy invariants<br/>free"}
    T0 -->|violated| SFAIL["sample: fail"]
    T0 -->|ok| T1{"tier 1<br/>trajectory and arguments<br/>free"}
    T1 -->|mismatch| SFAIL
    T1 -->|ok| HASR{"does this case<br/>carry a rubric?"}

    HASR -->|no| SPASS["sample: pass"]
    HASR -->|yes| JUDGE{"is a judge<br/>available?"}

    JUDGE -->|none configured| SETUP["exit 2<br/>setup error, before the run"]
    JUDGE -->|outage mid-run| UNGRADED["NOT GRADED<br/>run marked degraded"]
    JUDGE -->|deterministic-only| UNGRADED
    JUDGE -->|yes| T2{"tier 2<br/>judge votes on the final text<br/>costs calls"}

    T2 -->|below threshold| SFAIL
    T2 -->|meets threshold| SPASS

    SPASS --> COLLAPSE{"do the k samples<br/>agree?"}
    SFAIL --> COLLAPSE
    UNGRADED --> CASE_UNG["case: skipped<br/>not a pass"]

    COLLAPSE -->|all pass| CPASS["case: pass"]
    COLLAPSE -->|all fail| CFAIL["case: fail"]
    COLLAPSE -->|they disagree| CFLAKY["case: flaky<br/>never rounded up"]

    CPASS --> GATE{"gate: compare each case<br/>against the baseline"}
    CFAIL --> GATE
    CFLAKY --> GATE
    CASE_UNG --> GATE

    GATE -->|"no case got worse, nothing ungraded"| OK["exit 0"]
    GATE -->|"a case regressed, or a rubric never ran"| BAD["exit 1"]

    classDef bad fill:#fdd,stroke:#c33
    classDef good fill:#dfd,stroke:#3a3
    classDef setup fill:#eee,stroke:#888
    class SFAIL,CFAIL,CFLAKY,BAD bad
    class SPASS,CPASS,OK good
    class SETUP,UNGRADED,CASE_UNG setup
```

Three things in that diagram are the whole design.

**Tier 2 sits downstream of tiers 0 and 1.** The expensive, non-deterministic
check runs only when the free deterministic ones have already passed. Three of
the worked example's seven cases never reach it at all.

**Two exits are neither pass nor fail.** An unavailable judge gives
`NOT GRADED`; a missing judge configuration gives exit 2 before the run starts.
Neither may read as a pass — this project shipped with that edge resolving to
"pass", and it is the reason the diagram is drawn at all.

**`NOT GRADED` is reachable only from the `ok` path.** Which is to say: a
sample that failed tier 0 or tier 1 keeps that verdict, and the ungraded rubric
is not reported at all, because tier 2 was never going to run for it. Worth
pointing at, because the diagram was drawn before the code agreed with it — the
ungraded branch overwrote the sample's status unconditionally, so a tier-0
violation came back as `skipped` and `--allow-ungraded` then passed the run.
The picture was right and the code was wrong, which is a good argument for
drawing the picture.

**Disagreement between samples is its own verdict.** `flaky` is a third state
that fails the gate, not a pass with an asterisk.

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
- **An ungraded rubric is never a passed rubric.** This is the defect the
  project shipped with, and it is worth stating plainly because it inverted the
  tool's purpose. When grading was unavailable the check was recorded as
  `ok=True` and the case scored as a pass, so the one regression class that
  *only* a rubric can catch — prose that satisfies every substring assertion
  and is still false — came back as a clean run with a score of 1.000.

  Proved on a minimal diff: a script identical to the baseline except for the
  one sentence `"staged and approved … now live in the schedule"` exits **1**
  when judged and exited **0**, score 1.000, when judging was unavailable.

  The rule now:

  | situation | result |
  | --- | --- |
  | judge unreachable mid-run | rubric `NOT GRADED`, run degraded, gate refuses — exit 1 |
  | suite has rubrics, no judge configured | setup error before anything runs — exit 2 |
  | malformed judge script | setup error, naming the rubrics it cannot grade — exit 2 |
  | `--deterministic-only` | rubrics `NOT GRADED`, labelled deliberate, gate refuses — exit 1 unless `--allow-ungraded` |

  Configuration problems exit 2, findings exit 1. An outage is still an absence
  of evidence rather than evidence of a bug — it is just never allowed to read
  as a pass. `scripts/mutation_check.py` reintroduces the original behaviour
  and requires the suite to go red.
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
had — and then, because the first fix was too shallow, a second one.

**First:** two mock scripts, the baseline and a deliberately broken one,
produce byte-identical requests. With the key as originally written the broken
run was served the baseline's cached answers and **the gate reported green**.
So the provider's identity went into the key.

**Second:** a cassette's identity was a hash of its *request keys only*. Two
recordings of the same prompts with different replies therefore had the same
fingerprint, and a shared cache served the first cassette's answers for the
second — exactly the shape of a cassette recorded before a change hiding the
change. A cassette's fingerprint now covers the replies as well as the
requests. Both failures have regression tests named after them, and a test
confirms that genuinely identical cassettes still share cache entries, so the
fix did not simply disable caching.

**Judge calls are cached too.** They were not, which made the documented claim
"a warm re-run makes no model calls" false in the most expensive direction: the
agent's calls were cached and every judge vote was re-billed on every run.
Measured on the worked example: 87 calls in total, of which a warm run makes 0
fresh. A cold run makes 63–64 fresh and serves the remainder from the cache it
is still filling, because the three samples of a deterministic case produce
identical judge prompts. The split moves by a call or two with scheduling, so
it is quoted as a range rather than a figure that will not reproduce.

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

## What reaches disk

Any claim about redaction is worth what its test is worth, so each row here is
asserted by `tests/test_artifacts.py` using synthetic canaries — invented
`.invalid` addresses, a well-known test card number, obviously fake tokens.

| artifact | holds | scrubbed |
| --- | --- | --- |
| `.tracebench/runs/*.json` | the full trace of every sample: prompt, tool calls and arguments, tool results, final text | no by default; `--redact-runs` |
| `.tracebench/cache.db` | model replies only, keyed by a hash of the request | no — but prompt-side material never enters it |
| cassettes | requests and replies | **yes, at capture** |
| markdown summaries | case ids and the first failing check; a response-level failure quotes an excerpt of the reply | no |

Two deliberate asymmetries:

**Cassettes scrub at capture, not at commit.** A secret that reaches the disk
has already leaked — it is in the file, the editor's undo history and probably
a backup. Cassettes are the artifact meant to be committed, so the scrubbing
happens before the first write.

**Run files keep everything.** They are local debugging artifacts; a trace with
the arguments removed cannot tell you why a case failed. `.tracebench/` is
gitignored for that reason. `--redact-runs` exists for the case where a run has
to travel, and it records a count of what it removed, so "nothing was redacted"
and "the redactor never ran" stay distinguishable.

The surprising direction is the markdown summary: a *response-level* failure
puts an excerpt of the agent's reply in the report, and a CI job summary is not
always private. That is documented rather than hidden, and there is a test
asserting it happens.

## Failure modes

| what breaks | how it behaves | why that choice |
| --- | --- | --- |
| judge provider down | rubrics `NOT GRADED`, run degraded, gate fails (exit 1) | absence of evidence, never a silent pass |
| no judge configured, suite has rubrics | setup error before the run starts (exit 2) | grading less than the suite asks for is the one thing this must not do silently |
| rubric grading skipped on purpose | `NOT GRADED`, labelled deliberate, gate fails unless `--allow-ungraded` | intent is visible; the result still is not a pass |
| a case fails tier 0 *and* carries a rubric, grading off | stays `fail`; no ungraded rubric is reported | the cheap tiers already decided; a full run would not have graded it either |
| `--budget` stops the run partway | `run` exits 1; `gate` refuses; `accept` refuses without `--force` | a run that examined only some cases cannot report success |
| baseline recorded `skipped` for a case that now fails | regression, named | a baseline that never graded a case is not permission for it to fail |
| judge returns garbage | that vote discarded; all votes bad → degraded | never guess a verdict |
| judge drifts after a model upgrade | `tracebench calibrate` fails below the agreement floor | otherwise invisible, and it re-grades history |
| agent raises | that sample is `error`, with the exception on the trace | one broken case must not end the run |
| a tool raises | returned to the model as a tool error | real models hallucinate tool names; recovery is the thing being tested |
| agent loops forever | ends at `max_turns`, terminal `"max_turns"` | assertable, rather than a crash |
| token budget hit | run stops, remaining cases skipped, gate fails | incomplete evidence is not a pass |
| cassette has no recording | hard error naming the missing key | a silent fallthrough to live calls would be a surprise bill |
| cached answer is stale | provider identity, including a cassette's replies, is in the key | the two bugs above |
| two cassettes answer the same prompts differently | each keeps its own cache entries | a cassette recorded before a change must not hide the change |
| judge spend runs away | judge tokens count against `--budget` like any other | they were invisible to the cap |
| suite file has a typo | parse error naming the exact path | silently skipping an assertion is the worst outcome |
| baseline is stale | fingerprint mismatch warns; shared cases still compared | a changed suite is normal, so this warns rather than blocks |
| sqlite row corrupt | reads as a cache miss | not worth failing a run over |

## How a gate goes blind

Three behaviours, each defensible alone, that composed into a gate which could
not fail on a case:

1. `--budget` stops a run partway through. The cases it never reached have no
   verdict, so they are `skipped`.
2. `accept` wrote that run to the baseline, recording `skipped` for them.
3. The gate's comparison loop returned early whenever either side was skipped.

After which those cases could fail, error or flake on every run forever and the
gate reported nothing — and the run that caused it exited 0, so nobody looked.
Nothing here was a dramatic bug; it was three reasonable local decisions whose
composition was absurd.

All three now refuse: `run` exits 1 on truncation, `accept` refuses to freeze
the gaps, and a non-passing case against a `skipped` baseline entry is a
regression. The redundancy is deliberate — the mutation check showed that a
guard which only ever fires alongside another guard is a guard nobody has
verified.

## Cost

Measured on the worked example, all three tiers across 7 cases × 3 samples,
against the scripted model and scripted judge:

| | fresh calls | from cache | total |
| --- | --- | --- | --- |
| cold run | 63–64 | 23–24 | 87 |
| warm run | **0** | 87 | 87 |

The 87 is 51 agent calls (17 per sample, and `sample_tag` differs so they do
not dedupe) plus 36 judge calls (4 rubric-bearing cases × 3 samples × 3 votes).
Roughly 24 of the judge calls dedupe inside the cold run itself, because the
three samples of a deterministic case produce identical judge prompts. The
range is there because concurrency decides how many find an identical call
already cached; the total does not move, and the warm figure is exactly 0.

The tier split is what makes that affordable: 3 of 7 cases never reach tier 2
at all, and no case reaches it when a cheaper tier has already failed. Handing
a judge the full trace for all 21 samples instead would multiply judge calls by
roughly five and make every assertion non-deterministic.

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

4. ~~**Mutation testing for the suite itself.**~~ Built, as
   `scripts/mutation_check.py`: it reintroduces each known bug in a throwaway
   copy and requires `scripts/verify_demo.py` to go red for every one. It
   earned its place immediately — on first run, two of the four mutations
   *survived*, which meant two of the behavioural checks were guarding nothing.
   One asserted that the regressed run exits non-zero, which stayed true via
   the aggregate score guard even with the per-case ratchet disabled; the other
   exercised a different code path from the one it meant to. Both checks were
   rewritten, and the ratchet is now verified with the aggregate guard
   explicitly switched off so that nothing else can mask it.

5. **Partial-credit scoring, and a statistical gate at 30+ samples** — the two
   items above that are still only ideas.
