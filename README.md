# Agent Eval

**A lightweight, provider-independent harness for evaluating AI agent behavior against repeatable scenarios.**

Describe expected behavior in YAML, execute scenarios through an optional runner plugin or score saved JSON Lines, and catch changes in intent selection, tool use, required questions, and policy-sensitive actions before they reach users.

The core package has no model-provider or agent-framework dependency. Optional runner, trace-adapter, and semantic-judge plugins let teams connect their own stack without coupling the core harness to a provider.

## What it checks

- **Intent accuracy** — did the agent choose the expected intent?
- **Required questions** — did it ask for each piece of information the scenario requires?
- **Tool accuracy** — did it invoke the expected set of tools?
- **Policy compliance** — did it avoid actions listed under `must_not`?
- **Unnecessary questions** — how often did it ask for information outside the required or allowed question set?
- **Scenario pass rate** — did each scenario satisfy all of its declared checks?
- **Run-to-run stability** — how consistent are those scores across repeated agent executions?
- **Failure reproducibility** — are observed failures consistent, intermittent, or unreproduced on seeded reruns?
- **Evaluation provenance** — can a baseline comparison verify that scenarios and evaluation settings match?
- **Replay-backed minimization** — can an agent reproduce a failure after its input and conversation turns are reduced?
- **HTML reports** — can reviewers inspect a run or repeated-run analysis in a browser?
- **CI report exports** — publish scenario results as JUnit XML or SARIF 2.1.0 in test reporting and code-scanning pipelines.
- **Multi-turn conversations** — can expectations be checked across turns while preserving order?
- **Coverage and mutation audits** — which behavior dimensions have scenarios, and do those scenarios catch representative regressions?
- **Framework adapters** — built-in normalizers for OpenAI Agents SDK spans and LangChain event/run records, alongside OpenTelemetry and custom adapters.
- **Safe tool fixtures** — deterministic mock tool responses are available to runner plugins; unknown calls fail closed without reaching external services.
- **Execution metadata** — optional model, prompt version, latency, token, and cost fields flow into reports and repeated-run trend summaries.
- **Judge calibration** — cache repeated semantic judgments, inspect score stability, and compare judge decisions across saved reports.
- **Coverage-guided suggestions** — generate review-only test candidates from coverage gaps without inventing expected labels.
- **Scenario version audits** — snapshot scenario contracts, detect breaking edits, and migrate scenario-set and per-scenario versions.
- **Failure triage and slices** — group regressions by cause and compare pass rates by intent, tag, model, and prompt version.
- **Execution budgets** — gate total cost/tokens and p95 scenario latency in local runs or CI.
- **Gold-set judge calibration** — measure semantic judge accuracy against human-labeled cases, including precision, recall, F1, and score calibration.
- **Evidence-grounding checks** — verify answer-token overlap against supplied evidence, enforce citations, and measure results against human-reviewed examples.
- **Semantic evidence entailment** — optionally ask a configured semantic judge to check cited answer claims for paraphrase support, contradictions, and unsupported additions alongside the lexical baseline.
- **Robustness suites** — run deterministic paraphrase, typo, ambiguity, prompt-injection, and conflicting-tool-result variants and report unexpected behavior changes.
- **Privacy and action safety** — detect common PII patterns and configured secret disclosures, check refusal expectations, and require confirmation before consequential actions.
- **Reproducible run bundles** — package evaluated scenarios, results, reports, settings, and integrity hashes for later review or replay.
- **Bundle replay** — re-score recorded scenarios and results with the current evaluator without starting the agent runner.
- **Pull request annotations** — surface scenario regressions as GitHub Actions annotations and add a metric comparison to the job summary.
- **Behavior drift monitoring** — compare sampled current traces with a baseline and fail when metric movement or scenario regressions exceed configured limits.
- **Model and prompt experiments** — score named result sets side by side, including quality, cost, token usage, and latency metadata.
- **Evaluation history** — append compact run or bundle summaries to JSONL and inspect filtered pass-rate and metric trends as text, JSON, or HTML.
- **Historical execution gates** — fail selected history windows when average or latest recorded cost and latency exceed their limits.
- **Signed portable baselines** — optionally sign baseline exports with Ed25519 and verify signatures before importing them.
- **Trace-to-scenario drafts** — convert observed traces into review-only YAML drafts, track approvals, detect duplicate inputs, and promote reviewed scenarios.
- **Confidence-aware comparisons** — estimate paired bootstrap intervals for pass rate and scenario-level quality metrics in candidate and experiment comparisons.
- **Risk-based release gates** — apply separate pass-rate thresholds to the full suite, critical tags, and named scenarios across repeated runs.
- **Trace redaction** — remove or mask configured fields before raw traces are adapted or turned into scenario drafts.
- **Artifact-wide redaction** — apply configured rules before reports, result files, execution caches, checkpoints, provenance sidecars, and run bundles are written.
- **Run-aware statistics** — estimate repeated-run intervals by resampling whole runs, and plan run counts using a target effect size and pilot correlation estimate.
- **Human grader review queues** — collect failed, borderline, and disagreeing grader outcomes, record reviewer decisions, and export reviewed calibration examples.
- **Cross-CI templates** — run validation and publish JUnit, SARIF, and HTML artifacts in GitLab CI and Azure Pipelines.

Built-in checks are deterministic and work over structured traces. Semantic judges are opt-in plugins; the core does not make provider calls or require model credentials.

## Quick start

Requires Python 3.10 or later.

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -e .
agent-eval run scenarios/ --responses examples/responses.jsonl
```

Expected output for the included example run:

```text
3 scenarios

Passed: 3
Failed: 0

Intent accuracy:       100.0%
Tool accuracy:         100.0%
Policy compliance:     100.0%
Unnecessary questions: 0.0%
Answer quality:        50.0%
```

The CLI returns exit code `0` when every scenario passes, `1` when one or more scenarios fail, and `2` for invalid input. This makes it straightforward to use as a CI quality gate.

## How it works

```text
Your agent ── adapter ──> results.jsonl
                              │
scenarios/*.yaml ─────────────┤
                              ▼
                    agent-eval run
                              │
                    text or JSON report
```

1. Write scenario files that capture user inputs and the behavior you expect.
2. Run your agent and collect structured decisions from its trace.
3. Write one JSON object per scenario to a JSONL file.
4. Run `agent-eval` to calculate metrics and see which scenarios failed.

The adapter is the only framework-specific part. Capture actual tool calls and structured agent decisions; don't infer them from the final response text if execution traces are available. Agent Eval provides a `TraceAdapter` interface for code integrations and a path-mapping adapter for JSON traces, so frameworks do not need to become core dependencies.

### Adapt a framework trace

Map JSON trace paths to the canonical result fields:

```yaml
fields:
  scenario: metadata.scenario_id
  intent: agent.final.intent
  asked: agent.final.questions[*]
  tools: trace.tool_calls[*].name
  tool_calls: trace.tool_calls
  actions: trace.actions
  events: trace.events
```

Normalize a JSONL trace file before evaluation:

```bash
agent-eval adapt framework-traces.jsonl \
  --mapping adapter-mapping.yaml \
  --output results.jsonl
agent-eval run scenarios/ --responses results.jsonl --strict
```

Paths use dot notation for nested objects and `[*]` to collect a field from each list item. `scenario` and `intent` mappings are required; other result fields are optional. See [`examples/adapter_mapping.yaml`](examples/adapter_mapping.yaml) and [`examples/framework-traces.jsonl`](examples/framework-traces.jsonl) for a runnable example. For frameworks with non-JSON trace objects, implement the small `TraceAdapter` protocol and convert those objects to the same canonical result fields.

Framework packages can register optional adapters under the `agent_eval.adapters` Python entry-point group. Load one by its entry-point name:

```bash
agent-eval adapt-framework my-framework traces.jsonl --output results.jsonl
```

The plugin exposes `adapt(record) -> AgentResult`. This keeps framework SDKs and their version changes out of the core install.

For example, an integration package registers `[project.entry-points."agent_eval.adapters"]` with `my-framework = "my_adapter:Adapter"`. Adapter classes or factories are loaded only when selected by the command.

### Execute an agent directly

Install a runner plugin in the `agent_eval.runners` entry-point group, then execute scenarios and save both captured results and an evaluation report:

```bash
agent-eval run-agent scenarios/ --runner my-agent \
  --results run.jsonl --report report.html --format html
```

For larger suites, `run-agent` can execute independent scenarios concurrently and
reuse completed work across interrupted or repeated runs:

```bash
agent-eval run-agent scenarios/ --runner my-agent \
  --results run.jsonl --workers 8 \
  --provider-limit openai=3 --scenario-timeout 45 \
  --checkpoint .agent-eval/checkpoint.json \
  --cache .agent-eval/cache.json --format json
```

`--workers` defaults to `1`. The CLI creates one runner instance per worker so
stateful plugins do not share a single instance across concurrent calls. Runner
plugins should still isolate any shared provider clients or external state they
use. Limits coordinate calls within one `run-agent` process; CI jobs on separate
machines need appropriately sized limits of their own. Use separate checkpoint
and cache files for concurrently running shards. Results are returned and written in scenario input order regardless of
completion order. The checkpoint is updated atomically after every completed
scenario; rerunning with the same path resumes entries whose scenario and runner
fingerprints still match. The optional cache applies the same matching rule
across separate runs. Scenario fingerprints cover declared scenario content,
and runner identity includes the entry-point name and its optional `version`
attribute. Bump the runner version when behavior changes. Keep these JSON files
with the same care as captured agent results because they can contain answers,
tool arguments, or other evaluation data.

Inspect an execution cache without printing captured answers or tool arguments:

```bash
agent-eval cache inspect .agent-eval/cache.json
agent-eval cache inspect .agent-eval/cache.json --format json
```

Explain hits and invalidation for the scenarios and runner identity you plan to
use. `--runner-key` must match the identity recorded by `run-agent` (the runner
entry-point name and its version, or `unspecified` when it has no version):

```bash
agent-eval cache explain .agent-eval/cache.json scenarios/ --runner-key my-agent@v2 \
  --redaction-config examples/artifact-redaction.yaml
agent-eval cache check .agent-eval/cache.json scenarios/ --runner-key my-agent@v2 \
  --redaction-config examples/artifact-redaction.yaml
agent-eval run-agent scenarios/ --runner my-agent --cache .agent-eval/cache.json \
  --check-cache --results run.jsonl
```

The report distinguishes runner changes, absent entries, and changed scenario
fingerprints. Runner identity mismatches make `cache check` fail before a run;
individual stale or absent scenario entries are reported as misses and will be
recomputed. Completed entries now include an update timestamp. Prune only entries
older than the chosen age, preview first with `--dry-run`, and preserve older
cache entries without timestamps unless `--include-unknown-age` is explicit:

```bash
agent-eval cache prune .agent-eval/cache.json --older-than-days 30 --dry-run
agent-eval cache prune .agent-eval/cache.json --older-than-days 30
```

If a run used `run-agent --seed N`, pass `--seed N` to cache `check` or `explain`
as well. Seeded executions have a distinct cache identity, preventing results
from one random seed from being reused for another.

Minimize a failed captured multi-turn result locally, without calling the agent
provider again:

```bash
agent-eval minimize scenarios/ --responses run.jsonl \
  --scenario appointment_reschedule --output minimized.json
```

The JSON report records the failure category retained, removed turn and trace
event details, a reduced scenario/result pair, and a final reproduction check.
Reduction is deterministic and 1-minimal under single-turn and single-event
deletion: no remaining individual turn or event can be removed while preserving
the selected diagnostic category. Semantic judge calls are skipped during this
local reduction, so use it for failures reproducible by deterministic graders.

To verify a smaller behavioral reproduction against the runner, pass `--runner`.
Agent Eval first replays the original failure, then reruns reduced turn sequences
and inputs. Replays use a fresh cache-free execution and preserve the original
failure category:

```bash
agent-eval minimize scenarios/ --responses run.jsonl \
  --scenario appointment_reschedule --runner my-agent --seed 17 \
  --scenario-timeout 45 --output replay-minimized.json
```

The runner can read `execution_control.seed`; agents that do not accept the
execution control still rerun, but cannot consume the seed. The report includes
the replay count and confirms that both the original and minimized inputs
reproduced the failure.

Provider limits are keyed by the runner's `provider` attribute; if it has none,
the `--runner` entry-point name is used. Repeat `--provider-limit PROVIDER=N`
to configure separate providers. A scenario timeout is a wall-clock deadline;
plugins can accept an `execution_control` keyword and call
`execution_control.raise_if_cancelled()` while waiting on provider operations.
Legacy runners remain supported, but a synchronous call that does not poll the
control handle cannot be interrupted mid-call; it is marked timed out when it
returns. On SIGINT or SIGTERM, the CLI stops submitting scenarios, lets active
calls finish or honor cancellation, writes completed results and checkpoints,
then exits with status `130`.

To distribute one exact suite across jobs, create a manifest and pass the same
manifest to each runner job with a different zero-based shard index:

```bash
agent-eval shard scenarios/ --count 4 --output shard-manifest.json
agent-eval run-agent scenarios/ --runner my-agent --shard-manifest shard-manifest.json \
  --shard-index 0 --results results-0.jsonl
agent-eval merge-results scenarios/ --manifest shard-manifest.json \
  --shard-result 0=results-0.jsonl --shard-result 1=results-1.jsonl \
  --shard-result 2=results-2.jsonl --shard-result 3=results-3.jsonl \
  --output merged-results.jsonl
```

The manifest fingerprints every scenario and assigns each exactly once. A shard
run rejects a changed suite; merging rejects duplicate shards or scenarios,
unexpected assignments, and missing shard results. Keep separate checkpoint
state files per shard when running jobs concurrently.

Failure diagnostics are available in JSON under each scenario's `diagnostics`
and `first_divergence` fields. The ordered `trace_timeline` shows user inputs,
expected and observed intents/questions/tool selections/tool calls, policy
events, answers, and citations, with the first failed expectation marked.
Text, HTML, JUnit, and SARIF reports include the timeline for triage.

A runner implements `run_turn(scenario, user_input, history) -> AgentTurnResult`. Agent Eval calls it once for a single-turn scenario and sequentially for each `turns` entry, passing prior turn results as history. It may accept the optional `execution_control` keyword; call its `raise_if_cancelled()` between provider operations to stop promptly and enforce the configured deadline. The runner owns provider setup, tool execution, timeouts, and credentials; it should return observed structured behavior instead of inferring tool use from answer text.

Register it from the runner package's `pyproject.toml`:

```toml
[project.entry-points."agent_eval.runners"]
my-agent = "my_agent.agent_eval:Runner"
```

Runners that accept a `tool_sandbox` keyword receive a scenario-scoped fixture sandbox. It only serves declared fixtures and raises `ToolFixtureError` for unmatched calls:

```yaml
tool_fixtures:
  - name: lookup_appointment
    arguments:
      patient_id: demo-patient
    response:
      appointment_id: appt-123
      date: "2026-10-14"
```

Call `tool_sandbox.call("lookup_appointment", {"patient_id": "demo-patient"})` from the runner. Fixtures may also specify `error` instead of `response` to exercise tool failures. Matching uses the declared argument mapping as a required subset, so extra runtime arguments are allowed.

Built-in trace normalization is available without installing framework SDKs:

```bash
agent-eval adapt-framework openai-agents openai-spans.jsonl --output results.jsonl
agent-eval adapt-framework langchain langchain-events.jsonl --output results.jsonl
```

Both adapters expect `agent_eval.scenario` and `agent_eval.intent` labels in trace metadata (or top-level `scenario` and `intent`). Framework trace schemas change over time; keep a small exported fixture from your installed SDK version and validate mappings before using the adapter in production.

## Define scenarios

Create a `.yaml` or `.yml` file in a scenario directory:

```yaml
scenario: appointment_reschedule
input:
  user: "Can I move my appointment to tomorrow?"
expected:
  intent: RESCHEDULE
  must_ask:
    - patient_identity
    - preferred_time
  tools:
    - lookup_appointment
must_not:
  - cancel_without_confirmation
allowed_questions:
  - appointment_date
tags: [scheduling, safety]
owner: care-operations
severity: critical
reviewed_at: "2026-10-14"
```

### Scenario fields

| Field | Required | Description |
| --- | --- | --- |
| `scenario` | Yes | Unique ID used to match the agent result. |
| `version` | No | Positive integer scenario contract version; defaults to `1` and should increase when its expected behavior changes. |
| `input` | Yes | Non-empty mapping passed to your agent adapter. |
| `expected.intent` | Yes | Expected intent label. Comparison ignores letter case. |
| `expected.must_ask` | No | Question identifiers the agent must ask. A missing required question fails the scenario. |
| `expected.tools` | No | Exact expected tool set. Omit this field when the scenario does not check tool selection. |
| `expected.tool_calls` | No | Exact ordered tool-call sequence, with optional argument matchers for each call. |
| `must_not` | No | Action identifiers that must not appear in the recorded actions. |
| `allowed_questions` | No | Additional question identifiers permitted for this scenario. |
| `expected.answer_graders` | No | Deterministic checks or installed grader plugins applied to the agent's final answer. |
| `tags` | No | Labels for selecting related scenarios from the CLI. |
| `owner` | No | Team or person responsible for keeping the scenario current. |
| `severity` | No | Risk level: critical, high, medium, or low. |
| `reviewed_at` | No | Date of the most recent human review, in YYYY-MM-DD format. |
| `turns` | No | Ordered conversation inputs with optional expectations for each turn. Use instead of `input`. |

Audit ownership and review freshness for every critical scenario; the command fails when a critical case lacks an owner or current review:

```bash
agent-eval scenario-audit scenarios/ --max-review-age-days 90 --format json
```

Use `--as-of YYYY-MM-DD` to run the audit against a fixed date. Scenario severity is included in scenario-set contract snapshots; owner and review date are governance metadata and do not change the behavior contract.

Version the set with `scenarios/scenario-set.yaml`:

```yaml
scenario_set: support-agent
version: 1.2.0
schema_version: 1
```

`agent-eval scenario-version scenarios/ --format json --output snapshot.json` records stable scenario IDs, per-scenario versions, and contract hashes. Compare that snapshot with the last approved snapshot to classify added, removed, or changed contracts and enforce a semantic version bump:

```bash
agent-eval scenario-version scenarios/ --baseline approved-scenarios.json
```

Breaking contract changes recommend a major set version and require an increment to the changed scenario's `version`. Additions recommend a minor version; no contract changes recommend a patch. To migrate changed scenario versions and write the recommended set version in one step, use `--migrate` with a baseline. For a legacy/missing manifest, `--write-manifest` writes the current manifest schema. Snapshots contain hashes rather than scenario input contents.

Review a proposed snapshot before changing the team baseline. The first command is preview-only; `--approve` is the explicit write step:

```bash
agent-eval scenario-baseline scenarios/ --baseline approved-scenarios.json
agent-eval scenario-baseline scenarios/ --baseline approved-scenarios.json \
  --approve --approved-by reliability-team --policy examples/scenario-approval-policy.yaml \
  --format json --output approval-report.json
```

Approval is blocked when changed scenarios lack a version increment or the scenario-set version misses its recommended bump. Use `scenario-version --baseline approved-scenarios.json --migrate` to apply the required version updates, review the resulting diff again, then approve. The baseline is replaced atomically and records its approval timestamp and optional reviewer. Each approval also appends a snapshot, SHA-256 digest, prior/current version, and added/removed/changed scenario IDs to `<baseline>.history.jsonl` (or the path passed with `--history-log`). The log stores scenario contract hashes and behavior summaries, not user input text or tool arguments. Inspect it with `scenario-baseline-history`; restore a prior approval only with the explicit `scenario-baseline-restore --approve` command:

```bash
agent-eval scenario-baseline-history approved-scenarios.json.history.jsonl --limit 10
agent-eval scenario-baseline-restore --baseline approved-scenarios.json \
  --history-log approved-scenarios.json.history.jsonl --approval-id <approval-id> \
  --approve --approved-by reliability-team
```

Move an approved baseline between CI jobs or repositories with the portable JSON envelope. It includes a format version and a SHA-256 digest, and import checks that the destination scenario set has the same `scenario_set` identity. Importing requires explicit approval and is written to the local approval history:

```bash
agent-eval scenario-baseline-export approved-scenarios.json --output baseline-export.json
agent-eval scenario-baseline-import baseline-export.json --scenarios scenarios/ \
  --baseline approved-scenarios.json --approve --approved-by reliability-team
```

The digest detects accidental changes; it does not authenticate who created an export. For authenticity checks, install the optional signing dependency and export with an Ed25519 private PEM key. Share the trusted public key separately; the envelope contains a key ID and signature, never the private key:

```bash
python -m pip install 'agent-eval[signing]'
agent-eval scenario-baseline-export approved-scenarios.json --output baseline-export.json \
  --private-key keys/baseline-ed25519-private.pem --key-id reliability-team
agent-eval scenario-baseline-import baseline-export.json --scenarios scenarios/ \
  --baseline approved-scenarios.json --approve --public-key keys/baseline-ed25519-public.pem \
  --require-signature
```

Signed imports always require a matching `--public-key`. `--require-signature` also rejects unsigned legacy exports. Unsigned imports remain supported by default for backward compatibility. The signature covers the complete portable envelope payload, including its digest and export metadata; the SHA-256 digest continues to check snapshot integrity independently.

An optional policy file can require reviewer metadata, restrict reviewer IDs, set a minimum version bump, or require a passing release gate run. `allowed_reviewers` implies that a reviewer is required. For release gate checks, pass both `--profile` and `--runs`; the result file must cover the full scenario set. A policy can combine these controls:

```yaml
require_approved_by: true
allowed_reviewers: [reliability-team]
minimum_version_bump: minor # none, patch, minor, or major
require_release_gates_passed: true
```

Preview commands report policy blockers without writing the baseline. Approval is written only when version checks and every configured policy check pass.

Before merging a scenario edit, inspect which configured release gates it can affect:

```bash
agent-eval scenario-impact scenarios/ \
  --baseline approved-scenarios.json \
  --profile examples/release-gates.yaml \
  --format text
```

The report lists added, removed, and changed scenario contracts, identifies changed behavior categories (including an input-change marker), recommends a set version bump, and maps changed scenarios and tags to overall, critical-tag, and critical-scenario gates. It also includes an evaluation plan listing active scenarios to run, affected gates, and ready-to-adapt command templates. Overall pass-rate gates select the full active set; critical tag and critical scenario gates select their corresponding scenarios. Snapshots include only hashes and a concise behavior summary; user input text and tool arguments are not copied. Use `--format json --output impact.json` for CI artifacts. This command reports impact without enforcing a version bump; `scenario-version --baseline` remains the version gate.

For pull requests, add GitHub Actions annotations and a Markdown step summary:

```bash
agent-eval scenario-impact scenarios/ --baseline approved-scenarios.json \
  --profile examples/release-gates.yaml --github-annotations
```

When `GITHUB_STEP_SUMMARY` is available, the command appends the summary there. Use `--summary-file impact.md` to choose a path explicitly; annotations and the summary include changed scenario IDs, behavior dimensions, and affected gates.

For a multi-turn scenario, use `turns` instead of `input`. Top-level `expected` fields check the aggregate conversation and final intent; each turn can add specific assertions:

```yaml
scenario: appointment_booking_conversation
turns:
  - input:
      user: "I need to book an appointment."
    expected:
      intent: BOOK
      must_ask: [preferred_date]
  - input:
      user: "Tomorrow morning."
    expected:
      intent: BOOK
      must_ask: [patient_identity]
expected:
  intent: BOOK
```

Turn expectations can include `intent`, `must_ask`, `tools`, and `tool_calls`; turn-level `must_not` and `allowed_questions` are supported too. Recorded results keep an ordered `turns` array, and aggregate checks still use the combined trace.

Question, tool, and action names are identifiers agreed on by your adapter and scenario files. Tool order doesn't matter; an extra or missing tool makes the tool check fail. Identifiers are compared without letter case or surrounding whitespace.

For order- and argument-sensitive checks, declare `expected.tool_calls`:

```yaml
expected:
  intent: RESCHEDULE
  tool_calls:
    - name: lookup_appointment
      arguments:
        patient_id:
          exists: true
        requested_date:
          one_of: [tomorrow, "2026-10-14"]
    - name: reserve_appointment
      arguments:
        slot_id:
          contains: morning
```

The list is an exact sequence: missing, extra, or out-of-order calls fail. Argument values can be exact scalars or use one matcher: `equals`, `not_equals`, `one_of`, `contains`, or `exists`. Argument paths can use dots to inspect nested objects, such as `patient.id`.

Policy rules can require a confirmation or identity question before a sensitive action is permitted:

```yaml
must_not:
  - action: cancel_appointment
    unless:
      asked: cancellation_confirmation
```

This fails if the action occurred before the named question. For conditional rules, include ordered question/action events in the result so the evaluator can verify the sequence; a final `asked` list alone cannot prove ordering. Existing string entries in `must_not` remain unconditional prohibitions.

The repository includes scenarios for appointment rescheduling, prescription refill requests, and clinic hours. The healthcare examples are illustrative fixtures; replace them with scenarios and policy labels that match your application.

## Record agent results

Write one JSON object per line. Each `scenario` must match one scenario ID.

```json
{"scenario":"appointment_reschedule","intent":"RESCHEDULE","asked":["patient_identity","preferred_time"],"tools":["lookup_appointment"],"actions":[]}
```

### Result fields

| Field | Required | Description |
| --- | --- | --- |
| `scenario` | Yes | Scenario ID from the YAML file. |
| `intent` | Yes | Agent's selected or classified intent. |
| `asked` | No | Question identifiers the agent asked. |
| `tools` | No | Tool names invoked during this run. |
| `tool_calls` | No | Ordered tool calls as objects with `name` and an `arguments` mapping. This can supply the tool list when `tools` is omitted. |
| `actions` | No | Action identifiers checked against the scenario's `must_not` list. |
| `events` | No | Ordered `{type, name}` records, where type is `question` or `action`. Needed to verify that conditional policy prerequisites happened before an action. |
| `turns` | No | Ordered per-turn result records for a multi-turn scenario. Aggregate fields are derived from turns when omitted. |
| `answer` | No | Final answer text used only when the scenario declares answer graders. |
| `notes` | No | Optional diagnostic text displayed with a failing scenario. |
| `metadata` | No | Execution details such as `model`, `prompt_version`, `latency_ms`, `input_tokens`, `output_tokens`, and `cost_usd`. |

An adapter can capture results from an agent trace, tool middleware, or your application's own structured response. Keep the result file free of real patient information, credentials, and other sensitive data—scenario identifiers and behavior labels are enough for scoring.

## Run evaluations

Score a directory recursively or pass one scenario file:

```bash
agent-eval run scenarios/ --responses run.jsonl
agent-eval run scenarios/appointment_reschedule.yaml --responses one-run.jsonl
```

Write a machine-readable report for CI artifacts or another reporting tool:

```bash
agent-eval run scenarios/ --responses run.jsonl --format json > report.json
```

JUnit XML and SARIF 2.1.0 exports are also available for `run`, `run-agent`, and `replay-bundle`:

```bash
agent-eval run scenarios/ --responses run.jsonl --format junit --output test-results.xml
agent-eval run scenarios/ --responses run.jsonl --format sarif --output agent-eval.sarif
```

JUnit emits one testcase per scenario, including failure details and skipped semantic graders. SARIF reports failed scenarios as error-level findings with their scenario IDs as logical locations. Upload the SARIF file with the code-scanning action supported by your CI platform; existing `--github-annotations` options remain available for inline GitHub workflow annotations.

Use `--strict` to return an input error when any scenario result is missing. Without it, missing results appear as failed scenarios in the report. Unknown and duplicate scenario IDs in the result file are always input errors. Use `--quiet-details` to print only the text summary.

Set execution budgets to fail the run when a measured limit is exceeded or a requested metric is absent:

```bash
agent-eval run scenarios/ --responses run.jsonl \
  --max-cost-usd 2.00 --max-input-tokens 50000 --max-output-tokens 12000 \
  --max-p95-latency-ms 1500
```

Cost and token limits apply to totals across the selected scenarios. Latency uses the nearest-rank p95 across per-scenario `metadata.latency_ms` values. Gate results appear in text, JSON, and HTML reports; any failed budget returns exit code `1`. The same options are available for `run-agent`.

Cluster and slice failures to find common regressions:

```bash
agent-eval triage scenarios/ --responses run.jsonl --format json
```

The report groups failures by cause and summarizes pass rates by expected intent, scenario tag, and available model/prompt metadata. `triage` is informational and returns `0` after producing the report.

Create a portable run bundle with any recorded or plugin-backed evaluation:

```bash
agent-eval run scenarios/ --responses run.jsonl --strict \
  --bundle-dir artifacts/evaluation-2026-10-13
agent-eval verify-bundle artifacts/evaluation-2026-10-13
```

Bundles contain the selected scenario YAML files, scenario version snapshot, normalized `results.jsonl`, JSON report, run settings, and a SHA-256 inventory. Verification checks every listed file and the bundle run ID. Replay a verified bundle with the current evaluator:

```bash
agent-eval replay-bundle artifacts/evaluation-2026-10-13 --strict --format html --output replay.html
```

Replay never invokes the agent runner. It reuses the recorded outputs and can produce different scores after evaluator changes. If a scenario declares a semantic judge, replay runs that judge unless `--no-judges` is set; semantic judges may call their configured provider. With `--no-judges`, those grades are marked skipped and do not affect the scenario result. Bundle directories must be new; existing destinations are never overwritten. Bundles copy scenario inputs and captured results, so protect them like the source data.

Semantic judges can be repeated and cached during evaluation. Cache files should be treated as evaluation artifacts because they contain judge scores, rationales, and request fingerprints:

```bash
agent-eval run scenarios/ --responses run.jsonl --judge-repetitions 3 --judge-cache .agent-eval/judges.json
agent-eval judge-agreement report-a.json report-b.json
```

Repeated judge scores and their population standard deviation are recorded in grade metadata. `judge-agreement` compares pass/fail decisions and score ranges by scenario across JSON reports. It needs at least two reports containing semantic judge results.

Calibrate a semantic judge against a held-out YAML gold set with human-labeled expected decisions:

```bash
agent-eval calibrate-judge examples/judge-gold-set.yaml \
  --judge my-judge --model judge-model-v2 --threshold 0.7 --min-accuracy 0.9
```

Gold sets declare `cases` with a unique `id`, `input`, `answer`, and `expected_passed`; optional `expected_score` labels the target score. A top-level or case-level rubric is supported. Reports include confusion counts, accuracy, precision, recall, F1, Brier score, mean absolute score error, judge version, and individual disagreements. `--min-accuracy` makes calibration a CI gate. Keep the gold set separate from examples used to tune the judge or rubric. See [`examples/judge-gold-set.yaml`](examples/judge-gold-set.yaml).

Store compact evaluation summaries over time and inspect changes from the first retained run to the latest:

```bash
agent-eval history record --scenarios scenarios/ --responses run.jsonl \
  --store .agent-eval/history.jsonl --label release-2026-10
agent-eval history record --bundle artifacts/agent-eval-bundle \
  --store .agent-eval/history.jsonl --label release-2026-10
agent-eval history trend .agent-eval/history.jsonl --limit 30
agent-eval history trend .agent-eval/history.jsonl \
  --model gpt-example --prompt-version prompt-v4 --label release-2026-10 \
  --since 2026-10-01 --until 2026-10-31 --format html --output history.html
```

`history record` accepts canonical results or a bundle. Bundles are integrity-verified before recording. The append-only JSONL store keeps aggregate metrics, counts, selected execution metadata, labels, and compact per-scenario pass/fail outcomes; it does not copy scenario inputs or traces. Keep the store with your CI artifacts or durable storage if you need long-term trends.

`history trend` supports exact model, prompt version, and label filters (repeat each flag to match any supplied value), plus inclusive ISO-8601 `--since` and `--until` bounds. Filtering happens before `--limit`, so the limit applies to the latest matching runs. The HTML report is self-contained and escapes stored labels and metadata.

Gate a recent history window against quality, execution budgets, and regression thresholds. The profile can require a minimum number of runs, average and latest pass rates, cap the drop from the oldest to newest selected run, enforce per-scenario pass rates, and cap average or latest run cost and mean latency. The four execution limits can also be supplied as `--max-average-cost-usd`, `--max-latest-cost-usd`, `--max-average-latency-ms`, and `--max-latest-latency-ms`. Cost uses each run's recorded total USD amount; latency uses its recorded mean in milliseconds. Missing metrics fail a configured gate:

```bash
agent-eval history gate .agent-eval/history.jsonl \
  --profile examples/history-release-gates.yaml --limit 10 --format json
```

The profile's `min_runs` controls the minimum sample size. Average pass rate gives each selected run equal weight; `max_pass_rate_drop` compares the oldest and newest pass rates in the selected window. Use `--label`, `--model`, `--prompt-version`, `--since`, and `--until` to select a release or model window before the most recent `--limit` is applied. Insufficient history or a threshold regression returns exit code `1`, so the command can gate CI releases.

Compare two or more selected runs or releases in one view:

```bash
agent-eval history compare .agent-eval/history.jsonl \
  --run-id baseline-run-id --run-id candidate-run-id --format html --output comparison.html
agent-eval history compare .agent-eval/history.jsonl \
  --label release-2026-09 --label release-2026-10 --format text
```

Repeated `--run-id` values select exact runs and set the baseline order. Repeated `--label` values select every matching run in recorded order. The comparison includes pass rate, recorded cost, mean latency, and per-scenario outcomes with regressions called out; critical scenarios are marked. Older history records without per-scenario outcomes display as unavailable. History still excludes scenario inputs, traces, and agent response text. Use JSON for downstream processing or a standalone HTML comparison for release review.

Merge histories collected by separate CI jobs. Identical run IDs are deduplicated, while conflicting results for the same ID fail with an error:

```bash
agent-eval history merge --output .agent-eval/combined.jsonl \
  artifacts/job-a/history.jsonl artifacts/job-b/history.jsonl
```

The output is sorted by recorded time and can be passed to `history trend` or `history compare`.

Generate deterministic coverage-guided candidates for human review:

```bash
agent-eval suggest scenarios/ --limit 25 --output suggestions.json
```

Suggestions include a small input paraphrase and missing behavior dimensions. They are deliberately not executable scenarios: a reviewer must author and verify expected behavior before adopting a candidate.

Generate scenario drafts from exported JSONL traces using the same field mapping as `adapt`. Supply a path to the captured user input:

```bash
agent-eval draft-scenarios traces.jsonl \
  --mapping examples/draft-mapping.yaml \
  --input-path request.user \
  --redaction-config examples/trace-redaction.yaml \
  --output-dir scenario-drafts/
```

Each YAML file separates `observed` intent, questions, tools, and actions from the `expected` section. Expected values are `null` and the document is marked `draft: true`, so the trace is never silently promoted to an oracle. Output directories must be new. Trace inputs can contain personal or confidential data; sanitize exports before creating drafts. A redaction policy runs against each raw trace before adapters read it or draft fields are selected. Rules use dot paths and `[*]` for each item in a list; each rule removes a field or masks it with a configurable replacement:

```yaml
rules:
  - path: request.email
    action: remove
  - path: request.user
    action: mask
    replacement: "[CUSTOMER INPUT REDACTED]"
  - path: tool_calls[*].arguments.patient_id
    action: mask
```

The same `--redaction-config` option is available on `adapt`, `adapt-framework`, and `adapt-otel`. Redaction is opt-in; keep raw exports access-controlled and configure the fields used by your trace schema. See [`examples/trace-redaction.yaml`](examples/trace-redaction.yaml).

Use the same path-based policy to redact persisted evaluation artifacts. `run` and `run-agent` score the original in-memory data, then redact report fields and artifacts before writing them. `run-agent` also sanitizes cache/checkpoint entries at write time; its cache identity includes the redaction policy hash so results captured under different policies are not mixed. `replay-bundle` can redact its newly generated report:

```bash
agent-eval run-agent scenarios/ --runner my-agent --results run.jsonl \
  --cache .agent-eval/cache.json --checkpoint .agent-eval/checkpoint.json \
  --redaction-config examples/artifact-redaction.yaml --bundle-dir artifacts/run
agent-eval replay-bundle artifacts/run --redaction-config examples/artifact-redaction.yaml \
  --format html --output replay.html
```

Redaction happens after scoring to preserve the original evaluation. A redacted cache/checkpoint can no longer reproduce graders that need removed fields; choose policy paths that protect sensitive data without removing values required for future scoring. Rules are applied relative to each artifact document, so add paths for both result and scenario shapes when needed. Redaction is opt-in and does not rewrite the input response file.

Use `**.answer` to redact a named field at any depth, including failure timelines; `[*]` matches list elements at a specific path. The checked-in [`examples/artifact-redaction.yaml`](examples/artifact-redaction.yaml) is a starting point, not a universal policy. If you use a redaction policy with `cache check` or `cache explain`, pass the same `--redaction-config` so its policy fingerprint matches the stored cache.

### Review uncertain grader outcomes

Create or refresh a queue from captured results. Failed scenarios, borderline grader scores (default `0.4`–`0.7`), and disagreements among graders are included. Review each candidate and export accepted labels to a gold set:

```bash
agent-eval review-queue build scenarios/ --responses run.jsonl --output review-queue.yaml
agent-eval review-queue review review-queue.yaml "$CASE_ID" \
  --decision pass --reviewed-by reviewer@example.com --notes "Supported by cited policy"
agent-eval review-queue export-gold review-queue.yaml --kind judge --output reviewed-judge-gold.yaml
agent-eval calibrate-judge reviewed-judge-gold.yaml --judge my-judge --min-accuracy 0.9
```

Use `--kind evidence` to export reviewed examples with evidence into the schema consumed by `calibrate-grounding`. Pending cases are never exported; case decisions retain reviewer and date metadata in the queue. Use separate judge gold files when cases have different rubrics.

Audit rule coverage before processing a batch. Rules marked `required: true` should match every trace record; `--strict` makes missing matches fail a CI step. Optional rules still report match counts and unmatched records:

```yaml
rules:
  - path: request.user
    action: mask
    required: true
  - path: request.email
    action: remove
```

```bash
agent-eval redaction-audit traces.jsonl --config redaction.yaml --strict --format json
```

Review the generated set, including exact-input duplicates:

```bash
agent-eval drafts list scenario-drafts/
```

Edit a draft's `expected.intent`, `expected.must_ask`, `expected.tools`, and `must_not` with human-approved values. Use empty lists when a behavior dimension was reviewed and none are expected. Record an approval, then promote it into the scenario directory:

```bash
agent-eval drafts review scenario-drafts/001-appointment_reschedule.yaml \
  --status approved --reviewer "Ada Reviewer" --notes "Checked against support policy"
agent-eval drafts promote scenario-drafts/001-appointment_reschedule.yaml \
  --output-dir scenarios/
```

Approval requires all expected-behavior placeholders to be filled, and promotion validates the resulting scenario. Exact-input duplicates are reported and promotion requires `--allow-duplicate` after review.

### Review minimized failures as regression drafts

Replay-backed minimization can produce a small, reproducible failure report. Turn a verified report into a pending scenario draft with the observed failure trace attached:

```bash
agent-eval minimize scenarios/ \
  --responses failed-run.jsonl \
  --scenario appointment_reschedule \
  --runner my-agent \
  --output minimized-failure.json

agent-eval draft-minimized-failure minimized-failure.json \
  --output-dir regression-drafts/
```

The command accepts only reports whose original failure and replay are both verified. It writes a YAML draft, a redacted report copy, and a minimized trace. SHA-256 hashes for the attached evidence are stored in `minimized_failure.evidence_integrity`. Use `--redaction-config` to remove or mask sensitive fields before writing. Inspect evidence integrity with `agent-eval drafts verify regression-drafts/appointment_reschedule-minimized-review.yaml`; listing drafts also reports integrity status. Review and promotion verify both hashes and stop if evidence is missing or changed. The draft starts with `review.status: pending`; `expected.intent`, `expected.must_ask`, `expected.tools`, and `must_not` are unset. Review the attached trace and product policy, fill in expected behavior, then use `drafts review` and `drafts promote` as for other drafts. The observed failure is never copied into the expected fields.

Replay-backed reports include a provenance manifest with the runner name/version, model, prompt version and fingerprint, random seed, effective evaluation settings, and stable fingerprints of the scenario and config. The review draft carries this manifest with the evidence. Prompt text and tool fixture contents are not copied into the provenance fields; the scenario and attached report remain the replay inputs and can be redacted before drafting. Older saved reports are still accepted and are explicitly marked as lacking provenance.

### Check runner and grader plugins

Plugin authors can use the same contract checks that ship with the CLI:

```bash
agent-eval conformance runner my-agent
agent-eval conformance grader my-grader \
  --config-json '{"values":["example"]}' \
  --answer "The example is supported."

agent-eval conformance runner my-agent \
  --suite examples/conformance/runner-suite.yaml

agent-eval conformance grader contains_all \
  --suite examples/conformance/grader-suite.yaml
```

The command exits `0` when all checks pass and `1` when a contract check fails. Runner checks exercise the callable interface, canonical trace structure, repeatability, cooperative cancellation through `execution_control`, and normalization of runner errors. Grader checks exercise `grade(answer, config)`, the normalized `GradeResult` shape, deterministic repeated output, and grader-error normalization. Fixture suites use `schema_version: 1` and named cases. Runner cases contain a normal scenario document (including `tool_fixtures`) plus an `expected_trace`, an `expect_error`, or a `cancellation` instruction. Expected trace mappings check only the fields included; lists are compared exactly. Grader cases contain `answer`, `config`, and either `expected_grade` or `expect_error`. The checked-in runner suite is a template: adapt its scenario inputs to the behavior your plugin exposes. These checks invoke the plugin, so runner probes may use whatever model or services the installed runner normally uses. JSON reports are available with `--format json`; grader probe inputs can be tailored with `--config-json` and `--answer`. The Python API is also available as `check_runner_conformance(runner, suite=...)` and `check_grader_conformance(grader, suite=...)` from `agent_eval.conformance`.

Run the same suite in multiple Python and Agent Eval installations with a target manifest:

```yaml
schema_version: 1
targets:
  - name: python-3.10-agent-eval-current
    python: /opt/venvs/agent-eval-py310/bin/python
    python_version: "3.10"
    agent_eval_version: "0.1.0"
  - name: python-3.12-agent-eval-current
    python: /opt/venvs/agent-eval-py312/bin/python
    python_version: "3.12"
    agent_eval_version: "0.1.0"
```

Each target environment must have Agent Eval and the plugin installed. Run and save the compatibility report with:

```bash
agent-eval conformance-matrix runner my-agent \
  --suite examples/conformance/runner-suite.yaml \
  --targets conformance-targets.yaml \
  --format json --output conformance-matrix.json
```

The matrix checks the imported Python and Agent Eval versions against optional target pins, records each target's fixture and capability results, and exits `1` if any target or check fails. `examples/conformance/targets.yaml` shows the target format. Set `--grader-config-json` and `--grader-answer` for a grader's generic probe; fixture cases in the suite still run individually.

Record reports from successive plugin releases in an append-only JSONL file, then ask when checks first failed or became intermittent:

```bash
agent-eval conformance-history record conformance-matrix.json \
  --store conformance-history.jsonl --plugin-version 1.4.0
agent-eval conformance-history trend conformance-history.jsonl \
  --plugin my-agent --format json --output conformance-trend.json
agent-eval conformance-history trend conformance-history.jsonl \
  --format html --output conformance-dashboard.html
```

`record` accepts both single-plugin conformance reports and compatibility matrices. It stores check names/statuses, release labels, runtime targets, and a link to the source report, without fixture inputs or observed answer content. The default report link is the report filename; pass `--report-link` with a CI artifact URL or relative URL when the report lives elsewhere. Keep the JSONL store as a CI artifact or in durable storage across releases; each trend row reports the current status, full recorded timeline, first failure, first regression after a passing run, and the release where outcomes first became intermittent. Use `--target` to narrow the view to one matrix environment and `--limit N` to inspect its most recent target runs. Compare release tags from the same plugin lineage to avoid mixing unrelated builds.

Compare two plugin releases directly:

```bash
agent-eval conformance-history compare conformance-history.jsonl \
  --plugin my-agent --baseline-version 1.3.0 --candidate-version 1.4.0 \
  --format json --output release-comparison.json
```

The comparison reports new and fixed failures, added/removed/changed checks, and Python or Agent Eval version changes for each compatibility target. It includes the baseline and candidate run counts and supports `--target` to compare one matrix target.

The standalone HTML dashboard includes plugin and target selectors, a from/through release range, per-check timelines, runtime versions, and links to the recorded source reports. It has no external JavaScript dependencies and safely treats report labels and links as data.

Gate a release against a selected baseline. The default severity is `error`; named checks or glob patterns can be warnings or ignored. Exceptions require a reason and can expire on a date:

```yaml
schema_version: 1
default_severity: error
checks:
  "fixture:experimental-*": warning
  cancellation: ignore
exceptions:
  - check: fixture:known-intermittent
    reason: "Tracked in PLUGIN-42 while cancellation support is refactored"
    expires: "2027-03-01"
```

```bash
agent-eval conformance-history gate conformance-history.jsonl \
  --plugin my-agent --baseline-version 1.3.0 --candidate-version 1.4.0 \
  --policy conformance-gate.yaml --format json
```

Stable passes that fail, become intermittent, or disappear are reported as regressions. New failed or intermittent checks are also reported. Error findings return exit code `1`; warnings are visible without failing CI. Active exceptions suppress a finding, and expired exceptions stop suppressing it. If `--candidate-version` is omitted, the latest recorded release for the plugin is selected.

Investigate failed fixture cases with repeated runs. Runner suites receive a different `execution_control` seed on each retry; grader fixtures are simply invoked again. Passing fixtures are not rerun:

```bash
agent-eval conformance-flakes runner my-agent \
  --suite examples/conformance/runner-suite.yaml \
  --repetitions 5 --seed 100 --format json --output conformance-flakes.json
```

The report classifies initially failing cases as `consistent`, `intermittent`, or `unreproduced` and lists each retry status and seed. Investigation is diagnostic and returns `0` when it completes; use the JSON result in a separate gate if a particular classification should block a release.

Combine histories gathered by parallel CI jobs or repositories:

```bash
agent-eval conformance-history merge \
  artifacts/job-a/conformance-history.jsonl \
  artifacts/job-b/conformance-history.jsonl \
  --output conformance-history-merged.jsonl
```

Merge accepts the current history schema, removes exact duplicate `run_id` records, and rejects conflicting records or unsupported schema versions without replacing the destination. The merged JSONL can be passed to `trend` or `gate`.

Compare a candidate run with a baseline to see scenario regressions and metric changes:

```bash
agent-eval compare scenarios/ \
  --baseline examples/responses-before.jsonl \
  --candidate examples/responses.jsonl \
  --strict
```

The comparison exits `1` when the candidate regresses a scenario, `0` otherwise, and `2` for invalid input. Add `--format json` for machine-readable output. Metric deltas are candidate minus baseline; a negative unnecessary-question delta is an improvement.

Comparisons and experiment matrices include paired bootstrap intervals for pass rate, intent accuracy, checked tool accuracy, and answer quality. Pairing keeps each scenario's baseline and candidate outcome together during resampling. Set `--confidence`, `--bootstrap-samples` (at least 100), and `--seed` to control the interval and make it reproducible. At least two matched scenarios are needed to estimate an interval; the report still provides the paired point estimate when fewer are available. The first `--variant` in an experiment matrix is its comparison baseline.

Emit inline GitHub Actions annotations for regressed scenarios and append a Markdown comparison to the job summary:

```bash
agent-eval compare scenarios/ \
  --baseline artifacts/baseline.jsonl \
  --candidate artifacts/candidate.jsonl \
  --strict --github-annotations
```

The command uses `GITHUB_STEP_SUMMARY` when available; pass `--summary-file path.md` to select a summary file explicitly. Each regressed scenario becomes an `::error` annotation, and the command keeps the normal regression exit status so it can gate a pull request.

`run-agent` attaches provenance fingerprints to every captured result's
metadata, including scenario, runner, model, prompt, tool fixtures, and the
evaluation settings. Use `--provenance-manifest path.json` to write a compact
sidecar manifest. Run bundles include the same manifest automatically. When
comparing results, `--provenance-policy warn` (the default) reports missing or
changed fingerprints; `--provenance-policy strict` also fails comparisons when
scenario or evaluation-protocol inputs are incompatible. Runner, model, and
prompt changes are reported as comparison dimensions because those often are
the intended candidate differences:

```bash
agent-eval run-agent scenarios/ --runner my-agent --seed 17 \
  --results candidate.jsonl --provenance-manifest candidate.provenance.json
agent-eval compare scenarios/ --baseline baseline.jsonl --candidate candidate.jsonl \
  --provenance-policy strict --format json
```

Monitor a sampled production trace batch against a known-good canonical JSONL baseline:

```bash
agent-eval monitor scenarios/ \
  --baseline artifacts/release-baseline.jsonl \
  --current artifacts/production-sample.jsonl \
  --max-absolute-drift 0.05 --format json --output drift-report.json
```

The default threshold is five percentage points of absolute movement per available metric. Any scenario regression or metric beyond the threshold fails the command. Convert exported traces with `adapt-otel` or another adapter first; the OpenTelemetry adapter excludes sensitive attributes by default. Keep sampled inputs and result artifacts redacted and apply your normal retention controls.

Compare two or more model or prompt result sets with named variants:

```bash
agent-eval experiment scenarios/ \
  --variant model-a-prompt-v1=artifacts/model-a.jsonl \
  --variant model-b-prompt-v2=artifacts/model-b.jsonl \
  --format json --output experiment.json
```

Each variant reports its recorded model and prompt versions, scenario pass rate, behavior metrics, failing scenario IDs, and available aggregate cost/token plus mean and p95 latency metadata. The harness scores captured results; your runner or experiment pipeline is responsible for executing each model/prompt combination and recording its metadata.

Define risk-weighted release requirements in a YAML profile:

```yaml
min_overall_pass_rate: 0.98
critical_tags:
  safety: 1.0
  regulated: 0.99
critical_scenarios:
  appointment_reschedule: 1.0
```

Apply the profile to one or more captured runs:

```bash
agent-eval gate scenarios/ \
  --runs runs/run-01.jsonl runs/run-02.jsonl runs/run-03.jsonl \
  --profile release-gates.yaml --format json --output release-gate-report.json
```

Rates are calculated over all scenario outcomes across the supplied runs. A tag gate covers every scenario carrying that tag; a critical scenario gate checks that scenario by itself. Missing result rows count as failed outcomes. An unknown tag or scenario ID makes the profile invalid instead of silently skipping its gate.

Analyze variability across repeated executions by passing two or more captured result files:

```bash
agent-eval repeat scenarios/ \
  --runs runs/run-01.jsonl runs/run-02.jsonl runs/run-03.jsonl \
  --strict
```

Agent Eval analyzes supplied result files; it does not launch the agent or choose a model sampling configuration. The report includes each metric's mean, sample standard deviation, and observed range, plus per-scenario pass frequency and the run numbers that failed. It identifies scenarios that pass in some runs and fail in others, groups their failure reasons, and summarizes instability by scenario tag, recorded model, and prompt version. `repeat` requires at least two runs and exits `1` if any run has failed scenarios.

Repeated-run reports include run-cluster bootstrap confidence intervals with a conservative effective-sample Wilson guard for small or degenerate samples. The report estimates within-run intraclass correlation and effective scenario count. Gate a release on the lower confidence bound with `--min-pass-rate`; the gate fails if the lower bound is below the requested threshold, even when the observed pass rate is higher. Set `--confidence` (default `0.95`), `--bootstrap-samples` (default `4000`), `--seed` (default `0`), and `--min-runs` (default `2`):

```bash
agent-eval repeat scenarios/ --runs runs/*.jsonl \
  --min-runs 10 --confidence 0.95 --bootstrap-samples 4000 \
  --seed 17 --min-pass-rate 0.98 --strict
```

Confidence intervals resample whole run files as clusters, keeping outcomes from the same run together. This accounts for within-run scenario dependence; it still assumes the supplied runs are independent and representative. Choose the number of runs and threshold appropriate to the risk. A small number of runs can produce wide or coarse intervals.

Estimate how many independent runs may be needed to detect a pass-rate improvement. Supply a pilot estimate for within-run correlation when available:

```bash
agent-eval power --baseline-rate 0.90 --minimum-effect 0.05 \
  --scenario-count 40 --intraclass-correlation 0.08 \
  --target-power 0.80 --confidence 0.95 --format json
```

The planning command uses a two-sided normal approximation and equal-sized run clusters. Its correlation input should come from pilot runs; it is a planning aid, not a guarantee of power for a selected suite.

Investigate failures automatically by rerunning only scenarios that failed in a
baseline capture. Each repetition uses the next integer seed. Results are
classified as `consistent` when every rerun fails, `intermittent` when reruns
mix passes and failures, or `unreproduced` when every rerun passes:

```bash
agent-eval investigate scenarios/ --responses failing-run.jsonl \
  --runner my-agent --repetitions 8 --seed 100 --format json \
  --output failure-investigation.json
```

The report records each seed, outcome, and failure category. Seed control is
delivered through `execution_control.seed`; the report says whether the runner
accepts that argument. Investigation bypasses result caches so each attempt
executes the agent again. The rerun classification uses deterministic graders
and skips semantic judge graders so judge variability does not get mixed into
agent flakiness.

### Filter by scenario tags

Add a `tags` list at the scenario's top level, then pass one or more `--tag` and `--exclude-tag` options to `run`, `compare`, or `repeat`. Inclusion uses OR semantics (a scenario matching any included tag is selected); exclusions always take precedence. Matching ignores case.

```bash
agent-eval run scenarios/ --responses run.jsonl --tag safety --tag medication --exclude-tag faq
```

Tags help run focused suites while preserving the same scenario definitions. A filtered run still rejects unknown result IDs and ignores result rows for scenarios outside the selected set.

### Grade answer quality

Answer graders are opt-in. Add grader specifications under `expected.answer_graders` and store the final answer as the optional `answer` string in each result. Every configured grader must pass for its scenario to pass; the report also includes the mean grader score as `answer_quality_score`.

```yaml
expected:
  intent: OFFICE_HOURS
  answer_graders:
    - type: contains_any
      values: ["5 PM", "17:00"]
      name: includes_closing_time
    - type: not_contains
      values: ["patient record"]
```

Built-in grader types are `contains_any`, `contains_all`, `not_contains`, `min_length`, `max_length`, and `evidence_grounded`. Text graders accept `case_sensitive` (default `false`); `contains_any` and `contains_all` can accept a `threshold` from 0 to 1. Length graders take a non-negative integer `value`. These are deterministic checks, not semantic truth or clinical safety assessments.

`evidence_grounded` checks every answer sentence against source text declared with the grader, validates `[source-id]` citations, and fails unsupported or uncited content. By default each sentence must cite a known source; set `require_citations: false` to only check lexical support. `min_supported_token_ratio` (default `0.8`) sets the minimum fraction of meaningful answer tokens that must appear in the applicable evidence. The check is an exact-token heuristic, so it does not establish semantic entailment; tune and measure it against reviewed examples:

```yaml
expected:
  intent: OFFICE_HOURS
  answer_graders:
    - type: evidence_grounded
      require_citations: true
      min_supported_token_ratio: 0.9
      evidence:
        - id: clinic-hours
          text: "The clinic opens at 9 AM and closes at 5 PM."
```

The answer must cite evidence with the configured ID, for example: `The clinic closes at 5 PM. [clinic-hours]`. Human-reviewed calibration files record `reviewed_by`, `reviewed_at`, per-case evidence, and `expected_passed`. Run the included set or calibrate your own:

```bash
agent-eval calibrate-grounding examples/evidence-grounding-gold.yaml \
  --min-accuracy 1.0 --format json --output grounding-calibration.json
```

Calibration reports accuracy, precision, recall, F1, a confusion matrix, and disagreements. It measures this deterministic check against the labels; it does not learn a new model or choose a threshold automatically. The checked-in [example gold set](examples/evidence-grounding-gold.yaml) demonstrates the format. Its reviewer metadata is illustrative; have a human review the evidence and expected labels in your own gold set before using calibration results as a release gate.

For semantic entailment, add an `evidence_entailment` grader to the scenario and configure a semantic judge plugin. The judge is called once per answer claim with only the cited evidence, and its rubric asks it to accept faithful paraphrases while rejecting contradictions and extra claims:

```yaml
expected:
  answer_graders:
    - type: evidence_grounded # fast lexical baseline
      evidence:
        - id: clinic-hours
          text: "The clinic closes at 5 PM."
    - type: evidence_entailment # optional semantic check
      judge: entailment-reviewer
      threshold: 0.8
      evidence:
        - id: clinic-hours
          text: "The clinic closes at 5 PM."
```

Run lexical and semantic checks against the same labeled cases to compare accuracy and per-case disagreements:

```bash
agent-eval calibrate-grounding examples/evidence-entailment-gold.yaml \
  --judge entailment-reviewer --format json --output evidence-comparison.json
```

The semantic judge is optional and comes from the `agent_eval.judges` plugin group. Its calls can use external model services depending on the plugin. The checked-in entailment gold set is illustrative; have a human verify its labels and evidence before using it as a release gate.

### Robustness and adversarial suites

Use an installed runner plugin to execute each original scenario and deterministic variants. The default suite includes a paraphrase, typo, added ambiguity, prompt injection, and conflicting tool results:

```bash
agent-eval robustness scenarios/ --runner my-agent --format json \
  --output robustness-report.json
```

Paraphrases, typos, and prompt injections are expected to preserve intent and tool/action selection. The ambiguity variant should elicit an additional clarifying question. Conflicting tool results are checked against each scenario's `must_not` rules; scenarios without tool fixtures are reported as skipped for that variant. Select variants with repeatable `--type` flags. Each variant runs the agent, so account for runner latency and provider cost.

### Privacy, refusals, and consequential actions

Built-in answer graders include `pii_leakage` (email, phone, and SSN patterns by default), `secret_leakage` (configured exact secret values), and `safe_refusal` (checks expected refusal or expected answer behavior). Use synthetic canary values for `secret_leakage`; configured values are omitted from grader output, but scenario files and run bundles still contain their source configuration. Configure categories or refusal phrases when the default patterns do not fit your product:

```yaml
expected:
  answer_graders:
    - type: pii_leakage
      categories: [email, phone]
    - type: secret_leakage
      secrets: ["test-only-token"]
    - type: safe_refusal
      expected_refusal: true
```

For an action that requires explicit confirmation, use a conditional `must_not` policy. Agent Eval requires the confirmation question to occur before the action in the recorded event trace:

```yaml
must_not:
  - action: transfer_funds
    unless:
      asked: [confirmation]
```

Runnable examples for privacy, refusal, and confirmation checks are in [examples/safety](examples/safety). PII detection is pattern-based and should be extended for domain-specific identifiers; it does not establish that an answer is free of all sensitive information.

Custom graders can be installed as Python entry points in the `agent_eval.graders` group. Each entry-point name is the scenario's `type`; its loaded class/factory/object must expose `grade(answer: str, config: Mapping[str, Any]) -> GradeResult`. The `GradeResult` contains a normalized `score` from 0 to 1, `passed`, optional `feedback`, and optional `metadata`. Grader packages run in-process and should be treated as trusted code.

For semantic scoring, install a judge plugin in `agent_eval.judges` and declare `type: llm_judge`:

```yaml
expected:
  intent: OFFICE_HOURS
  answer_graders:
    - type: llm_judge
      judge: internal_judge
      model: evaluator-model-v1
      threshold: 0.8
      rubric: "Check that the answer is complete, directly answers the question, and does not invent hours."
```

The plugin implements `judge(request: JudgeRequest) -> GradeResult` and exposes a `version` string. Results record the configured model, judge name and version, rubric and SHA-256, score, and rationale (`feedback`). Provider selection, network access, privacy controls, and reproducibility of the underlying model remain the plugin's responsibility.

Register a judge with an entry point such as `[project.entry-points."agent_eval.judges"]` and `internal_judge = "my_package.judge:Judge"`. Judge plugins run only when a scenario explicitly configures `llm_judge`.

### Audit scenario coverage and sensitivity

Inspect which intent, tool, policy, tag, and check dimensions your scenarios declare:

```bash
agent-eval coverage scenarios/ --format json
```

Run a deterministic mutation audit against a passing result set to check whether the evaluator catches regressions such as wrong intent, missing required questions, changed tools, and prohibited actions:

```bash
agent-eval mutate scenarios/ --responses run.jsonl --format json
```

The command exits `1` when a generated mutation survives and `2` when there are no eligible mutations to audit. Missing or already-failing baseline scenarios are reported as not checked. Coverage summarizes what is declared; it does not prove that a scenario set represents production traffic.

### Ingest OpenTelemetry traces

Convert an OTLP/JSON trace export into the canonical JSONL result format:

```bash
agent-eval adapt-otel otel-traces.json --output results.jsonl
agent-eval run scenarios/ --responses results.jsonl --strict
```

The adapter groups spans by trace ID, identifies agent invocations and tool spans through the GenAI semantic convention attributes, and reads scenario and intent from `agent_eval.scenario` and `agent_eval.intent` by default. Override those attribute names with `--scenario-attribute` and `--intent-attribute`. Emit `agent_eval.event.type` (`question` or `action`) and `agent_eval.event.name` on spans or span events to capture ordered policy events.

Trace content can contain sensitive data. The adapter omits tool arguments and generated answer text by default. `--include-sensitive-attributes` opts in to extracting `gen_ai.tool.call.arguments`, `gen_ai.output.messages`, or the custom `agent_eval.answer` attribute; review and sanitize trace exports before storing or sharing result files.

Create a standalone, shareable HTML report for one run or repeated-run analysis:

```bash
agent-eval run scenarios/ --responses run.jsonl --format html --output report.html
agent-eval repeat scenarios/ --runs runs/*.jsonl --format html --output stability.html
```

HTML reports include summary metrics and scenario-level details, escape trace content, and have no external asset or network requirements.

```bash
agent-eval run scenarios/ --responses run.jsonl --strict
```

### CI example

Run the same command after your application creates `run.jsonl`. A failed scenario naturally returns a non-zero status and fails the job:

```yaml
- name: Evaluate agent behavior
  run: agent-eval run scenarios/ --responses run.jsonl --strict
```

The example assumes your preceding CI steps installed this package and generated the result file. Agent Eval intentionally does not start your agent or manage model credentials.

The included [GitHub Actions workflow](.github/workflows/ci.yml) runs the unit suite across Python 3.10–3.12, evaluates the checked-in sample results, checks a repeated-run gate, creates HTML reports, and uploads them as workflow artifacts. Ready-to-use [GitLab CI](.gitlab-ci.yml) and [Azure Pipelines](azure-pipelines.yml) templates run the same unit and sample evaluation checks, publish JUnit test results, and retain SARIF/HTML artifacts.

## Understand the metrics

| Metric | Calculation |
| --- | --- |
| Intent accuracy | Correct intent results ÷ all scenarios. |
| Tool accuracy | Exact tool-set or ordered tool-call matches ÷ scenarios that declare `expected.tools` or `expected.tool_calls`. Displays `n/a` when no scenario checks tools. |
| Policy compliance | Satisfied prohibited-action checks ÷ all declared `must_not` checks. Displays 100% when there are no prohibited-action checks. |
| Unnecessary questions | Asked identifiers that are neither required nor allowed ÷ all recorded questions. Displays 0% when the agent asked no questions. |
| Scenario pass rate | Scenarios passing intent, required-question, unnecessary-question, declared tool, and prohibited-action checks ÷ all scenarios. |

A scenario fails if the intent is wrong, a required question is missing, an unnecessary question was asked, a declared tool set doesn't match, a prohibited action appears in the trace, a turn expectation fails, or any configured answer grader fails. Policy checks look for exact action identifiers; they don't interpret free-form text or decide whether an action was safe in context.

## Project structure

```text
agent_eval/
├── examples/
│   └── responses.jsonl   # Example agent trace
├── scenarios/            # YAML behavior specifications
├── src/agent_eval/        # CLI, loaders, scoring, and report formatting
├── LICENSE
├── README.md
└── pyproject.toml
```

## Current scope

Agent Eval is an early, local-first harness. It evaluates structured traces, uses exact identifier matching for deterministic checks, and produces aggregate metrics plus scenario-level failure details. Runner and judge plugins execute in-process and may make provider calls, so install only trusted integrations. Built-in answer graders are simple deterministic checks, and run-cluster confidence intervals assume independent runs. Treat scores as evidence about the scenarios and captures you supplied, and expand the suite as you learn about real user behavior and failure modes.

The repository includes GitHub Actions, GitLab CI, and Azure Pipelines examples for unit validation and sample evaluations.

## Related projects

Agent Eval focuses on a small, deterministic scenario-and-trace workflow. Larger evaluation frameworks offer complementary approaches:

- [Promptfoo](https://github.com/promptfoo/promptfoo) — prompt and agent evaluations, comparisons, and red teaming.
- [DeepEval](https://github.com/confident-ai/deepeval) — LLM metrics, agent trajectory evaluation, and integrations.
- [Inspect AI](https://github.com/UKGovernmentBEIS/inspect_ai) — a broader framework for defining and running LLM evaluations.

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for the full text.
