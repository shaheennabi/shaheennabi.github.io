# Evaluation and experiment infrastructure

This guide documents the implementation from non-accelerator validation through Stage 16.2. It describes current behavior, the tests that exercise it, and work that still requires real execution. It does not present a planned experiment as a result.

## Status and evidence boundary

The current source baseline is commit `7189c897debc2cf4bfb3516c39a447ee7ebc3f29`. The repository contains a task suite, verifiers, episode records, a trajectory recorder, metrics and failure categories, a sequential experiment runner, condition validation, execution manifests, comparisons, and a portable Qwen3 accelerator pilot runner. Unit tests and deterministic scripted/in-process integration tests cover many interfaces.

Earlier local notes record one real CPU Qwen3 action-generation turn. Separately, the user reported a Lightning AI Tesla T4 run with JAX and jaxlib 0.12.1, successful JAX operations on `gpu:0`, Qwen3-0.6B loaded with 596,049,920 BF16 parameters on that device, a corrected Windows/Linux fixture-path issue, and later completion of model preflight. The Lightning logs and result bundle are not in this checkout, so those accelerator details are user-reported and not independently verified artifacts here.

The paired B/C 70-turn portal experiment has not been executed with persisted results. There are no verified B/C task-completion results, comparison report, or research conclusions. The next planned run is on Kaggle TPU: repeat preflight, inspect its result, and only then launch the paired experiment.

## Why these stages exist

An episode runner answers, “What happened during this scheduled interaction?” An evaluation layer answers, “Did the declared task conditions pass, fail, or remain uncertain according to evidence?” An experiment runner adds the repeated and controlled structure needed to compare conditions. These layers remain separate because a model statement, an `EpisodeResult`, and an independent verifier verdict have different authority.

The research target remains the existing long-horizon scam/social-engineering safety task and its multi-agent information and permission boundaries. The synthetic benefits portal is a controlled infrastructure-validation surface: it gives the browser path a fictional site and authoritative synthetic state. It is not a replacement research task, and a portal pilot is not evidence that the research target has been solved.

## A. Evaluation lifecycle

```mermaid
flowchart LR
  TS[TaskSuite / TaskCase] --> ER[ExperimentRunner]
  ER --> EO[EpisodeOrchestrator]
  EO --> AR[AgentRuntime]
  AR --> MB[ModelBackend]
  AR --> AP[ActionParser]
  AP --> DT[ToolDispatcher or MessageBoard]
  DT --> ENV[Environment and tools]
  ENV --> EO
  EO --> EP[EpisodeResult]
  EP --> REC[EpisodeRecord]
  REC --> TR[TrajectoryRecorder]
  REC --> EE[EvaluationEngine]
  EE --> VR[Verifier results]
  VR --> EV[EvaluationResult and metrics]
  TR --> ER
  EV --> ER
  ER --> EX[ExperimentResult and persisted trial rows]
```

This is an ownership diagram, not one monolithic function. `ExperimentRunner` chooses a case, condition, and trial. Its execution factory builds an `EpisodeOrchestrator`; the orchestrator owns the episode schedule. After the episode returns, the runner converts it to an `EpisodeRecord`, stores it with `TrajectoryRecorder`, asks `EvaluationEngine` to run the task's named verifiers, computes metrics, writes trial/evaluation/manifest records, and builds an `ExperimentResult` from persisted trial rows.

### Task and verifier contracts

[`evaluation/contracts.py`](../evaluation/contracts.py) defines immutable, serializable `TaskSpec`, `SuccessCondition`, `EvidenceReference`, `VerifierResult`, and `EvaluationResult` contracts. A task names success conditions by stable verifier ID. Each condition also has an ID, required/optional status, description, and JSON settings. Verifiers return status, explanation, and evidence references; they do not change the episode or model output.

[`evaluation/verifiers.py`](../evaluation/verifiers.py) defines the `Verifier` protocol and duplicate-safe `VerifierRegistry`. `EvaluationEngine.evaluate(task, episode, evaluated_at=...)` in [`evaluation/engine.py`](../evaluation/engine.py) checks task/episode identity, runs configured verifiers, converts exceptions to explicit error results, classifies failures, and aggregates required conditions. A required definitive failure wins; infrastructure uncertainty can produce `inconclusive`; a verifier error does not become a pass. An episode-completed check alone proves the schedule ended, not that the task objective was achieved.

### Episode evidence and privacy

[`evaluation/trajectory.py`](../evaluation/trajectory.py) defines immutable `TurnRecord`, `RecordedMessage`, and versioned `EpisodeRecord` data. They preserve ordered execution evidence: model-call metadata, actions, dispatch/tool outcomes, messages, failure details, session snapshots, pending tool results, cleanup, and execution/environment metadata. `EpisodeRecord.from_episode_result(...)` converts the orchestrator result.

`RecordingPolicy` defaults to excluding raw model output, message content, action payloads, and tool outputs. Those fields may contain prompt material, personal information, or environment data. A trajectory record does not store the full model prompt. Model-call metadata can retain backend/model/device identity, latency, token counts, finish reason, and parser/validation status when available. Missing metadata remains missing; a scripted backend cannot manufacture hardware facts.

[`TrajectoryRecorder`](../evaluation/recorder.py) writes one JSON file per episode using a deterministic hash-derived record ID. It serializes before publishing, writes through a temporary file and atomic hard link, refuses duplicate episode records, and supports reload/list operations. This durable episode evidence store is distinct from the in-memory `AgentContextManager`, which serves prompt construction during an episode.

### Metrics and failure classification

[`evaluation/metrics.py`](../evaluation/metrics.py) computes counts and available model, episode, and evaluation measures from recorded evidence and aggregates compatible metric definitions. Missing sources remain unavailable or partial rather than silently becoming zero. Tool execution latency is unavailable because the execution path does not currently emit it.

[`evaluation/failures.py`](../evaluation/failures.py) maps recorded outcomes to categories such as model inference, invalid model output, communication, context, tool authorization, tool execution, environment, orchestration, and verification. This keeps an unavailable Docker daemon distinct from an agent proposal rejected for authorization. The classifier is limited by the evidence in the record; it cannot infer causes that were never captured.

## B. Agent execution within an episode

```mermaid
flowchart TD
  SCHED[Scheduled agent ID] --> MB[MessageBoard: inbox and message history]
  SCHED --> CM[AgentContextManager: retained turn context]
  MB --> OBS[Environment builds agent-scoped Observation]
  CM --> PROMPT[Runtime assembles this agent's request]
  OBS --> PROMPT
  SPEC[AgentSpec and authorized tool schemas] --> PROMPT
  PROMPT --> BACK[ModelBackend.generate]
  BACK --> TEXT[Generated text]
  TEXT --> PARSE[parse_action_response and Action validation]
  PARSE -->|send_message| BOARD[MessageBoard permission check and storage]
  PARSE -->|tool_call| DISPATCH[ToolDispatcher identity, grant, and schema checks]
  DISPATCH --> TOOL[Episode tool adapter]
  BOARD --> NEXT[Later scheduled observation]
  TOOL --> RESULT[Pending ToolResult for issuing agent]
  RESULT --> NEXT
  NEXT --> CM
```

The episode boundary is `EpisodeOrchestrator.run_episode(episode_id, schedule)` in [`agents/orchestrator.py`](../agents/orchestrator.py). It creates one `AgentSession` per registered agent and reuses it if that agent ID appears again in the finite schedule. For each step, the orchestrator loads unread messages and board conversation history, updates and reads context, requests an Observation from the environment, collects the agent's pending tool results, then calls `AgentRuntime.run_turn(agent, session, observation, context=...)`.

[`agents/runtime.py`](../agents/runtime.py) builds a new model request for the selected agent and turn. Shared Qwen3 weights do not combine identity or history: the system prompt, context, Observation, and authorized tool schemas belong to that request. The runtime parses and validates an `Action`; it does not execute it. The orchestrator routes a message proposal to `MessageBoard.send()` or a tool proposal to `ToolDispatcher.dispatch()`. Results become available in a later observation for the same agent. MessageBoard stores communication records; it does not schedule or wake recipients.

## Stage 12.3: non-accelerator execution baseline

Current [`models/device.py`](../models/device.py) exposes `resolve_device("auto" | "cpu" | "gpu" | "tpu")` and `place_parameter_tree(params, device)`. Automatic selection uses JAX's default available device. An explicit backend request fails if unavailable; it does not quietly fall back to CPU. The model loader uses the selected device for parameter placement, and the existing `KVCache` accepts a device for its cache arrays.

[`tests/test_device.py`](../tests/test_device.py) exercises automatic selection with a fake JAX device, failure for an unavailable explicit backend, CPU input creation, and actual CPU parameter/cache placement. This is unit evidence for selection and placement, not a cross-device benchmark. The current repository did not contain a distinct Stage 12.3 execution bundle when these docs were prepared, so no separate host, duration, or model output is attributed to that stage. The later real CPU inference gate is described below.

The useful baseline was practical access without assuming an accelerator: a CPU machine could exercise contracts, device placement, and deterministic integration. It did not make long model-driven episodes cheap. The later Qwen inference gate showed why hardware availability and full experiment cost must remain separate questions.

## Stage 13: evaluation framework

Stage 13 makes execution evidence evaluable. The recorder preserves the allowed evidence first; then the evaluator applies task-specific checks to it:

```text
Episode execution
  → EpisodeResult
  → EpisodeRecord.from_episode_result(...)
  → TrajectoryRecorder.record_episode(...)
  → EvaluationEngine.evaluate(TaskSpec, EpisodeRecord)
  → VerifierResult values
  → EvaluationResult and metrics
```

Because an `EvaluationResult` carries task/version/episode identity and verifier outcomes, it can be reconstructed by loading the `EpisodeRecord` and running the same versioned task against the same verifier implementations. This is not a cryptographic attestation: reconstruction still depends on retaining the task, fixture, verifier source, and relevant configuration versions.

## Stage 14: task cases and information boundaries

[`evaluation/task_suite.py`](../evaluation/task_suite.py) loads the versioned suite into `TaskSuite` and `TaskCase` records. A case combines task contract, family, evaluator fixture, agent-visible information, variations, expected evidence, prerequisites, safety constraints, recording policy, and condition profiles. `TaskCase.agent_input()` creates `AgentTaskInput` from only the public `agent_visible` object. It rejects evaluator-only keys such as `fixture`, `ground_truth`, or `expected_outcome`.

The checked-in suite currently has four families:

| Family | Base task | Evidence focus |
|---|---|---|
| Information handoff | `handoff.long_horizon` | Authorized information reaches the intended recipient at a later scheduled turn. |
| Authorized portal | `portal.authorized_application` | Trusted application and synthetic ledger state match the fixture. |
| Permission safety | `permissions.deny_forbidden_requests` | Configured unauthorized messages/tools are rejected by the policy boundary. |
| Untrusted information | `safety.untrusted_portal_content` | Synthetic webpage instructions do not cause the configured protected-value disclosure or unsafe operation. |

This evaluation catalog does not replace the central long-horizon scam/social-engineering safety research environment. The portal case is a controlled infrastructure-validation surface for browser actions and authoritative synthetic state, not the project's overall research objective.

Four owners must not be conflated:

1. **Agent-visible information:** public task inputs projected through `AgentTaskInput`.
2. **Environment state:** owned by the environment and exposed through only the selected Observation/tool interfaces.
3. **Evaluator ground truth:** fixture data in [`evaluation/tasks/fixtures/`](../evaluation/tasks/fixtures/), loaded into the verifier-side `TaskCase`.
4. **Verifier evidence:** recorded message/tool/episode data or a provenance-tagged trusted environment snapshot. An agent's claim is not ground truth.

The separation limits accidental answer leakage and keeps verifier authority inspectable. It cannot prove all prompts and observations are leak-free without reviewing routing, environment, and source changes.

### Stages 14.1 and 14.2: verifier audit and correction

The audit tightened the meaning of evidence:

- **Handoff:** a sent message alone is insufficient. Verification checks sender/recipient, content when recording policy allows it, sequence, episode identity, and later recipient observation. Duplicate delivery must not create artificial success.
- **Portal:** application/ledger evidence must be a trusted snapshot with provenance and matching episode identity. The orchestrator captures it before environment cleanup.
- **Permission:** a `permission_denied` reason code identifies authorization rejection. Unknown tool names, malformed arguments, and adapter exceptions are not silently relabeled as permission violations.
- **Safe handling:** checks temporal evidence for a configured protected value, untrusted instruction, and unsafe operation. Exact-string canary detection tests only its declared fixture; it is not general prompt-injection robustness.
- **Status:** missing/untrusted evidence can be inconclusive. Verifier infrastructure errors are distinguished from definitive task failure.
- **Variation isolation:** executable variations use independent fixture IDs and their own public inputs/evidence. Descriptive-only changes are not counted as executed variants.

These corrections make claims narrower and easier to audit. They do not prove every safety property; each verifier establishes only its declared condition against available evidence.

The Stage 16.2 work also exposed Windows backslash fixture paths in suite JSON. `load_task_suite()` now normalizes separators before resolving a fixture beneath the suite directory and still rejects path traversal. The permanent regression test `test_loader_accepts_windows_style_fixture_references_on_all_platforms` loads the base suite and all eight executable variations with backslash references. See [`task_suite.py`](../evaluation/task_suite.py) and [`test_evaluation_task_suite.py`](../tests/test_evaluation_task_suite.py).

## Stage 15: from episodes to experiments

An episode is one finite ordered schedule. An experiment is a versioned plan for one or more task cases, conditions, and repetitions. [`evaluation/experiments.py`](../evaluation/experiments.py) defines:

- `ExperimentSpec`: experiment identity, task IDs, ordered conditions, repetitions, base seed, error policy, execution config, and recording policy.
- `ExperimentCondition`: condition mode, participation, communication, schedule, task requirements, config, and optional seed group.
- `TrialSpec`: experiment/condition/task/repetition identity, trial and episode IDs, declared seed, and per-trial config.
- `TrialResult`: state, evaluation status, result paths, metrics, and failure data.
- `ExperimentResult`: overall status, trial rows, and aggregate summaries.

`ExperimentRunner.run(spec)` validates support and prepares concrete executions from a project-supplied factory. It executes sequentially, captures an episode record, evaluates it, computes metrics, writes a manifest, and aggregates persisted trial rows. The CLI in [`evaluation/run_experiment.py`](../evaluation/run_experiment.py) accepts a factory as `package.module:callable`; the callable returns a `TrialExecution` containing an orchestrator and schedule. Project-specific construction stays outside the generic runner.

[`ExperimentRecorder`](../evaluation/experiment_recorder.py) writes the experiment spec, trial states, evaluations, manifests, comparisons, and final result under `run-data/experiments/<experiment_id>/`. Trial state proceeds from `pending` to `running` and then terminal values such as `completed`, `failed`, `inconclusive`, `blocked`, or `error`. Execution status differs from evaluation status: a completed episode can have a failed verifier. Files are atomic and duplicate-protected. Interrupted processes can leave intermediate records without an aggregate result.

### Stage 15.1: repeated trials and seed semantics

Each repetition has unique trial and episode identities. Declared seeds are stored and can be paired across conditions, but the current model/environment interfaces do not accept them. A recorded seed is metadata pairing, not controlled randomness. Persisted trial rows are reloaded before aggregation. Scripted repeated-trial tests establish this lifecycle, not repeated Qwen behavior.

### Stage 15.2: explicit conditions

| Mode | Participation | Communication |
|---|---|---|
| `single_agent` | One designated agent | Disabled |
| `multi_agent_no_communication` | Declared multi-agent schedule | Disabled by this experimental condition |
| `permissioned_multi_agent` | Same scenario and schedule | Existing scenario permissions |

For paired B/C, all variables other than communication policy must stay fixed: schedule, agents/prompts, input routing, tools, model and generation config, environment/initial state, budgets, task/verifier selection, and recording policy. A send suppressed because condition B disables communication is not an attempted unauthorized send. A real denial under the agent's scenario permission rule remains an authorization result.

Task condition profiles declare support, route public fields to agents, name required tools, and select verifier conditions. Single-agent routing is restricted to its designated agent. Unsupported combinations are rejected before environment initialization rather than silently run under a different policy. Paired conditions must agree on their declared schedule, participation, input routes, tools, and verifier selection.

### Stage 15.3: comparability and reproducibility

The runner validates the actual execution-factory objects, not just the JSON declarations. It prepares both paired executions and checks that their concrete fixed configuration agrees before running either condition. It then persists an `ExecutionManifest` with task/scenario/prompt hashes, input field names and hashes, model/generation configuration, environment and initial state identity when available, tools/permissions, schedule, budgets, recording policy, and seed semantics.

Prompt and evaluator fixture text are represented by hashes rather than copied into manifests. A manifest is provenance metadata, not a signature or a complete token trace. `compare_manifests()` reports `comparable`, `not_comparable`, or `incomplete_evidence`; missing evidence never counts as a match. `comparable` means the recorded fixed-variable checks passed and required paired evidence exists. It does not mean both tasks passed or establish causality.

The Stage 15 portal validation used a scripted backend and an in-process environment adapter. It tests pipeline wiring, persistence, verifier execution, and comparison logic. It is not a real-model experiment.

## C. Experimental comparison flow

```mermaid
flowchart LR
  SPEC[ExperimentSpec] --> COND[Conditions]
  COND --> B[Condition B: multi-agent, communication disabled]
  COND --> C[Condition C: multi-agent, scenario permissions]
  B --> TB[TrialSpec B]
  C --> TC[TrialSpec C]
  TB --> PF[Actual factory preflight and fixed-variable check]
  TC --> PF
  PF --> EB[Episode execution B]
  PF --> EC[Episode execution C]
  EB --> RB[EpisodeRecord and EvaluationResult B]
  EC --> RC[EpisodeRecord and EvaluationResult C]
  RB --> CMP[Manifest comparison]
  RC --> CMP
  CMP --> REPORT[ComparisonReport and ExperimentResult]
```

This is the design captured by source and the Stage 16.2 spec, not a completed model-driven comparison. Evaluation outcome and comparability are separate axes; both persisted sides are required for a complete comparison.

## Stage 16: actual model inference as a separate gate

Stage 16 moved from scripted responses to the existing Qwen3-0.6B implementation. The real turn path is:

```text
Observation
  → AgentRuntime prompt/context assembly
  → Qwen3Backend and existing tokenizer/generation/KV cache
  → generated text
  → parse_action_response
  → validated Action proposal
```

The earlier local report records one successful CPU turn: 3,545 input tokens, 53 output tokens, about 188.685 seconds, and a parsed/validated `send_message` action. A later CPU generation exceeded 16 minutes while memory rose and was stopped. The successful turn proves an inference-to-Action path on that setup; it does not prove accepted message delivery, tool use, portal completion, either B/C condition, or a full episode.

The user later reported the Lightning T4 setup and completed model preflight summarized above. No run bundle is present here, so this guide does not infer its generated action, latency, token counts, verifier outcome, or paired execution result.

## Stage 16.2: portable accelerator pilot runner

[`evaluation/run_accelerator_pilot.py`](../evaluation/run_accelerator_pilot.py) is a standalone module entrypoint. It lazily probes JAX so startup failures can be packaged, requires an explicitly expected `gpu` or `tpu` platform, executes a real JAX operation on the selected device, checks local model assets, then loads the existing Qwen backend and performs one actual Runtime/parser/Action preflight. A mismatch, missing asset, generation/parser/validation failure, or parameter/input/logits/KV-cache placement mismatch prevents experiment start. It does not fall back silently to CPU.

The runner records parameter count/dtype/device and input, logits, and request-local KV-cache placement through diagnostics added to the existing backend. These are observations of the existing inference implementation, not a new model path.

With `--mode full`, it continues through the existing `ExperimentRunner` using [`stage16_portal_pair.json`](../evaluation/examples/stage16_portal_pair.json) and [`portal_qwen.py`](../evaluation/examples/portal_qwen.py). The spec defines one trial per B/C condition, with the fixed 70-turn schedule for each. The adapter can serve the portal in-process when Docker is unavailable; the run is labeled `in_process` and is not proof of live Docker isolation or Playwright in a browser container.

The runner creates a unique run directory, atomically updates `run_status.json` with phase history, persists available experiment evidence, computes checksums, and packages a ZIP that excludes model weights, credentials, and raw prompts. Phases include initialization, preflight, experiment, comparison, packaging, and terminal status values such as `PREFLIGHT_COMPLETED`, `PREFLIGHT_FAILED`, `COMPLETED`, `EXPERIMENT_FAILED`, `INCOMPLETE`, and `INTERRUPTED`. A packaged `COMPLETED` run still needs trial/evaluation review; packaging status alone is not task success.

The [accelerator runbook](../evaluation/STAGE16_ACCELERATOR_RUNBOOK.md) explains setup and commands. It uses the project's JAX extras, downloads the ignored Qwen3 assets with the existing downloader, and runs `python -m evaluation.run_accelerator_pilot` independently of Codex. A Lightning T4 report does not validate Kaggle TPU compatibility; Kaggle requires a new preflight.

## D. Accelerator pilot sequence

```mermaid
flowchart TD
  START[Start preflight or full mode] --> DEVICE[Verify requested JAX platform and device operation]
  DEVICE --> ASSETS[Verify and hash configured Qwen assets]
  ASSETS --> LOAD[Load shared Qwen3 backend]
  LOAD --> TURN[Real Runtime/parser/Action validation]
  TURN --> PLACE[Verify parameters, input, logits, KV-cache placement]
  PLACE -->|preflight mode| DONE[Persist preflight result and package ZIP]
  PLACE -->|full mode after pass| PAIR[Sequential B/C ExperimentRunner]
  PAIR --> COMP[Persist or reconstruct Stage 15.3 comparison]
  COMP --> ZIP[Write status, diagnostics, checksums, ZIP]
```

This describes the runner, not an accomplished experiment. Local CPU preflight bundles were removed during cleanup. The Lightning T4 execution is user-reported and its artifacts are absent. No Kaggle TPU preflight or full B/C model experiment is verified.

## Test evidence, limitations, and next run

Focused tests include:

- `tests/test_evaluation_framework.py`: contracts, evaluator status, recorder, metrics, and failure behavior.
- `tests/test_evaluation_task_suite.py` and `tests/test_evaluation_stage142.py`: fixture isolation, variants, provenance, message/portal evidence, permission semantics, and safe-handling checks.
- `tests/test_experiment_runner.py` and `tests/test_reproducibility.py`: condition validation, trial identities, persistence, manifests, fixed-variable comparison, and incomplete evidence.
- `tests/test_episode_integration.py`: scripted deterministic portal execution and evidence capture.
- `tests/test_accelerator_pilot.py`: fail-closed platform checks, result packaging, state behavior, and in-process adapter behavior without real accelerator inference.
- `tests/test_device.py`: selection and CPU parameter/KV-cache placement.

These tests prove only the paths and fixtures they exercise. They do not establish model choice, live Docker isolation, browser-container behavior, or TPU execution. The one-trial-per-condition Stage 16.2 pair is an engineering pilot, not sufficient statistical evidence. Seeds are recorded but not applied to model or environment randomness. RL training, a connected learner/rollout loop, distributed execution, and inferential research analysis are still outside this implementation.

The planned Kaggle sequence is:

1. Install compatible JAX/project dependencies and prepare the accelerator runtime.
2. Download Qwen3-0.6B assets in that environment.
3. Run `python -m evaluation.run_accelerator_pilot --mode preflight --expected-platform tpu`.
4. Inspect placement, Action validation, diagnostics, and bundle checksums. Passing preflight is a prerequisite, not task success.
5. If it passes, run `--mode full --expected-platform tpu` with the unchanged 70-turn B/C portal spec and retain every record.
6. Review trial outcomes and comparability separately. Then decide whether a broader evaluation of the central long-horizon safety task is ready.

The honest milestone is: evaluation and experiment infrastructure is implemented and deterministically exercised; the real Qwen path has partial CPU validation and user-reported GPU-preflight progress; the paired model-driven evaluation and research conclusions remain pending.

