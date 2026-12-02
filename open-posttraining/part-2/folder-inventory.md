# Folder inventory

**Inspected baseline:** committed `c6a49f2e794977fdb45347528c4e6384def0bdb4`. This inventory includes every meaningful first-party folder present in the checkout, including tracked `.gitkeep` placeholders and currently empty research folders. Generated folders, local model weights and dependency/runtime directories are excluded.

| Folder | Responsibility / state | Folder guide |
|---|---|---|
| Project root | Packaging, install directions, current status, top-level links | [`../README.md`](../README.md) — updated with documentation entry point |
| `agents/` | Agent registry, prompt loading, runtime, parser, context, board, orchestration | [`../agents/README.md`](../agents/README.md) — created |
| `algorithms/` | Loss functions; algorithm-specific subfolders are placeholders | [`../algorithms/README.md`](../algorithms/README.md) — created |
| `algorithms/grpo/` | Empty placeholder for future GRPO implementation | [`../algorithms/grpo/README.md`](../algorithms/grpo/README.md) — created |
| `algorithms/ppo/` | Empty placeholder for future PPO implementation | [`../algorithms/ppo/README.md`](../algorithms/ppo/README.md) — created |
| `algorithms/sft/` | Empty placeholder for future supervised fine-tuning implementation | [`../algorithms/sft/README.md`](../algorithms/sft/README.md) — created |
| `checkpointing/` | Empty placeholder; no committed checkpoint-management API | [`../checkpointing/README.md`](../checkpointing/README.md) — created |
| `configs/` | Runtime/model/scenario configuration assets | [`../configs/README.md`](../configs/README.md) — created |
| `configs/environments/` | Tracked placeholder only | [`../configs/environments/README.md`](../configs/environments/README.md) — created |
| `configs/model/` | Qwen3 backend configuration | [`../configs/model/README.md`](../configs/model/README.md) — created |
| `configs/rollout/` | Tracked placeholder only | [`../configs/rollout/README.md`](../configs/rollout/README.md) — created |
| `configs/training/` | Tracked placeholder only | [`../configs/training/README.md`](../configs/training/README.md) — created |
| `core/` | Shared agent records; `trajectory.py` is currently a placeholder | [`../core/README.md`](../core/README.md) — created |
| `distributed/` | Actor, learner, communication and synchronization scaffolding | [`../distributed/README.md`](../distributed/README.md) — created |
| `docs/` | Interactive article and supporting documentation | [`README.md`](README.md) — created |
| `docs/css/` | Static responsive article styles | [`css/README.md`](css/README.md) — created |
| `docs/js/` | Vanilla-JS interactions for article diagrams | [`js/README.md`](js/README.md) — created |
| `environments/` | Environment protocol, observation builder, Docker and portal lifecycles | [`../environments/README.md`](../environments/README.md) — created |
| `environments/browser_sandbox_image/` | Browser-control service/client image | [`../environments/browser_sandbox_image/README.md`](../environments/browser_sandbox_image/README.md) — created |
| `environments/coding/` | Empty future environment placeholder | [`../environments/coding/README.md`](../environments/coding/README.md) — created |
| `environments/countdown/` | Minimal package marker; no implemented Countdown episode environment | [`../environments/countdown/README.md`](../environments/countdown/README.md) — created |
| `environments/fake_website/` | Synthetic portal, processor, and mock SIM ledger | [`../environments/fake_website/README.md`](../environments/fake_website/README.md) — created |
| `environments/sandbox_image/` | Container filesystem and fixed command-runner implementation | [`../environments/sandbox_image/README.md`](../environments/sandbox_image/README.md) — created |
| `evaluation/` | Initial benchmark, metric and analysis helpers; not a full evaluation runner | [`../evaluation/README.md`](../evaluation/README.md) — created |
| `experiments/` | Empty research experiment area | [`../experiments/README.md`](../experiments/README.md) — created |
| `experiments/coding_agent_grpo/` | Empty future experiment placeholder | [`../experiments/coding_agent_grpo/README.md`](../experiments/coding_agent_grpo/README.md) — created |
| `experiments/recovery_rl/` | Empty future experiment placeholder | [`../experiments/recovery_rl/README.md`](../experiments/recovery_rl/README.md) — created |
| `models/` | Local Qwen3 implementation, tokenizer, cache, loader and adapter | [`../models/README.md`](../models/README.md) — created |
| `notebooks/` | Exploratory notebook | [`../notebooks/README.md`](../notebooks/README.md) — created |
| `rewards/` | Reward/verifier components, not a complete evaluated task suite | [`../rewards/README.md`](../rewards/README.md) — created |
| `rollouts/` | Sampler, worker, scheduler and collector modules; not connected to this episode loop | [`../rollouts/README.md`](../rollouts/README.md) — created |
| `tasks/` | Task data and scenario trees | [`../tasks/README.md`](../tasks/README.md) — created |
| `tasks/countdown/` | Train/held-out data files; no committed environment integration here | [`../tasks/countdown/README.md`](../tasks/countdown/README.md) — created |
| `tasks/scam_kyc/` | Tracked placeholder only | [`../tasks/scam_kyc/README.md`](../tasks/scam_kyc/README.md) — created |
| `tasks/scenarios/` | Scenario family root | [`../tasks/scenarios/README.md`](../tasks/scenarios/README.md) — created |
| `tasks/scenarios/kashmir/` | Ten agent definitions, permission graph and prompt references | [`../tasks/scenarios/kashmir/README.md`](../tasks/scenarios/kashmir/README.md) — created |
| `tasks/scenarios/kashmir/main_agents/` | Five main-agent prompts; prompt prose not duplicated here | [`../tasks/scenarios/kashmir/main_agents/README.md`](../tasks/scenarios/kashmir/main_agents/README.md) — created |
| `tasks/scenarios/kashmir/people/` | Five people-agent prompts; prompt prose not duplicated here | [`../tasks/scenarios/kashmir/people/README.md`](../tasks/scenarios/kashmir/people/README.md) — created |
| `tests/` | Unit, component and deterministic integration coverage | [`../tests/README.md`](../tests/README.md) — created |
| `tools/` | Tool contracts, registries, dispatcher and adapters | [`../tools/README.md`](../tools/README.md) — created |

## Exclusions

- `.git/`: repository internals, not project documentation.
- `.venv/`, `__pycache__/`, `.pytest_cache/`, `open_posttraining_system.egg-info/`: local interpreter, generated cache, or packaging output.
- `models/qwen/`: local downloaded model/tokenizer assets are generated/downloaded and are not source modules. The model configuration and loading API are documented instead.
- No scenario prompt body is reproduced. The guides explain where prompts live and how the loader treats them, avoiding unnecessary disclosure of full role instructions.

## Files in `docs/`

- [`index.html`](index.html): main interactive technical article.
- [`api-reference.md`](api-reference.md): implementation-oriented API/call-path summary.
- [`architecture-decisions.md`](architecture-decisions.md): code-supported decisions, inferred rationale, and history limits.
- [`folder-inventory.md`](folder-inventory.md): this inspection/README ledger.
- [`substack-part-2.md`](substack-part-2.md): separate publication draft.
- `css/article.css`: responsive, reduced-motion aware styles.
- `js/article.js`: accessible interactions with no framework or service dependency.
