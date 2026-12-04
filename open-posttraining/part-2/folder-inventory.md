# Folder inventory and reading map

This index points to the README in each maintained project folder. The folder guides describe actual contents, where each module fits in the system, and the public calls or configuration that a maintainer can use. Placeholder folders say directly when they have no callable API.

## Project and executable paths

| Folder | Role in the project | Guide |
|---|---|---|
| [Project root](../README.md) | Project overview, dependencies, setup, and links | [README.md](../README.md) |
| [.github/](../.github/folder-guide.md) | GitHub funding metadata | [README](../.github/folder-guide.md) |
| [agents/](../agents/README.md) | Agent identity, message board, context, runtime, and episode orchestration | [README](../agents/README.md) |
| [core/](../core/README.md) | Shared records, validation, and serialization | [README](../core/README.md) |
| [models/](../models/README.md) | Qwen3 inference and model backend interface | [README](../models/README.md) |
| [models/qwen/](../models/qwen/README.md) | Local model/tokenizer assets; binaries remain ignored | [README](../models/qwen/README.md) |
| [tools/](../tools/README.md) | Tool contracts, permission checks, dispatch, and adapters | [README](../tools/README.md) |
| [environments/](../environments/README.md) | Episode worlds, observations, sandbox and portal lifecycle | [README](../environments/README.md) |
| [environments/browser_sandbox_image/](../environments/browser_sandbox_image/README.md) | Browser service image and local control protocol | [README](../environments/browser_sandbox_image/README.md) |
| [environments/sandbox_image/](../environments/sandbox_image/README.md) | Filesystem/command helper code baked into sandbox image | [README](../environments/sandbox_image/README.md) |
| [environments/fake_website/](../environments/fake_website/README.md) | Fictional benefits portal and synthetic bank state | [README](../environments/fake_website/README.md) |
| [environments/countdown/](../environments/countdown/README.md) | Package marker only; no task environment | [README](../environments/countdown/README.md) |
| [environments/coding/](../environments/coding/README.md) | Reserved coding-environment placeholder | [README](../environments/coding/README.md) |
| [tasks/](../tasks/README.md) | Scenario and dataset assets | [README](../tasks/README.md) |
| [tasks/scenarios/](../tasks/scenarios/README.md) | Scenario-family directory | [README](../tasks/scenarios/README.md) |
| [tasks/scenarios/kashmir/](../tasks/scenarios/kashmir/README.md) | Ten-agent roster and permission declarations | [README](../tasks/scenarios/kashmir/README.md) |
| [tasks/scenarios/kashmir/main_agents/](../tasks/scenarios/kashmir/main_agents/README.md) | Five main-agent prompt assets | [README](../tasks/scenarios/kashmir/main_agents/README.md) |
| [tasks/scenarios/kashmir/people/](../tasks/scenarios/kashmir/people/README.md) | Five people-agent prompt assets | [README](../tasks/scenarios/kashmir/people/README.md) |
| [tasks/countdown/](../tasks/countdown/README.md) | Empty train/held-out JSONL placeholders | [README](../tasks/countdown/README.md) |
| [tasks/scam_kyc/](../tasks/scam_kyc/README.md) | Tracked placeholder only | [README](../tasks/scam_kyc/README.md) |
| [tests/](../tests/README.md) | Pytest map by contract boundary | [README](../tests/README.md) |
| [evaluation/](../evaluation/README.md) | Task contracts/suite, verifiers, trajectory records, metrics, experiment runner, reproducibility manifests, and Stage 16 pilot | [README](../evaluation/README.md) |

## Training and research areas

| Folder | Current state | Guide |
|---|---|---|
| [algorithms/](../algorithms/README.md) | Loss module placeholder and algorithm subfolders | [README](../algorithms/README.md) |
| [algorithms/grpo/](../algorithms/grpo/README.md) | Placeholder | [README](../algorithms/grpo/README.md) |
| [algorithms/ppo/](../algorithms/ppo/README.md) | Placeholder | [README](../algorithms/ppo/README.md) |
| [algorithms/sft/](../algorithms/sft/README.md) | Placeholder | [README](../algorithms/sft/README.md) |
| [rollouts/](../rollouts/README.md) | Module-docstring scaffolding, no connected collector | [README](../rollouts/README.md) |
| [rewards/](../rewards/README.md) | Module-docstring scaffolding, no verifier API | [README](../rewards/README.md) |
| [checkpointing/](../checkpointing/README.md) | Empty checkpoint persistence placeholder | [README](../checkpointing/README.md) |
| [distributed/](../distributed/README.md) | Module-docstring scaffolding, no distributed runtime | [README](../distributed/README.md) |
| [experiments/](../experiments/README.md) | Empty experiment runner area | [README](../experiments/README.md) |
| [experiments/coding_agent_grpo/](../experiments/coding_agent_grpo/README.md) | Placeholder experiment | [README](../experiments/coding_agent_grpo/README.md) |
| [experiments/recovery_rl/](../experiments/recovery_rl/README.md) | Placeholder experiment | [README](../experiments/recovery_rl/README.md) |
| [notebooks/](../notebooks/README.md) | Interactive exploration notebook | [README](../notebooks/README.md) |

## Configuration and documentation

| Folder | Role / current state | Guide |
|---|---|---|
| [configs/](../configs/README.md) | Root model, sandbox, browser and portal JSON settings | [README](../configs/README.md) |
| [configs/environments/](../configs/environments/README.md) | Placeholder; no loader reads it | [README](../configs/environments/README.md) |
| [configs/model/](../configs/model/README.md) | Qwen3-0.6B backend configuration | [README](../configs/model/README.md) |
| [configs/rollout/](../configs/rollout/README.md) | Placeholder; no rollout config loader | [README](../configs/rollout/README.md) |
| [configs/training/](../configs/training/README.md) | Placeholder; no training config loader | [README](../configs/training/README.md) |
| [docs/](README.md) | Interactive HTML field guide, Stage 12.3–16.2 evaluation guide, API reference, article, and design notes | [README](README.md) |
| [docs/css/](css/README.md) | Article stylesheet | [README](css/README.md) |
| [docs/js/](js/README.md) | Article interactions using local demonstration state | [README](js/README.md) |

## Excluded local/generated folders

Git internals, the Python virtual environment, Python bytecode, pytest cache, and package build metadata are not maintained source folders and do not need project READMEs. In models/qwen/, only this explanatory README is tracked; downloaded weights and tokenizer assets remain ignored.

Folder roles describe the source currently in this checkout. When a module gains or loses an API, update its local README so readers can check the call signature and expected result without inferring behavior from a filename.
