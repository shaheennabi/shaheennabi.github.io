# Docs: article, API guide, and architecture notes

This folder is the human-readable map of the repository. Its pages explain source boundaries and link to Python code. The article and diagrams are static documentation; they do not execute an episode.

## Start with the right page

- [index.html](index.html) is the visual article, with system flows, module drawings, and interactive examples.
- [api-reference.md](api-reference.md) maps important callables to arguments, results, and callers.
- [architecture-decisions.md](architecture-decisions.md) records code-grounded design choices and limits.
- [evaluation-and-experiments.md](evaluation-and-experiments.md) traces the evaluation, task-suite, reproducibility, and accelerator-pilot implementation from Stage 12.3 through Stage 16.2.
- [folder-inventory.md](folder-inventory.md) links to package and data-folder guides.
- [substack-part-2.md](substack-part-2.md) is the long-form article draft.
- [css/](css/README.md) and [js/](js/README.md) explain the page assets.

## How the page works

index.html loads css/article.css and js/article.js by relative path. It is a local static page with no build command, frontend framework, external service, or Python server requirement. Its diagrams and interactions use explanatory examples; they do not call AgentRuntime, load Qwen, or read live EpisodeResult records.

## How to use and update these docs

For a manual code call, use the relevant package README and confirm the full signature in the linked source. For the architecture, start with the visual page, then use [the evaluation and experiment guide](evaluation-and-experiments.md) for the post-episode lifecycle and trace the linked source modules. Update package docs when their public responsibility/calls change and update api-reference.md when a cross-package flow changes.

Keep evidence precise. A deterministic fake runtime, mocked Docker lifecycle, and real inference on hardware prove different things. The evaluation and trajectory APIs are implemented under `evaluation/`; the connected RL learner, reward optimization, rollout collection, distributed training, and checkpoint manager remain future work until their code is present and wired into an execution path.
