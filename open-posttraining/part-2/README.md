# `docs/`

## 1. Purpose

This folder contains the static technical publication for Open Post-Training System. It explains the committed implementation from core contracts through episode orchestration, provides a callable reference and architecture records, and contains an editable Substack Part 2 draft.

## 2. Problem it solves

The code is split across model, agent, tool, environment, and research packages. The article teaches their actual data flow, while the reference files help a maintainer find source and tests without presenting incomplete scaffolding as a finished system.

## 3. Files and modules

| File | Role |
|---|---|
| `index.html` | Standalone interactive article and main documentation entry point. |
| `api-reference.md` | Important contracts, public callables, execution boundaries, and test map. |
| `architecture-decisions.md` | Evidence-qualified design records and Git evolution timeline. |
| `folder-inventory.md` | Folder-by-folder guide index and exclusions. |
| `substack-part-2.md` | Publication-ready narrative draft continuing from Part 1. |
| `css/article.css` | Responsive styles, layout and reduced-motion behavior. |
| `js/article.js` | Vanilla JavaScript for the article's interactive explanations. |

## 4. Classes and functions

This is static documentation; it defines no Python classes or runtime callables. The page uses native HTML and SVG/CSS-style diagrams. Its JS reads the repository's documented semantics and uses synthetic demonstration data.

## 5. How this folder connects to the system

The article links to source and test files using relative paths. The docs are not imported by the runtime and do not change model, environment, or episode behavior.

## 6. Example usage

Open `index.html` directly in a modern browser, or serve the repository root with any static file server and visit `/docs/`. There is no build step or deployed-site URL assumed.

## 7. How to make changes

Update the article and relevant API/decision/README documentation together when source behavior changes. Keep examples synthetic, label conceptual simplifications, and distinguish tested, implemented, and unverified behavior. Do not copy full system prompts into public docs.

## 8. How to test

Use browser inspection for responsive layout, navigation, keyboard controls, reduced motion and each interactive panel. The repository test suite does not exercise these static assets. During this task the docs were reviewed and local links are being checked; no project tests are being run.

## 9. Current limitations

The article describes commit `c6a49f2`, not the uncommitted Stage 12 worktree files. Static visualizations are explanatory simulations, not live connections to a running episode or Qwen3 backend.

## 10. Documentation reading path

Start with `index.html` for the visual explanation and module drawings. It includes a source atlas for the orchestrator, runtime, tool adapters and environment submodules, then links into the actual Python files. Use `api-reference.md` when you need exact public method signatures and the main caller/callee path. Use `architecture-decisions.md` for the difference between observed implementation, inferred rationale and Git history. Use `folder-inventory.md` to find the local README for a package or data directory. `substack-part-2.md` is the long publication draft; it is separate from the HTML page so editorial text can be adapted without changing the interactive companion.

The HTML's browser workflow, device selector, message board and episode timeline use local synthetic data in `js/article.js`. Their controls illustrate the concepts; they do not make requests to the Python runtime. The page is a static resource with relative links, a local stylesheet, and no build system or external font/CDN dependency.

## 11. Updating API accuracy

When a source function changes, update its package README and the central API reference, then update the relevant diagram or article paragraph. Link a callable to its source file and state who calls it, what it returns, and which errors matter. Mark an API absent when its module is only a docstring; never fill a diagram with imagined submodules. For the article’s publication baseline, compare claims against the documented Git revision and mention uncommitted worktree differences separately.
