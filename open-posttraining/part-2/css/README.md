# `docs/css/`

## 1. Purpose

Contains the local CSS stylesheet for the static technical article.

## 2. Problem it solves

The article needs responsive layout, clear hierarchy and accessible interaction states without a frontend framework.

## 3. Files and modules

`article.css` defines colors, typography fallbacks, grid/layout, diagrams, controls, mobile breakpoints and reduced-motion overrides.

## 4. Classes and functions

CSS selectors are documented by component in the stylesheet; no Python callables are present.

## 5. How the folder connects to the system

`docs/index.html` includes `css/article.css` by a relative stylesheet link.

## 6. Example usage

Open `docs/index.html`; no compilation is required.

## 7. How to make changes

Keep colors and spacing in CSS variables. Preserve visible focus states and `prefers-reduced-motion` handling. Do not add remote fonts/CDNs.

## 8. How to test

Inspect the page at wide and narrow viewport sizes and with reduced motion enabled. The stylesheet is static and has no repository test.

## 9. Current limitations

No browser compatibility matrix has been run as part of the documentation change.

## 10. Main style groups

The stylesheet is organized by the page’s visual pieces: root color/type variables and global controls; sticky header and green hero; article chapter typography and callouts; interactive cards for messages/context/tools/browser/timeline; evidence and resource cards; then responsive and reduced-motion rules. The source-atlas drawings use `.module-flow`, `.module-owner`, `.module-node`, `.module-branches`, `.environment-map`, and `.placeholder-map`. These classes lay out a parent operation and its collaborating modules without JavaScript.

The page uses a palette of cream paper, black ink, yellow, coral, blue, green and lavender. Component colors are defined as CSS custom properties on `:root`; the project does not fetch a remote font. Focus styling is applied to links and buttons, while native `select` and `input` controls remain in the page. The mobile rules stack multi-column module diagrams and keep the article readable at narrow widths.

## 11. How to edit and check styles

Change the custom property first when adjusting a shared color. Keep diagram nodes legible when nested and check that wrapping works for long module paths. Inspect both wide and phone widths, keyboard focus, and the `prefers-reduced-motion` override after a layout change. There is no CSS compiler or automated stylesheet test in the repository.
