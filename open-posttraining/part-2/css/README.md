# Article CSS: layout, colors, and responsive diagrams

This directory contains one asset: article.css. docs/index.html loads it with a relative stylesheet link. There is no preprocessor, package script, or build step.

## Style flow

~~~mermaid
flowchart TD
  Variables[colors and typography variables] --> Base[global page and controls]
  Base --> Layout[header, hero, article chapters]
  Layout --> Widgets[interactive cards and diagrams]
  Widgets --> Responsive[viewport breakpoints]
  Responsive --> Motion[reduced-motion preferences]
~~~

## What article.css owns

The stylesheet defines:
- Shared color, type, spacing, and line tokens under :root.
- Global typography, links, controls, focus, and skip-link behavior.
- Sticky navigation and the Part 2 hero, including the title/SVG layout.
- Full-width article sections and explanatory callout/table styles.
- Module ownership/flow diagrams, browser/tool/context/timeline cards.
- Narrow-screen layout changes and reduced-motion behavior.

The current module-map selectors include .module-flow, .module-owner, .module-node, .module-branches, .environment-map, and .placeholder-map. Diagram ownership and text live in index.html; CSS controls their visual arrangement. The file is plain CSS and exposes no callable API.

## How to preview changes

Open docs/index.html in a browser. Edit a selector or variable in article.css, reload the page, and check:
1. Wide left-to-right layout at desktop width.
2. Stacked readable diagrams at phone width.
3. The hero title and SVG stay aligned and do not overlap.
4. Keyboard focus remains visible.
5. Reduced-motion preference disables or reduces animation.

No CSS compiler or automated style test is configured. A browser inspection is needed to judge actual rendering; no viewport checks were run as part of this README update.

Keep palette changes in variables, keep module colors consistent between parent and child diagrams, and do not add remote font or stylesheet dependencies.
