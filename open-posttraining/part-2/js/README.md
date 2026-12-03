# Article JavaScript: local interactive walkthroughs

This directory contains article.js, loaded by docs/index.html with defer. It is a self-contained closure with no exported module API, network request, or connection to the Python runtime.

## Interaction flow

~~~mermaid
flowchart LR
  Reader[button, select, or input] --> Listener[page event listener]
  Listener --> State[local demonstration state]
  State --> Render[render function]
  Render --> DOM[article card or diagram]
~~~

The examples are local and synthetic. Changing the demo message board does not send a real Message; stepping the browser panel does not control Playwright; selecting a device does not change JAX hardware.

## What the file controls

- Module selector: renderComponent(key) changes the selected architecture component.
- Message demo: messageAllowed(...) checks a small example permission table; drawInbox(unreadOnly) displays the example messages and cursor; escapeHTML(value) protects inserted text.
- Context demo: renderContext() changes the A-B-A conversation view.
- Tool path: renderPipeline() steps through the validation/dispatch illustration.
- Portal walkthrough: renderBrowser() changes the synthetic browser example.
- Episode timeline: renderEpisode() updates the selected schedule step; stopPlay() clears the interval.
- Device panel: button listeners show explanatory text for auto/GPU/TPU/CPU options.
- Navigation: toggles the mobile menu and wires the native links.

These functions are private to the closure and are not intended for imports or manual calls.

## How to use and edit

Open docs/index.html and use the visible buttons/selects. For a UI change, update article.js and the matching IDs/data attributes in index.html together. Keep simulated messages and scenario outcomes clearly labeled, preserve keyboard/native controls and aria-live announcements, and keep user-entered text going through escapeHTML before insertion.

There is no JS test runner. Preview in a browser, use keyboard navigation, try each next/back/reset/play control, and check the browser console. This README update did not run a browser interaction check.
