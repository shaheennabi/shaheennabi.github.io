# `docs/js/`

## 1. Purpose

Provides the article’s small vanilla-JavaScript interactions.

## 2. Problem it solves

Readers can step through message, context, tool, browser, episode and device examples rather than only seeing static diagrams.

## 3. Files and modules

`article.js` implements the architecture component selector, synthetic message-board simulation, context-turn selector, tool pipeline, portal workflow, episode play/pause controls, device selector and mobile navigation toggle.

## 4. Classes and functions

The file is a closure with local DOM helpers and render functions; it exports no API. State is local to the page and uses synthetic data. No requests are sent to a backend.

## 5. How the folder connects to the system

`docs/index.html` loads `js/article.js` with `defer`; the code updates elements by their IDs and data attributes.

## 6. Example usage

Open the article and select a visualization control. The JavaScript does not start a project episode.

## 7. How to make changes

Keep data synthetic and labels explicit where an animation is simplified. Preserve native buttons/selects, `aria-live`, disabled-state semantics and keyboard navigation.

## 8. How to test

Use a browser to click through each control and confirm no console errors; keyboard-test tab/enter/space. No automated JS test runner is configured.

## 9. Current limitations

The diagrams model explanatory examples and do not stream actual runtime records.

## 10. Interaction functions in `article.js`

The file is wrapped in an immediately invoked closure; it exports no module API and keeps its state in the page. Its local `$()` helper finds an element by ID. `renderComponent(key)` changes the architecture card. `messageAllowed(sender, recipient, conditional)` evaluates the small demonstration permission table, while `drawInbox(unreadOnly)` renders the synthetic board and cursor state. `escapeHTML(value)` encodes user-entered example content before inserting it into the inbox.

`renderContext()` updates the A-B-A context walkthrough; `renderPipeline()` advances the tool path; `renderBrowser()` updates the portal illustration; and `renderEpisode()` writes the active schedule step. `stopPlay()` cancels the timeline interval. The remainder of the file wires event listeners for navigation, select/button controls, reset actions, and playback. These functions are explanatory UI helpers, not imports from `agents/` or calls into a server.

## 11. Safe editing and verification

The message simulation contains local examples of allowed/denied paths, not a duplicate authoritative permission engine. Keep this distinction in labels and text. If an element ID changes in `index.html`, update the matching selector and verify all controls still respond. Check that input text goes through `escapeHTML`, that updated output remains inside the proper `aria-live` region, and that pause/reset clears the interval. No automated JavaScript test runner is configured.
