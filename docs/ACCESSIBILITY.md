# Accessibility

The guided page (`/guided`) was written to WCAG 2.2 level AA. The classic page (`/`) is older. It was checked against WCAG 2.2 level AA in December 2026 and does not meet it yet, for the reasons under Classic page. No VPAT or formal conformance statement has been written for either page.

## Classic page

- Every control can be reached and used with the keyboard. The restart window, the share window, and the enlarged graphic keep Tab inside, close with Escape, and return the focus to the button that opened them.
- The start, each stage, and the end of a run are announced once in a region with `role="status"`. After a run that was started from the keyboard, the focus moves to the heading of the results.
- The description of a graphic names the plot, the model, and the target, or the columns of a correlation matrix or a pairplot. It does not contain the plotted values.
- Text has a contrast of at least 4.5 to 1, and the edges of fields have at least 3 to 1, in the light and the dark theme.
- A table that scrolls can be scrolled with the arrow keys.

Known gaps:

- At 200 percent zoom the right side of the performance and hyperparameter tables is cut off, and at 400 percent more of the page is (WCAG 1.4.10).
- Some plots separate groups by color only, such as training and test rows (WCAG 1.4.1).
- Most plots have no table with the plotted values.
- The recording in the tutorial runs for about 40 seconds and cannot be paused (WCAG 2.2.2).
- The page has not been tested with a screen reader.

## Guided page

- Landmarks are one `header`, one `main`, an `aside` for the left sidebar, a `nav` of step buttons in it with the current step marked `aria-current="step"`, a `nav` with the link to the classic page, and one `section` per step labeled by its heading. A skip link is the first focusable element.
- One step is shown at a time and fits the window without scrolling. The hyperparameter table and the raw result block are the only scrolling regions.
- Controls have a visible `label` tied to the control by `for`. Radio groups are in a `fieldset` with a `legend`. The Guided and Full modes are a radio group, and a screen reader announces two choices rather than an on-off switch.
- Errors go to one region with `role="alert"` and `aria-live="assertive"`. Upload, progress, and prediction status use `aria-live="polite"`.
- Focus moves to a step's heading when that step opens after an upload, after a result, or from a step button. Defaults that fill steps 2 and 3 do not move focus.
- The words of a control's label have a dotted underline. Hovering over the words or focusing the control opens a tooltip, and Escape closes the tooltip. The tooltip stays open while the pointer is over the tooltip, is outside the label so the control's accessible name is the label alone, and is tied to the control by `aria-describedby` (WCAG 1.4.13). Hyperparameter rows and result metrics use the same tooltips, and a result metric's header has its own Tab stop.
- Step buttons for steps not yet reached are disabled, and only the current step is in the document flow, which keeps the Tab order on that step.
- Color is not the only cue. Data-check findings include the word "blocking" or "warning", and the current step has a bar and bold text in the sidebar.
- Tables have captions and `scope` on header cells. Focusable elements have a 3 px focus outline. The page has no time limit and no motion other than the progress bar, and `prefers-reduced-motion` turns transitions off.
- Body text scales with the window between 14 px and 17 px. The smallest text is 0.75 rem, in the raw result block, which is a collapsed `details` element.

## Tests and records

`tests/integration/test_browser_accessibility.py` runs the classic page in Chromium. The test checks the windows with the keyboard, the names of controls and graphics, the announcements of a run and the contrast, and an axe-core run in the light and the dark theme must report no violation of the WCAG 2.x A and AA rule sets.

`tests/integration/test_browser_guided.py` runs the page in Chromium through Playwright. The test checks landmarks and labels, the keyboard order from the skip link, a tooltip on each control, the mode radio group and its stored setting, a full run in Full mode with a typed hyperparameter read back from the fitted estimator, and that no step scrolls in either mode at three laptop window sizes. An axe-core run with the WCAG 2.x A and AA rule sets must report no serious or critical violation. The test is skipped when Playwright's Chromium or axe-core (`npm --prefix scripts/frontend ci`) is missing. `DIGITERRA_CHROMIUM` points the test at a specific Chromium binary.

`docs/guided_page_aria_transcript.txt` is the accessibility tree of each step in both modes in Playwright's ARIA snapshot form (role, accessible name, state), with the tooltip texts and the Tab stops of Full step 3. The tree is what Chromium passes to a screen reader. The transcript is not a recording of a screen reader session. The transcript was taken on 2026-09-24, when a help button beside each label opened the tooltip, and the tooltip triggers in the file differ from the current page.

Before a release, a person walks through the guided page with the keyboard alone and with VoiceOver on macOS, as listed in `.github/CONTRIBUTING.md`. The page has not yet been tested by a regular user of assistive technology.
