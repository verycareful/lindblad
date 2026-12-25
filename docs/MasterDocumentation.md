# lindblad Documentation Master Guide

This file is the working blueprint for documenting lindblad in a way that is readable for new contributors and reusable across sessions.

## Purpose

The documentation goal is to explain both:

- how to use the public API
- how the implementation is organized and where behavior lives

The project is intentionally deep, so every major public algorithm and every public method group should have documentation close to the code that defines it.

## Documentation Hierarchy

Use this order of detail:

1. `README.md` — primary entry point, project overview, build/run guide, and links to all other docs
2. `docs/Architecture.md` — subsystem map and runtime flow
3. `docs/APIOverview.md` — public headers and class-level reference index
4. `docs/algorithms/*.md` — one page per algorithm family or public algorithm
5. `docs/api/*.md` — deep dives for public classes, options, results, and helper methods: one page per major class or subsystem
6. `docs/BuildAndTest.md` and `docs/DevelopmentGuide.md` — contributor workflow and validation

This whole tree is public and ships with the repository. Nothing that exists
only on a maintainer's machine belongs in it, and no page may cite a path a
reader cloning the project would not find. A reference a reader cannot follow is
worse than no reference, because it tells them something exists and then denies
them access to it.

## Required Structure for Every Algorithm Page

Every file under `docs/algorithms/` should include these sections in this order:

- Purpose
- Theory summary
- Required inputs
- How to invoke the algorithm
- Header include instructions
- Simulator or primitive dependencies
- Example code
- Return values and outputs
- Exceptions or failure modes
- Common pitfalls
- Testing notes
- Related source files

For low-level helpers, include only the sections that matter, but always document:

- what it does
- where it is declared
- what it returns
- what it expects as input
- what can go wrong

## Documentation Style Rules

- Prefer direct, practical language.
- Assume the reader is capable but unfamiliar with the codebase.
- Explain the exact function call or circuit build step when documenting an algorithm.
- Show concrete include lines and constructor/setup steps.
- Mention how inputs are represented and in what order bits/qubits are interpreted.
- Call out when outputs are counts, bitstrings, costs, states, or structured result objects.
- Explain whether the simulator path is exact, sampled, noisy, or optimized.
- Do not hide edge cases in footnotes.
- It is acceptable for docs to be long if that prevents ambiguity.

## Formatting Rules

These are binding for every file under `docs/`. Where an older page disagrees,
the page is wrong, not this list.

- **Title.** One `# Title` on the first line, plain. No badge, byline, status
  line, or metadata block above or below it.
- **Headings.** `## Section` then `### Subsection`. Do not skip a level.
- **Tables are allowed.** Use one where the content really is a grid: the same
  few short attributes repeated across many items, where a reader wants to scan
  down a column and compare. Prefer a bullet list when any cell needs a sentence
  rather than a phrase, because a table cell that has to hold an explanation
  makes every other row taller and harder to read. Pick whichever the content
  is, not whichever looks tidier.
- **Fenced code carries a language tag.** ` ```cpp `, ` ```powershell `,
  ` ```bash `, ` ```text `. An untagged fence loses highlighting and tells the
  reader nothing about what they are looking at. Use ` ```text ` for output,
  trees and anything that is not a language.
- **No release or version numbers in prose.** Do not write `R.1.x`, `1.1.x`,
  "since ...", or "as of ...". A page describes what the code does now. Release
  attribution belongs in `CHANGELOG.md`, which is the one place a reader can
  follow it. Older pages carry grandfathered references; do not add more, and do
  not sweep the existing ones except when rewriting that sentence anyway.
- **Formulas.** A matrix goes in its own `$$` block with a blank line on both
  sides and `\cr` between rows: GitHub does not render an inline formula that
  contains `&`. Put no backslash before punctuation, because GitHub removes it.
  Write `\lbrace` and `\rbrace` for set braces and `\lVert` and `\rVert` for a
  norm, and put a code name such as `num_eval_qubits` in backticks outside the
  formula.
- **Lists.** Bullets for unordered facts, numbers for ordered steps. Do not
  number a list whose order does not matter.
- **Nothing aspirational.** A page describes what the code does today. Do not
  document a planned option, a partially landed feature, or an intention. A
  reader cannot tell the difference between a described feature and a wished-for
  one, so a single aspirational sentence makes the whole page untrustworthy.
  Planned work belongs in the tracker, not here.
- **No em dashes and no double hyphens**, in docs as everywhere else. Use a
  colon for an explanatory pause, a comma for a soft break, parentheses for an
  aside, `->` for flow, a single hyphen for a label separator, or two sentences.
  Existing occurrences are grandfathered and are not a defect to sweep.

## Required Structure for Method and Class Pages

Any page documenting a public class, method, `Options` or `Result` type carries
these, in this order. The order is the one a reader needs it in: what to
include, where it lives, what the type is, how to configure it, then what you
can call on it.

1. What the API is for
2. Header to include
3. Namespace
4. Struct or class definition
5. Constructors
6. `Options` and `Result` types: every field, its meaning, and its default
   wherever the default carries weight
7. Methods, with their required arguments named individually rather than
   summarised
8. Exceptions, assertions and preconditions
9. Example usage
10. Related algorithm or API pages

`Options` and `Result` come BEFORE the methods deliberately. On most pages here
the configuration struct carries more surface than the calls that take it, and a
reader who meets `run(circuit, options)` before knowing what `options` holds has
to read the page twice.

Every page states its include line and its namespace explicitly, however obvious
they seem. A reader who cannot compile the example cannot use the page.

## Algorithm Documentation Map

Create one page per public algorithm family. Variants of the same algorithm should stay together on the same page unless they differ enough to justify a separate architecture or usage model.

- `docs/algorithms/vqe.md`
- `docs/algorithms/qaoa.md`
- `docs/algorithms/maqaoa.md`
- `docs/algorithms/qpe.md`
- `docs/algorithms/grover.md`
- `docs/algorithms/deutsch-jozsa.md`
- `docs/algorithms/bernstein-vazirani.md`  # includes recursive, probabilistic, and distributed BV variants
- `docs/algorithms/simon.md`
- `docs/algorithms/ising.md`
- `docs/algorithms/dispatch.md`
- `docs/algorithms/qft.md`  # exact QFT, IQFT, AQFT (Kitaev approximation), and semi-classical (Griffiths-Niu) QFT with feedforward
- `docs/algorithms/shor.md`  # Shor's integer factorisation via QPE-based period finding

MAQAOA is the main exception: it deserves its own dedicated page because it has substantially more modes, configuration surface, and usage patterns than QAOA.

If new algorithm families are added later, create a new page instead of burying details in a generic overview.

## Reusable Workflow for New Documentation

When adding a new doc:

1. Find the public header first.
2. Read the implementation and any tests that prove the intended behavior.
3. Write the page closest to the public API.
4. Add concrete usage examples.
5. Cross-link the README, API overview, and any related algorithm pages.
6. Record the change wherever this project tracks in-progress work.
7. Remove or rewrite older docs only if they are superseded by the new pages.

## Reusable Workflow for Updating Existing Documentation

When improving an old page:

1. Confirm whether the page is still the right home for the content.
2. If not, move the content into the appropriate algorithm or API page.
3. Preserve the useful parts, but remove duplication and stale summaries.
4. Add links to the canonical page rather than repeating long explanations.
5. Keep examples aligned with the current public API and tests.

## Reuse After Context Cleanup

If a new chat starts or context is lost, read this file first, then use it to rebuild the doc plan.

The recommended recovery order is:

1. Read this file
2. Read `README.md`
3. Read `docs/APIOverview.md`
4. Read the relevant public header in `include/lindblad/`
5. Read the corresponding tests in `tests/`
6. Write or update the matching doc page

## Standing Priorities

Every algorithm family listed in the map above has a page. What remains is
upkeep rather than a first pass, so these are standing obligations rather than a
queue that empties:

1. Hold every algorithm page to the full required-section checklist above.
2. Keep API deep-dive pages (`docs/api/*.md`) in step with header changes. A
   header that gains an option and a page that does not mention it is the most
   common way this tree goes stale.
3. Grow `docs/Architecture.md` and `docs/APIOverview.md` as subsystems are added.
4. Add a noise workflow guide. `docs/api/noise.md` documents the API, but there
   is no tutorial page walking `NoiseModel` into `DensityMatrixSimulator` into
   `Estimator` for a noisy VQE or QAOA run.
5. Add a transpiler pass cookbook. `docs/api/transpiler.md` covers the API
   surface rather than recipes for assembling passes.

## Notes for Future Sessions

This guide should be treated as the canonical documentation plan until the project structure changes.
