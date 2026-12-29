# Contributing to Lindblad

Thank you for your interest in improving Lindblad. All of the following contribution types are welcome:

- **Bug reports** — unexpected behavior, incorrect simulation results, crashes
- **Code patches and pull requests** — correctness fixes, performance improvements, new features
- **Documentation improvements** — fixes, clarifications, or additions to `docs/`
- **Performance benchmarks** — new benchmark cases or profiling results
- **Anything else** — if you are unsure, open an issue and ask

Everyone taking part is expected to follow the [code of conduct](CODE_OF_CONDUCT.md).

## Licensing of Contributions

By submitting any contribution you grant the author (Sricharan Suresh) a perpetual, worldwide, irrevocable, non-exclusive, royalty-free license to use, reproduce, modify, adapt, publish, distribute, sublicense, and commercialize the contribution under any license terms the author chooses. **You retain copyright ownership of your contribution.** Full terms are in §6.3–6.4 of [LICENSE](LICENSE).

## Pull Request Process

**Bug fixes** can be submitted as a pull request directly — no prior discussion required.

**New features or non-trivial design changes** require an issue or discussion first. This avoids wasted effort on PRs that conflict with the project roadmap or design constraints. Open an issue, describe what you want to add and why, and wait for a go-ahead before writing code.

For all PRs:

1. Fork the repository and create a branch from `main`.
2. Make your changes.
3. Ensure the test suite passes (see [docs/BuildAndTest.md](docs/BuildAndTest.md)).
4. Submit the PR with a clear description of what changed and why.

The author retains sole discretion over whether to accept, modify, or reject any contribution (LICENSE §6.5).

## AI tools

AI-generated code and other AI-assisted contributions are welcome, on these terms:

- **A person is the author.** You are the author of what you submit and you answer for
  it, including the parts an AI tool wrote: that it works, that you have the right to
  submit it, and any question that comes up in review. I advise against listing an AI
  tool as a co-author, because it blurs who is responsible, but it is not prohibited.
  Listing one does not move any of that responsibility off you.
- **A person makes the creative decisions.** What to build, how it is designed and
  which trade-offs to accept are your choices. A tool may suggest options and write the
  code for the one you chose.

## Code Style

Lindblad follows the conventions described in the source and summarised here:

- **Qubit ordering**: LSB at qubit 0 throughout — `amp[K]` directly encodes the integer K where qubit i contributes 2^i. See [docs/Architecture.md](docs/Architecture.md) for the full convention and worked examples. Any algorithm or test that interprets qubit states as integers must verify the convention end-to-end with a non-symmetric value.
- **File headers**: every source file starts with the copyright and `SPDX-License-Identifier: LicenseRef-Lindblad-2.3` lines the other files carry. The year is the year the file is written. `python3 tools/check_headers.py` checks it.
- **Section headers**: `// ===...===` border, class name and brief description on the next line.
- **Function comments**: multi-line `//` blocks above the function; parameters documented as `param_name = description`.
- **Inline comments**: one space after the declaration, e.g. `int dim; // 2^n_qubits`.
- **No aspirational comments**: explain *why* (hidden constraints, invariants, workarounds), never *what* — identifiers already do that.
- **Math**: use Unicode directly (⟨⟩, †, µ, →); LaTeX-style prose for formulas.
- **No unnecessary abstractions**: three similar lines is better than a premature helper. Do not add error handling for scenarios that cannot happen.
- Match the style of the surrounding code. If in doubt, look at a nearby file in the same subsystem.

## Issues

One issue per distinct problem or proposal. Titles are symptom-first with the
component named (no version numbers in titles; versions go in the body).
Target versions, when stated, are intentions, never promises.

### Labels

Issues carry one TYPE label (`bug`, `feature`, `docs`, `ci`, `performance`,
`question`), one or more AREA labels (`transpiler`, `statevector`, `dm`,
`mps`, `clifford`, `qasm`, `circuit`, `noise`, `dag`, `primitives`,
`operators`, `algorithms`, `visualization`, and similar), plus `correctness`
when results are wrong or unavailable. Bugs additionally carry exactly one
severity label:

- `severity:critical` : silent wrong results, memory corruption, data loss, or a crash
  on a mainline path
- `severity:high` : a mainline capability is unavailable with no reasonable workaround
- `severity:medium` : a loud failure (clean throw, no silent wrongness) of a supported
  path, with a workaround or a scheduled fix
- `severity:low` : cosmetic or minor ergonomics

Tie-break: silent wrongness always outranks loud failure. Maintainers may
adjust labels after triage; suggesting them in the report is welcome but not
required.

### Bug reports

A good bug report includes, in this order:

- **Summary** — what is wrong, where, and why it happens (when known).
- **Version** — the release observed (the
  `LINDBLAD_VERSION_LABEL` macro).
- **Reproduction** — the smallest circuit or call sequence that triggers the
  bug. If an existing test pins the behavior, name it.
- **Expected vs. actual output** — including any relevant statevector
  amplitudes, measurement counts, or exception text.
- **Build environment** — OS, compiler version, CMake version.

If you are filing a report based on a comparison with Qiskit or another
reference simulator, include the reference output too. Reproduce the issue
yourself before filing.

### Feature requests

- **Summary** — the missing capability and who needs it.
- **Gap** — what currently fails or cannot be expressed (naming the exact
  throws is ideal: this project fails loud by design).
- **Proposed approach** — optional sketch; open design choices stated as open.

## Recognition

Contributors may be acknowledged by name in release notes, the CHANGELOG, and the [CONTRIBUTORS](CONTRIBUTORS) file at the author's discretion (LICENSE §6.6). This is voluntary and does not constitute compensation or transfer of any rights.
