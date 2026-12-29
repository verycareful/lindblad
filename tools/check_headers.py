#!/usr/bin/env python3
# Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
# SPDX-License-Identifier: LicenseRef-Lindblad-2.3
#
# This file is part of the Lindblad Quantum Computing Framework and is
# licensed under the Lindblad Software License Agreement, Version 2.3. The
# full text is in the LICENSE file at the root of the repository. Free for
# non-commercial and academic use; commercial use requires a separate
# Commercial License Agreement with the Author.

"""Fail when a source file lacks its SPDX line or its copyright line.

Both must be in the first HEAD_LINES lines. The copyright line names one year,
the year the file was written: a range, a two-digit year, a year before the
project's first or a year after the current one is a finding.

Checked: C++, Python, shell, CMake and YAML files that git tracks, and new ones
it does not ignore. Not checked: Markdown, golden files and benchmark circuits,
which are documents or data, and LICENSE, NOTICE and similar plain text.

Usage:
    python tools/check_headers.py

Exit codes: 0 clean, 1 findings, 2 the scan could not run or found no source
file, so a broken listing cannot pass as a clean one.
"""

import re
import subprocess
import sys
from datetime import date
from pathlib import Path

HEAD_LINES = 5
FIRST_YEAR = 2026
SPDX = "SPDX-License-Identifier: LicenseRef-Lindblad-2.3"
COPYRIGHT = re.compile(
    r"Copyright \(c\) (\d{4}) Sricharan Suresh \(github\.com/verycareful\)")
SOURCE_SUFFIXES = {".cpp", ".hpp", ".py", ".sh", ".cmake", ".yml", ".yaml"}
SOURCE_NAMES = {"CMakeLists.txt"}


def source_files(root: Path):
    """Source files git tracks, plus new ones it does not ignore."""
    out = subprocess.run(
        ["git", "-C", str(root), "ls-files", "-z", "-co", "--exclude-standard"],
        capture_output=True, check=True).stdout
    paths = [root / name.decode("utf-8") for name in out.split(b"\0") if name]
    return [p for p in paths
            if (p.suffix in SOURCE_SUFFIXES or p.name in SOURCE_NAMES) and p.is_file()]


def check_head(head: str):
    """Return the findings for the first lines of one file."""
    findings = []
    if SPDX not in head:
        findings.append(f"no '{SPDX}' in the first {HEAD_LINES} lines")
    match = COPYRIGHT.search(head)
    if not match:
        findings.append(f"no copyright line with a single year in the first {HEAD_LINES} lines")
    elif not FIRST_YEAR <= int(match.group(1)) <= date.today().year:
        findings.append(f"copyright year {match.group(1)} is outside "
                        f"{FIRST_YEAR} to {date.today().year}")
    return findings


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    try:
        files = source_files(root)
    except (OSError, subprocess.CalledProcessError) as err:
        print(f"check_headers: cannot list the files in {root}: {err}", file=sys.stderr)
        return 2
    if not files:
        print("check_headers: no source files found to check", file=sys.stderr)
        return 2

    offenders = 0
    for path in files:
        head = "\n".join(path.read_text(encoding="utf-8").splitlines()[:HEAD_LINES])
        findings = check_head(head)
        if findings:
            offenders += 1
            print(f"  {path.relative_to(root).as_posix()}: {'; '.join(findings)}")
    if offenders:
        print(f"check_headers: {offenders} of {len(files)} source files need a header.")
        return 1
    print(f"check_headers: {len(files)} source files, all with their header.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
