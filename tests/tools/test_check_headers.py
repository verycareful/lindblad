#!/usr/bin/env python3
# Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
# SPDX-License-Identifier: LicenseRef-Lindblad-2.3
#
# This file is part of the Lindblad Quantum Computing Framework and is
# licensed under the Lindblad Software License Agreement, Version 2.3. The
# full text is in the LICENSE file at the root of the repository. Free for
# non-commercial and academic use; commercial use requires a separate
# Commercial License Agreement with the Author.

"""Unit tests for tools/check_headers.py, and the check over the tree itself."""

import importlib.util
import os
import subprocess
import tempfile
import unittest
from datetime import date
from pathlib import Path

_ENV_ROOT = os.environ.get("LINDBLAD_REPO_ROOT")
REPO_ROOT = Path(_ENV_ROOT) if _ENV_ROOT else Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "check_headers", REPO_ROOT / "tools" / "check_headers.py")
check_headers = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(check_headers)


def header(year) -> str:
    return (f"// Copyright (c) {year} Sricharan Suresh (github.com/verycareful)\n"
            f"// {check_headers.SPDX}\n")


class CheckHead(unittest.TestCase):
    def test_a_full_header_passes(self):
        self.assertEqual(check_headers.check_head(header(check_headers.FIRST_YEAR)), [])

    def test_the_current_year_passes(self):
        self.assertEqual(check_headers.check_head(header(date.today().year)), [])

    def test_an_empty_file_has_both_findings(self):
        self.assertEqual(len(check_headers.check_head("")), 2)

    def test_another_licence_is_reported(self):
        head = header(check_headers.FIRST_YEAR).replace(check_headers.SPDX,
                                                         "SPDX-License-Identifier: MIT")
        self.assertEqual(len(check_headers.check_head(head)), 1)

    def test_a_bad_year_is_reported(self):
        for year in (check_headers.FIRST_YEAR - 1, date.today().year + 1, "26", "2026-2027"):
            with self.subTest(year=year):
                self.assertEqual(len(check_headers.check_head(header(year))), 1)


class SourceFiles(unittest.TestCase):
    def test_new_source_files_are_listed_and_ignored_ones_are_not(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            subprocess.run(["git", "init", "-q", str(root)], check=True)
            for name in ("a.cpp", "CMakeLists.txt", "notes.md", "skipped.py"):
                (root / name).write_text("x\n", encoding="utf-8")
            (root / ".gitignore").write_text("skipped.py\n", encoding="utf-8")
            names = {p.name for p in check_headers.source_files(root)}
        self.assertEqual(names, {"a.cpp", "CMakeLists.txt"})


class Tree(unittest.TestCase):
    def test_every_source_file_has_its_header(self):
        try:
            files = check_headers.source_files(REPO_ROOT)
        except (OSError, subprocess.CalledProcessError):
            self.skipTest("not a git checkout")
        bad = [p.relative_to(REPO_ROOT).as_posix() for p in files
               if check_headers.check_head("\n".join(
                   p.read_text(encoding="utf-8").splitlines()[:check_headers.HEAD_LINES]))]
        self.assertEqual(bad, [])


if __name__ == "__main__":
    unittest.main()
