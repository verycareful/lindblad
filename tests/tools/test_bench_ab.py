# Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
# SPDX-License-Identifier: LicenseRef-Lindblad-2.3
#
# This file is part of the Lindblad Quantum Computing Framework and is
# licensed under the Lindblad Software License Agreement, Version 2.3. The
# full text is in the LICENSE file at the root of the repository. Free for
# non-commercial and academic use; commercial use requires a separate
# Commercial License Agreement with the Author.

"""1.1.32.1 test wave: tools/bench_ab.py, the interleaved comparison of two builds.

The verdict of a row, the medians read from Google Benchmark's JSON and the
refusal of a noise floor that does not apply are tested directly, on made-up
figures. The whole script runs against two stub benchmarks, small Python
scripts that write the JSON a test gives them and note how they were called.
Nothing is measured.

Repo root resolution: LINDBLAD_REPO_ROOT env var (set by ctest), falling back
to the path of this file (tests/tools/ -> repo root two levels up).
"""

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(os.environ.get("LINDBLAD_REPO_ROOT",
                                Path(__file__).resolve().parents[2]))
SCRIPT = REPO_ROOT / "tools" / "bench_ab.py"

# Fractions that are exact in binary, so a ratio can lie on a bound.
QUARTER = 0.25
EIGHTH = 0.125
NUDGE = 2.0 ** -20


def load_script():
    spec = importlib.util.spec_from_file_location("bench_ab", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def median_row(name, real_time, unit="ms"):
    return {"name": name + "_median", "run_name": name, "run_type": "aggregate",
            "aggregate_name": "median", "real_time": real_time, "time_unit": unit}


class Classify(unittest.TestCase):
    """The verdict, from each round's ratio of before over after."""

    @classmethod
    def setUpClass(cls):
        cls.mod = load_script()

    def verdict(self, ratios, threshold=QUARTER, floor=None):
        """The row of rounds whose after side took 1 ms each."""
        return self.mod.classify(list(ratios), [1.0] * len(ratios), threshold, floor)

    def test_faster_when_every_round_clears_the_bound(self):
        row = self.verdict([1.5, 1.75, 2.0])
        self.assertEqual(row["verdict"], "FASTER")
        self.assertEqual((row["speedup"], row["ratio_lo"], row["ratio_hi"]), (1.75, 1.5, 2.0))
        self.assertEqual((row["before_ms"], row["after_ms"]), (1.75, 1.0))

    def test_slower_when_every_round_clears_the_bound(self):
        self.assertEqual(self.verdict([0.5, 0.625, 0.5])["verdict"], "SLOWER")

    def test_noisy_when_the_rounds_disagree_about_a_large_change(self):
        self.assertEqual(self.verdict([1.0, 1.5, 1.75])["verdict"], "NOISY")
        self.assertEqual(self.verdict([1.0, 0.5, 0.25])["verdict"], "NOISY")

    def test_same_when_the_median_moves_less_than_the_bound(self):
        self.assertEqual(self.verdict([1.0, 1.0, 1.0])["verdict"], "SAME")
        # One wild round does not make a change of the others.
        self.assertEqual(self.verdict([1.0, 3.0, 1.0])["verdict"], "SAME")

    def test_a_ratio_on_the_bound_has_not_cleared_it(self):
        for edge, beyond, name in ((1.0 + QUARTER, NUDGE, "FASTER"),
                                   (1.0 - QUARTER, -NUDGE, "SLOWER")):
            with self.subTest(verdict=name):
                self.assertEqual(self.verdict([edge, edge])["verdict"], "SAME")
                self.assertEqual(self.verdict([edge + beyond] * 2)["verdict"], name)
                self.assertEqual(self.verdict([edge - beyond] * 2)["verdict"], "SAME")

    def test_a_noise_floor_raises_the_bound_and_never_lowers_it(self):
        ratios = [1.2, 1.2]
        self.assertEqual(self.verdict(ratios, EIGHTH)["verdict"], "FASTER")
        raised = self.verdict(ratios, EIGHTH, floor=QUARTER)
        self.assertEqual((raised["verdict"], raised["bound"]), ("SAME", QUARTER))
        kept = self.verdict(ratios, QUARTER, floor=EIGHTH)
        self.assertEqual((kept["verdict"], kept["bound"]), ("SAME", QUARTER))
        self.assertEqual(kept["floor"], EIGHTH)

    def test_drift_that_moves_both_sides_cancels(self):
        row = self.mod.classify([2.0, 4.0, 8.0], [1.0, 2.0, 4.0], QUARTER, None)
        self.assertEqual((row["verdict"], row["ratio_lo"], row["ratio_hi"]), ("FASTER", 2.0, 2.0))
        # What each side drifted is shown beside it.
        self.assertEqual((row["spread_before"], row["spread_after"]), (1.5, 1.5))


class Medians(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = load_script()

    def read(self, rows):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "out.json"
            path.write_text(json.dumps({"benchmarks": rows}))
            return self.mod.medians(path)

    def test_every_unit_is_read_as_milliseconds(self):
        out, errors = self.read([median_row("ns", 2e6, "ns"), median_row("us", 2e3, "us"),
                                 median_row("ms", 2.0, "ms"), median_row("s", 2e-3, "s")])
        self.assertEqual(set(out), {"ns", "us", "ms", "s"})
        for name, value in out.items():
            self.assertAlmostEqual(value, 2.0, places=12, msg=name)
        self.assertEqual(errors, set())

    def test_only_the_median_of_a_benchmark_counts(self):
        mean = dict(median_row("a", 9.0), name="a_mean", aggregate_name="mean")
        single = {"name": "a", "run_name": "a", "run_type": "iteration", "real_time": 8.0,
                  "time_unit": "ms"}
        self.assertEqual(self.read([mean, median_row("a", 3.0), single]), ({"a": 3.0}, set()))

    def test_an_errored_row_is_named_and_has_no_time(self):
        out, errors = self.read([dict(median_row("bad", 1.0), error_occurred=True),
                                 median_row("good", 1.0)])
        self.assertEqual((out, errors), ({"good": 1.0}, {"bad"}))


class NoiseFloor(unittest.TestCase):
    """An A/A summary gives each row's floor, if it was made as this run is."""

    ARGS = SimpleNamespace(pin=True, rounds=4, repetitions=3, min_time=0.5)

    @classmethod
    def setUpClass(cls):
        cls.mod = load_script()

    def load(self, **changes):
        summary = {"same_binary": True, "pinned": True, "rounds": 4, "repetitions": 3,
                   "min_time_s": 0.5,
                   "rows": {"below": {"ratio_lo": 0.75, "ratio_hi": 1.125},
                            "above": {"ratio_lo": 0.875, "ratio_hi": 1.5},
                            "beside": {"ratio_lo": 1.125, "ratio_hi": 1.25},
                            "still": {"ratio_lo": 1.0, "ratio_hi": 1.0}}}
        summary.update(changes)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "summary.json"
            path.write_text(json.dumps(summary))
            return self.mod.load_noise_floor(path, self.ARGS)

    def test_the_floor_is_the_larger_side_of_the_range(self):
        self.assertEqual(self.load(), {"below": 0.25, "above": 0.5, "beside": 0.25, "still": 0.0})

    def test_a_run_of_two_binaries_is_no_floor(self):
        for same in (False, None):
            with self.assertRaises(SystemExit) as refused:
                self.load(same_binary=same)
            self.assertIn("not an A/A run", str(refused.exception))

    def test_other_conditions_are_refused_by_name(self):
        for key, value in (("pinned", False), ("rounds", 6), ("repetitions", 5),
                           ("min_time_s", 0.25)):
            with self.subTest(key=key), self.assertRaises(SystemExit) as refused:
                self.load(**{key: value})
            self.assertIn("(%s)" % key, str(refused.exception))


# A benchmark binary that writes what plan.json beside it holds for its side and
# round, and adds a line on how it was called to calls.jsonl.
STUB = """#!%s
import json, os, sys
from pathlib import Path
here = Path(__file__).resolve().parent
side = Path(__file__).stem
log = here / "calls.jsonl"
calls = [json.loads(l) for l in log.read_text().splitlines()] if log.exists() else []
turn = sum(c["side"] == side for c in calls)
with open(log, "a") as f:
    f.write(json.dumps({"side": side, "args": sys.argv[1:],
                        "env": {k: v for k, v in os.environ.items()
                                if k.startswith(("OMP_", "KMP_"))}}) + "\\n")
plan = json.loads((here / "plan.json").read_text())
if plan.get("status"):
    sys.exit(plan["status"])
out = next(a.split("=", 1)[1] for a in sys.argv if a.startswith("--benchmark_out="))
rounds = plan[side]
Path(out).write_text(json.dumps({"benchmarks": rounds[min(turn, len(rounds) - 1)]}))
"""


@unittest.skipIf(os.name == "nt", "the stub benchmarks are scripts started by their first line")
class EndToEnd(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        self.out = self.dir / "out"

    def run_ab(self, before, after, *extra, env=None, sides=("before", "after"), status=0):
        """before, after: a list of rounds, each a list of benchmark rows."""
        (self.dir / "plan.json").write_text(
            json.dumps({"before": before, "after": after, "status": status}))
        for side in ("before", "after"):
            path = self.dir / (side + ".py")
            # The two files differ, as two builds would.
            path.write_text(STUB % sys.executable + "# %s\n" % side)
            path.chmod(0o755)
        clean = {k: v for k, v in os.environ.items() if not k.startswith(("OMP_", "KMP_"))}
        clean.update(env or {})
        return subprocess.run(
            [sys.executable, str(SCRIPT), "--before", str(self.dir / (sides[0] + ".py")),
             "--after", str(self.dir / (sides[1] + ".py")), "--out", str(self.out), *extra],
            capture_output=True, text=True, env=clean)

    def calls(self):
        return [json.loads(l) for l in (self.dir / "calls.jsonl").read_text().splitlines()]

    def summary(self):
        return json.loads((self.out / "summary.json").read_text())

    def test_the_sides_take_turns_at_going_first(self):
        proc = self.run_ab([[median_row("a", 3.0)]], [[median_row("a", 1.0)]], "--rounds", "3")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual([c["side"] for c in self.calls()],
                         ["before", "after", "after", "before", "before", "after"])

    def test_the_summary_holds_the_rows_and_the_conditions(self):
        # Medians 4 and 1; the rounds' ratios are 3, 4 and 5.
        before = [[median_row("a", t), median_row("b", 1e6, "ns")] for t in (3.0, 4.0, 5.0)]
        proc = self.run_ab(before, [[median_row("a", 1.0), median_row("b", 1.0)]],
                           "--rounds", "3", "--repetitions", "2", "--min-time", "0.125",
                           "--threshold", "0.25", "--filter", "a|b", "--", "--extra=1")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        s = self.summary()
        self.assertEqual(set(s["rows"]), {"a", "b"})
        row = s["rows"]["a"]
        self.assertEqual((row["verdict"], row["speedup"], row["ratio_lo"], row["ratio_hi"]),
                         ("FASTER", 4.0, 3.0, 5.0))
        self.assertEqual(s["rows"]["b"]["verdict"], "SAME")
        self.assertEqual((s["rounds"], s["repetitions"], s["min_time_s"], s["threshold"]),
                         (3, 2, 0.125, 0.25))
        self.assertFalse(s["same_binary"])
        self.assertNotEqual(s["before"]["sha256"], s["after"]["sha256"])
        for args in (c["args"] for c in self.calls()):
            for wanted in ("--benchmark_repetitions=2", "--benchmark_min_time=0.125s",
                           "--benchmark_filter=a|b", "--extra=1"):
                self.assertIn(wanted, args)
        self.assertIn("FASTER 1", proc.stdout)
        self.assertEqual((self.out / "report.txt").read_text().strip(),
                         proc.stdout[proc.stdout.index("benchmark "):].strip())

    def test_one_binary_twice_is_a_noise_floor_run(self):
        before = [[median_row("a", t), median_row("new", 1.0)] for t in (1.0, 1.0, 1.25, 1.0)]
        proc = self.run_ab(before, [], "--rounds", "2", sides=("before", "before"))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertTrue(self.summary()["same_binary"])
        # Round 2's first call took 1.25 times as long, on the side after.
        self.assertEqual(self.summary()["rows"]["a"]["ratio_lo"], 0.8)
        floor = self.dir / "floor.json"
        summary = self.summary()
        del summary["rows"]["new"]
        floor.write_text(json.dumps(summary))
        (self.dir / "calls.jsonl").unlink()
        rows = [[median_row("a", 1.15), median_row("new", 1.15)]]
        proc = self.run_ab(rows, [[median_row("a", 1.0), median_row("new", 1.0)]],
                           "--rounds", "2", "--noise-floor", str(floor))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        verdicts = {n: r["verdict"] for n, r in self.summary()["rows"].items()}
        self.assertEqual(verdicts, {"a": "SAME", "new": "FASTER"})
        self.assertIn("not covered by the noise floor (bound = --threshold): new", proc.stdout)

    def test_a_name_on_one_side_only_fails_the_run(self):
        proc = self.run_ab([[median_row("a", 1.0), median_row("gone", 1.0)]],
                           [[median_row("a", 1.0)]], "--rounds", "2")
        self.assertEqual(proc.returncode, 1)
        self.assertEqual(self.summary()["one_sided"], ["gone"])
        self.assertIn("on one side only: gone", proc.stdout)

    def test_an_errored_benchmark_fails_the_run(self):
        # On both sides, so nothing is one-sided, and in one round only.
        bad = dict(median_row("bad", 1.0), error_occurred=True)
        good = [median_row("a", 1.0), median_row("bad", 1.0)]
        for side in ("before", "after"):
            with self.subTest(side=side):
                (self.dir / "calls.jsonl").unlink(missing_ok=True)
                rounds = {"before": [good], "after": [good], side: [good, [good[0], bad]]}
                proc = self.run_ab(rounds["before"], rounds["after"], "--rounds", "2")
                self.assertEqual(proc.returncode, 1)
                self.assertEqual(self.summary()["errors"][side], ["bad"])
                self.assertIn("ERRORED on the %s side: bad" % side, proc.stdout)

    def test_pinning_reaches_both_sides_and_is_recorded(self):
        rows = [[median_row("a", 1.0)]]
        pins = {"OMP_PLACES": "threads", "OMP_PROC_BIND": "close"}
        for pin in (False, True):
            with self.subTest(pin=pin):
                (self.dir / "calls.jsonl").unlink(missing_ok=True)
                proc = self.run_ab(rows, rows, "--rounds", "2", *(["--pin"] if pin else []))
                self.assertEqual(proc.returncode, 0, proc.stderr)
                self.assertEqual(self.summary()["pinned"], pin)
                self.assertEqual(len(self.calls()), 4)
                for call in self.calls():
                    self.assertEqual(call["env"], pins if pin else {})
                for key, value in pins.items():
                    self.assertEqual(self.summary()["omp_env"][key], value if pin else "(unset)")

    def test_the_wait_policy_and_block_time_are_recorded(self):
        rows = [[median_row("a", 1.0)]]
        self.run_ab(rows, rows, "--rounds", "2",
                    env={"OMP_WAIT_POLICY": "passive", "KMP_BLOCKTIME": "0"})
        env = self.summary()["omp_env"]
        self.assertEqual((env["OMP_WAIT_POLICY"], env["KMP_BLOCKTIME"]), ("passive", "0"))
        self.assertEqual(env["OMP_NUM_THREADS"], "(unset)")
        self.run_ab(rows, rows, "--rounds", "2")
        env = self.summary()["omp_env"]
        self.assertEqual((env["OMP_WAIT_POLICY"], env["KMP_BLOCKTIME"]), ("(unset)", "(unset)"))

    def test_one_round_is_refused_before_anything_runs(self):
        rows = [[median_row("a", 1.0)]]
        proc = self.run_ab(rows, rows, "--rounds", "1")
        self.assertEqual(proc.returncode, 2)
        self.assertIn("--rounds must be at least 2", proc.stderr)
        self.assertFalse((self.dir / "calls.jsonl").exists())

    def test_a_benchmark_that_ends_badly_stops_the_run(self):
        rows = [[median_row("a", 1.0)]]
        proc = self.run_ab(rows, rows, "--rounds", "2", status=3)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("exited with status 3", proc.stderr)
        self.assertFalse((self.out / "summary.json").exists())


if __name__ == "__main__":
    unittest.main()
