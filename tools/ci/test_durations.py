# Copyright 2026 Open Rattle contributors
# SPDX-License-Identifier: Apache-2.0
"""durations.py: the real times of the shards come back out of the logs, the defaults are medians of whole shards,
and nothing is claimed about a run that was not green."""
import datetime
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import durations as D  # noqa: E402

NOW = datetime.datetime(2026, 12, 30, 12, 0, 0, tzinfo=datetime.timezone.utc)
RECENT, OLD = "2026-12-29T05:00:00Z", "2026-12-01T05:00:00Z"


def timing_line(**over):
    data = {"all": False, "kind": "tests", "limit": 120, "of": 2, "planned": 1800, "real": 1750, "shard": 1,
            "status": 0, "targets": ["//tests/x:one_test", "//tests/x:two_test"], "ws": "rattle"}
    data.update(over)
    return "rattle-ci-timing " + json.dumps(data, sort_keys=True) + "\n"


def shard(job_id, name, conclusion="success"):
    return {"id": job_id, "name": name, "conclusion": conclusion}


class FakeGh:
    """Answers `gh api` from a table keyed by a piece of the URL; remembers every call."""

    def __init__(self, answers):
        self.answers = answers
        self.calls = []

    def __call__(self, cmd, **kwargs):
        joined = " ".join(cmd)
        self.calls.append(joined)
        for key, payload in self.answers.items():
            if key in joined:
                out = payload if isinstance(payload, str) else json.dumps(payload)
                return types.SimpleNamespace(returncode=0, stdout=out, stderr="")
        return types.SimpleNamespace(returncode=1, stdout="", stderr="no answer for " + joined)


class Log(unittest.TestCase):
    def test_the_marker_line_and_the_passed_lines_come_out_of_a_log(self):
        """A real job log prefixes every line with its time; the marker word, not the start of the line, is the sign."""
        text = ("building\n" + "2026-12-30T02:23:45.1234567Z " + timing_line(planned=900, real=1010)
                + "2026-12-30T02:24:45.1234567Z //tests/x:one_test        PASSED in 12.5s\n"
                + "//tests/x:two_test                                     PASSED in 0.0s\n")
        data, passed = D.parse_log(text)
        self.assertIsNotNone(data)
        self.assertEqual((data["planned"], data["real"]), (900, 1010))
        self.assertEqual(passed, [("//tests/x:one_test", 12.5), ("//tests/x:two_test", 0.0)])

    def test_the_last_marked_line_wins_when_a_job_ran_twice(self):
        data = D.parse_log(timing_line(real=100) + timing_line(real=999))[0]
        self.assertIsNotNone(data)
        self.assertEqual(data["real"], 999)

    def test_an_unmarked_brace_and_a_json_cut_short_are_no_observation(self):
        plain = '{"kind": "tests", "planned": 9, "real": 3, "targets": [], "shard": 1, "of": 1, "ws": "r"}\n'
        self.assertIsNone(D.parse_log("some Bazel line " + plain)[0])
        self.assertIsNone(D.parse_log(plain)[0])          # a brace at the start of a line is not the marker either
        self.assertIsNone(D.parse_log('rattle-ci-timing {"planned": 9, "rea\n')[0])
        self.assertIsNone(D.parse_log("")[0])
        self.assertEqual(D.parse_log(None)[1], [])

    def test_a_marked_line_that_is_not_of_the_shape_of_run_is_no_observation(self):
        """A number as a string, a bool, or a target that is no Bazel label would end in a TypeError where the
        numbers are used, so such a line is no observation of this tool either."""
        self.assertIsNone(D.parse_log(timing_line(planned="x"))[0])
        self.assertIsNone(D.parse_log(timing_line(real=True))[0])
        self.assertIsNone(D.parse_log(timing_line(targets=["tests/x:one_test"]))[0])
        self.assertIsNotNone(D.parse_log(timing_line(planned=900.5, real=1000.25))[0])


class Collect(unittest.TestCase):
    def fake(self):
        good_log = ("out\n" + timing_line()
                    + "//tests/x:one_test  PASSED in 12.5s\n//tests/x:two_test  PASSED in 4.0s\n")
        return FakeGh({
            "workflows/ci.yml/runs": {"workflow_runs": [
                {"id": 11, "status": "completed", "created_at": RECENT},
                {"id": 12, "status": "in_progress", "created_at": RECENT},
                {"id": 13, "status": "completed", "created_at": OLD}]},
            "workflows/nightly.yml/runs": {"workflow_runs": [
                {"id": 21, "status": "completed", "created_at": RECENT}]},
            "runs/11/jobs": {"jobs": [
                shard(101, "Rattle tests, shard 1 of 2"),
                shard(102, "Rattle proofs, shard 1 of 1", conclusion="cancelled"),
                shard(109, "stage 1, tests of the scripts")]},
            "runs/21/jobs": {"jobs": [shard(201, "tests, shard 1 of 1")]},
            "jobs/101/logs": good_log,
            "jobs/201/logs": "a night log from before the line existed\n",
        })

    def test_collect_reads_both_workflows_and_leaves_the_runs_outside_the_window_alone(self):
        gh = self.fake()
        doc = D.collect("o/r", 7, runner=gh, now=NOW)
        self.assertEqual(doc["runs_read"], 2)                       # 12 is still running, 13 is too old
        self.assertEqual([s["run"] for s in doc["shards"]], [11])
        self.assertEqual(doc["shards"][0]["kind"], "tests")         # the name of the job says, not the line
        self.assertEqual(doc["shards"][0]["workflow"], "ci.yml")
        self.assertEqual(len(doc["tests"]), 2)
        self.assertEqual(doc["tests"][0]["run"], 11)

    def test_a_job_that_did_not_finish_green_gives_no_observation(self):
        gh = self.fake()
        doc = D.collect("o/r", 7, runner=gh, now=NOW)
        self.assertEqual(doc["missing_line"], 1)                    # 201 is green and left no line
        self.assertEqual(doc["refused_logs"], 0)
        self.assertFalse(any("jobs/102/logs" in call for call in gh.calls))   # 102 was cancelled: no log asked

    def test_the_second_page_of_a_job_list_is_read_too(self):
        """`gh api --paginate` prints one JSON document per page here; only reading every document reads every job."""
        gh = self.fake()
        gh.answers["runs/21/jobs"] = (json.dumps({"jobs": [shard(201, "tests, shard 1 of 2")]})
                                      + json.dumps({"jobs": [shard(202, "tests, shard 2 of 2")]}))
        doc = D.collect("o/r", 7, runner=gh, now=NOW)
        self.assertEqual(doc["missing_line"], 1)      # 201 is green and left no line
        self.assertEqual(doc["refused_logs"], 1)      # 202 is green from the second page: its log was asked

    def test_the_log_of_a_job_that_is_not_a_shard_is_never_asked(self):
        gh = self.fake()
        D.collect("o/r", 7, runner=gh, now=NOW)
        self.assertFalse(any("jobs/109/logs" in call for call in gh.calls))

    def test_the_anchor_keeps_other_shard_jobs_out_and_the_libraries_shards_are_marked(self):
        """`antt tests, shard 1 of 10` ends like a Rattle shard but is no shard of the Rattle runs; the proofs that
        wait for the proved libraries are shards of the run and say so in their name."""
        gh = self.fake()
        gh.answers["runs/11/jobs"] = {"jobs": [shard(101, "Rattle tests, shard 1 of 2"),
                                                shard(110, "antt tests, shard 1 of 10"),
                                                shard(111, "Rattle proofs with the libraries, shard 1 of 3")]}
        gh.answers["jobs/111/logs"] = timing_line(kind="proofs")
        doc = D.collect("o/r", 7, runner=gh, now=NOW)
        self.assertFalse(any("jobs/110/logs" in call for call in gh.calls))
        self.assertEqual([s["kind"] for s in doc["shards"] if s["libraries"]], ["proofs"])
        self.assertEqual([s["kind"] for s in doc["shards"] if not s["libraries"]], ["tests"])

    def test_the_budget_stops_the_logs_inside_a_run_too(self):
        """`--max-logs` is the most logs of the whole window, so a run with more green shards than the budget left
        asks no more, and the note says where the window ended."""
        gh = self.fake()
        gh.answers["runs/11/jobs"] = {"jobs": [shard(101, "Rattle tests, shard 1 of 3"),
                                                shard(102, "Rattle tests, shard 2 of 3"),
                                                shard(103, "Rattle tests, shard 3 of 3")]}
        gh.answers["jobs/102/logs"] = timing_line()
        gh.answers["jobs/103/logs"] = timing_line()
        doc = D.collect("o/r", 7, runner=gh, max_logs=2, now=NOW)
        self.assertEqual(doc["logs_read"], 2)
        self.assertFalse(any("jobs/103/logs" in call for call in gh.calls))
        self.assertTrue(any(note.startswith("stopped at 2 logs") for note in doc["notes"]))

    def test_the_logs_are_asked_with_the_flag_that_lets_escape_sequences_through(self):
        """Newer `gh` refuses a log that holds terminal escape sequences and gives no log at all without
        `--allow-escape-sequences`; the flag is what keeps the logs of a real runner readable."""
        class NoEscape(FakeGh):
            def __call__(self, cmd, **kwargs):
                if "/logs" in " ".join(cmd) and "--allow-escape-sequences" not in cmd:
                    return types.SimpleNamespace(returncode=1, stdout="", stderr="escape sequences are not allowed")
                return super().__call__(cmd, **kwargs)

        gh = NoEscape(self.fake().answers)
        doc = D.collect("o/r", 7, runner=gh, now=NOW)
        self.assertEqual([s["run"] for s in doc["shards"]], [11])   # the flag let the log through and it was read


class Window(unittest.TestCase):
    def test_the_window_that_refused_every_log_fails_and_says_why(self):
        """A window whose every log was refused says nothing about the week: the command fails instead of writing
        an empty document that the night could read as collected."""
        gh = FakeGh({
            "workflows/ci.yml/runs": {"workflow_runs": [{"id": 11, "status": "completed", "created_at": RECENT}]},
            "workflows/nightly.yml/runs": {"workflow_runs": []},
            "runs/11/jobs": {"jobs": [shard(101, "Rattle tests, shard 1 of 1")]},
        })   # no answer for jobs/101/logs: the one log it asked for was refused
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "durations.json"
            self.assertEqual(D.main(["collect", "--repo", "o/r", "--days", "7", "--out", str(out)], runner=gh), 1)
            self.assertFalse(out.exists())


class Proposal(unittest.TestCase):
    CURRENT = {"about": "the hand-written file", "defaults": {"tests": 4, "proofs": 100}, "packages": {},
               "targets": {"b:old_test": 300}}

    @staticmethod
    def shard(labels, planned, real, kind="proofs", limit=120):
        return {"kind": kind, "planned": planned, "real": real, "targets": labels, "limit": limit}

    def test_the_default_is_the_median_of_whole_shards_and_a_verdict_shard_is_not_counted(self):
        shards = [self.shard([f"//p{i % 4}:t{i}_test" for i in range(20)], 2000, 2400),      # 120 each
                  self.shard([f"//p{i % 4}:t{i}_test" for i in range(40)], 4000, 1600),      # 40 each
                  self.shard(["//compiler:bootstrap_verdict_test"], 9000, 30000, limit=350)]  # a verdict: not a shard
        got = D.propose({"shards": shards, "tests": [], "days": 7}, self.CURRENT)
        self.assertEqual(got["defaults"]["proofs"], 80.0)           # median of 120 and 40, not the 30000 of the verdict

    def test_a_slow_test_is_not_counted_twice_in_the_default_and_its_own_time(self):
        """One 900 s test and nine small ones in a shard of 1000 s: the slow test leaves the seconds and the target
        count of its shard, so the proposal does not pay it once in the default and once as its own time."""
        slow = "//a:slow_test"
        shards = [{"kind": "proofs", "planned": 1000, "real": 1000, "limit": 120, "run": 1, "shard": 1, "of": 1,
                   "targets": [slow] + [f"//a:t{i}_test" for i in range(9)]}]
        tests = [{"label": slow, "seconds": 900, "run": 1}, {"label": slow, "seconds": 920, "run": 2}]
        got = D.propose({"shards": shards, "tests": tests, "days": 7}, self.CURRENT)
        self.assertEqual(got["defaults"]["proofs"], 11.1)          # (1000 - 900) / 9: the seconds it took in that run
        self.assertEqual(got["targets"]["a:slow_test"], 910)       # the median of 900 and 920, rounded to ten

    def test_a_shard_that_took_the_libraries_from_the_cache_gives_no_value(self):
        """core and std were proved by the job `rattle-libraries` there, so the shard's time is not what a shard of
        its kind pays; it stays in the report, which asks of one run and not of the median."""
        shards = [self.shard(["//a:t_test"], 100, 200),
                  dict(self.shard(["//b:t_test"], 100, 900), libraries=True)]
        got = D.propose({"shards": shards, "tests": [], "days": 7}, self.CURRENT)
        self.assertEqual(got["defaults"]["proofs"], 200.0)

    def test_a_default_without_any_measurement_of_its_kind_stays_as_written(self):
        got = D.propose({"shards": [self.shard(["//a:x_test"], 10, 20)], "tests": [], "days": 7}, self.CURRENT)
        self.assertEqual(got["defaults"]["proofs"], 20.0)           # measured: one shard of one target
        self.assertEqual(got["defaults"]["tests"], 4)               # nothing of its kind was measured: stays as written

    def test_a_test_needs_two_runs_and_twenty_seconds_to_get_a_time_of_its_own(self):
        tests = [{"label": "//a:x_test", "seconds": 30, "run": 1}, {"label": "//a:x_test", "seconds": 50, "run": 2},
                 {"label": "//a:quick_test", "seconds": 12, "run": 1}, {"label": "//a:quick_test", "seconds": 14, "run": 2},
                 {"label": "//a:solo_test", "seconds": 60, "run": 1}]
        got = D.propose({"shards": [], "tests": tests, "days": 7}, self.CURRENT)["targets"]
        self.assertEqual(got["a:x_test"], 40)                       # the median of 30 and 50, rounded to ten
        self.assertNotIn("a:quick_test", got)                       # below twenty seconds it belongs to the default
        self.assertNotIn("a:solo_test", got)                        # one run is not two runs

    def test_an_old_target_without_a_new_measurement_survives(self):
        got = D.propose({"shards": [], "tests": [], "days": 7}, self.CURRENT)
        self.assertEqual(got["targets"]["b:old_test"], 300)
        self.assertEqual(got["packages"], {})

    def test_the_proposed_file_says_that_its_times_are_weights_and_not_wall_time(self):
        got = D.propose({"shards": [], "tests": [], "days": 7}, self.CURRENT)
        self.assertIn("weights for balancing the shards, not wall time", got["about"])

    def test_the_changes_name_only_what_moved_by_more_than_a_quarter(self):
        proposed = D.propose({"shards": [self.shard(["//a:t_test"], 100, 150)], "tests": [{"label": "//c:slow_test", "seconds": 31, "run": 1},
                                                                                          {"label": "//c:slow_test", "seconds": 29, "run": 2}],
                              "days": 7}, self.CURRENT)
        moved = D.changes(proposed, self.CURRENT)
        self.assertIn("default proofs: 100 -> 150", moved)
        self.assertIn("c:slow_test: new -> 30", moved)
        self.assertNotIn("default tests: 4 -> 4", moved)


class Report(unittest.TestCase):
    CURRENT = {"about": "", "defaults": {"tests": 4, "proofs": 100}, "packages": {}, "targets": {}}

    def test_the_report_names_the_shard_that_took_more_than_twice_its_estimate(self):
        obs = {"runs_read": 2, "shards": [
            {"kind": "tests", "shard": 2, "of": 3, "run": 11, "planned": 100, "real": 250, "targets": ["//a:x_test"]},
            {"kind": "tests", "shard": 1, "of": 3, "run": 11, "planned": 100, "real": 95, "targets": ["//a:y_test"]},
            {"kind": "proofs", "shard": 1, "of": 1, "run": 21, "planned": 600, "real": 640, "targets": ["//a:p"]}],
            "tests": [], "notes": []}
        text = D.report_text(obs, self.CURRENT)
        self.assertIn("| tests | 2 |", text)
        self.assertIn("shard 2/3", text)
        self.assertNotIn("No shard took more than twice its estimate.", text)

    def test_a_quiet_window_says_so_instead_of_naming_nothing(self):
        obs = {"runs_read": 1, "shards": [{"kind": "proofs", "shard": 1, "of": 1, "run": 21, "planned": 600,
                                           "real": 640, "targets": ["//a:p"]}], "tests": [], "notes": []}
        self.assertIn("No shard took more than twice its estimate.", D.report_text(obs, self.CURRENT))

    def test_an_own_time_far_from_the_written_weight_is_listed(self):
        obs = {"runs_read": 1, "shards": [],
               "tests": [{"label": "//a:slow_test", "seconds": 900, "run": 1}, {"label": "//a:slow_test", "seconds": 950, "run": 2}],
               "notes": []}
        current = {"defaults": {"tests": 4}, "packages": {}, "targets": {"a:slow_test": 300}}
        self.assertIn("a:slow_test", D.report_text(obs, current))


if __name__ == "__main__":
    unittest.main()
