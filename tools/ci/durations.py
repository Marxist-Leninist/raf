#!/usr/bin/env python3
# Copyright 2026 Open Rattle contributors
# SPDX-License-Identifier: Apache-2.0
"""What the shards really took, read back from the logs, into a scoreboard and a proposal for `bazel_timings.json`.

    python3 tools/ci/durations.py collect --repo OWNER/REPO [--days 7] [--out FILE]
    python3 tools/ci/durations.py timings --in FILE [--current tools/ci/bazel_timings.json] --out NEW
    python3 tools/ci/durations.py report  --in FILE [--summary FILE]

`collect` asks GitHub for the finished runs of `ci` and `nightly` of the last `--days` days and reads the log of every
shard job that ended green. Two things come out of a log: the `rattle-ci-timing` line that `bazel_select.py run`
leaves (expected seconds, real seconds, the targets of the shard), and the `PASSED in` lines, which give a slow test
its own time. The shards file of a run lives one day and says nothing after that; a log lives ninety days, so the
log is the durable source. GitHub is asked through `gh` only, like tools/ci/lanes.py, and nothing is ever written to
GitHub. A job that did not finish green gives no observation: a stopped shard measures its limit, not its work.

`timings` turns the observations into a proposal for `tools/ci/bazel_timings.json`: for every test that was slow in
at least two runs the median of its own time, and for everything without a time of its own the median of the real
seconds per target over whole shards — the same scaling by which the hand-written file came to be (docs/ci.md,
"Which weights are measured and which are scaled"). Entries of the current file that were not measured are carried
over, so a proposal never loses a number silently. A person reads it and opens the pull request with it.

`report` answers the question the split cannot answer alone — how far are the estimate and the real time apart, per
shard — for the summary of the nightly job that runs this.

Standard library only; `gh` is the only other thing it needs.
"""
import argparse
import datetime
import json
import re
import subprocess
import sys
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
WORKFLOWS = ("ci.yml", "nightly.yml")
# `ci.yml` names its shards "Rattle tests, shard 3 of 6", the night names them "tests, shard 3 of 6", and the proofs
# that wait for the proved libraries "Rattle proofs with the libraries, shard 3 of 6". `job_logs` matches the name
# with `SHARD_JOB.match`, so a name that merely ends alike, as "antt tests, shard 2 of 10", is no shard of these runs.
SHARD_JOB = re.compile(r"(?:Rattle )?(tests|proofs)( with the libraries)?, shard (\d+) of (\d+)$")
TIMING = re.compile(r"rattle-ci-timing (\{.*\})", re.M)  # the word marks it: a job log prefixes every line with its time
PASSED = re.compile(r"(//[^\s]+)\s+PASSED in ([0-9.]+)s")
NEEDED_KEYS = {"kind", "planned", "real", "targets", "shard", "of", "ws"}
# A shard whose time limit is this or more holds one verdict of its own (bazel_select.py HEAVY_LIMIT_MINUTES): its
# time is the closure of the whole compiler and says nothing about the cost of a target.
HEAVY_LIMIT = 300
MIN_OBS = 2               # an own time needs two runs before it counts as one
MIN_OWN_SECONDS = 20      # below this a test belongs in the default, not in `targets` (the 25 December rule)
ROUND_TO = 10             # the file's numbers are rounded to ten seconds


def gh(*args, runner=subprocess.run):
    """`gh` asked as a subprocess, like tools/ci/lanes.py. A job log holds bytes of any test output, so the reading
    is utf-8 with a replacement rather than the machine's own code page: one odd byte must not lose a whole log."""
    done = runner(["gh", *args], capture_output=True, text=True, encoding="utf-8", errors="replace")
    return done.returncode, done.stdout, done.stderr


def documents(text):
    """The JSON documents in `text` one after another. `gh api --paginate` on an endpoint whose answer holds an array
    inside an object prints one document per page and does not merge them: every list reading goes through here."""
    out = []
    decoder = json.JSONDecoder()
    at = 0
    while at < len(text):
        while at < len(text) and text[at].isspace():
            at += 1
        if at == len(text):
            break
        value, at = decoder.raw_decode(text, at)
        out.append(value)
    return out


def is_number(value):
    """A number that is not a bool: `"planned": "x"` or `true` is no count of seconds."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def is_a_shard(data):
    """The shape `bazel_select.py run` writes: numbers for the times and the limit, numbers for the shard and its
    count, a workspace, and targets that are Bazel labels. A marked line of another shape is no observation of this
    tool, and taking it would end in a TypeError where the numbers are used."""
    if not (is_number(data["planned"]) and is_number(data["real"])):
        return False
    if not (is_number(data["shard"]) and is_number(data["of"])):
        return False
    if not isinstance(data["ws"], str):
        return False
    if data.get("limit") is not None and not is_number(data["limit"]):
        return False
    return all(isinstance(t, str) and t.startswith("//") for t in data["targets"])


def parse_log(text):
    """(the timing line as a dict or None, [(label, seconds)] from the PASSED lines). The last marked line wins (a
    restarted job appends); an unmarked brace is Bazel's own output, a JSON cut short in a stopped job is nothing,
    and a marked line that is not of the shape of `run` is no observation either."""
    found = None
    for line in reversed(TIMING.findall(text or "")):
        try:
            data = json.loads(line)
        except ValueError:
            continue
        if isinstance(data, dict) and NEEDED_KEYS <= set(data) and is_a_shard(data):
            found = data
            break
    return found, [(label, float(secs)) for label, secs in PASSED.findall(text or "")]


def runs_of(repo, days, runner=subprocess.run, now=None):
    """The finished runs of `ci` and `nightly` of the window: [(run id, workflow, created at)]."""
    reference = now or datetime.datetime.now(datetime.timezone.utc)
    cutoff = (reference - datetime.timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%SZ")
    out = []
    for workflow in WORKFLOWS:
        code, text, err = gh("api", "--paginate", f"repos/{repo}/actions/workflows/{workflow}/runs?per_page=100",
                             runner=runner)
        if code != 0:
            raise RuntimeError(f"the runs of {workflow} could not be read: {err[-200:]}")
        for answer in documents(text):
            for run in answer.get("workflow_runs", []):
                if run.get("status") == "completed" and (run.get("created_at") or "") >= cutoff:
                    out.append((run["id"], workflow, run["created_at"]))
    return out


def job_logs(repo, run_id, budget, runner=subprocess.run):
    """Of the green shard jobs of one run: (shard observations, [(label, seconds, run id)], jobs that left no line,
    logs that did not come, logs that were asked for, logs of the budget that remain). Every page of the job list is
    read, not only the first, and at most `budget` logs are asked of the run, so `--max-logs` holds inside a run."""
    code, text, err = gh("api", "--paginate", f"repos/{repo}/actions/runs/{run_id}/jobs?per_page=100", runner=runner)
    if code != 0:
        raise RuntimeError(f"the jobs of run {run_id} could not be read: {err[-200:]}")
    jobs = [job for answer in documents(text) for job in answer.get("jobs", [])]
    shards, tests, missing, refused, asked = [], [], 0, 0, 0
    for job in jobs:
        name = SHARD_JOB.match(job.get("name") or "")
        if not name or job.get("conclusion") != "success":
            continue
        if asked >= budget:
            break
        asked += 1
        code, log, _ = gh("api", "--allow-escape-sequences", f"repos/{repo}/actions/jobs/{job['id']}/logs", runner=runner)
        if code != 0:
            refused += 1
            continue
        data, passed = parse_log(log)
        if data is None:
            missing += 1
        else:
            shards.append(dict(data, kind=name.group(1), libraries=name.group(2) is not None,
                               shard=int(name.group(3)), of=int(name.group(4)), run=run_id))
        tests += [(label, secs, run_id) for label, secs in passed]
    return shards, tests, missing, refused, asked, budget - asked


def collect(repo, days, max_logs=400, runner=subprocess.run, now=None):
    """The document of the window: shard timings and test lines, with honest counts of what could not be read."""
    runs = runs_of(repo, days, runner=runner, now=now)
    shards, tests, missing, refused, logs, notes = [], [], 0, 0, 0, []
    left = max_logs
    for at, (run_id, workflow, created) in enumerate(runs):
        if left <= 0:
            notes.append(f"stopped at {max_logs} logs: {at} of {len(runs)} runs were read")
            break
        got, passed, miss, fail, asked, left = job_logs(repo, run_id, left, runner=runner)
        for shard in got:
            shard["workflow"] = workflow
            shard["created_at"] = created
        shards += got
        tests += passed
        missing += miss
        refused += fail
        logs += asked
    return {"days": days, "runs_read": len(runs), "logs_read": logs, "shards": shards,
            "tests": [{"label": label, "seconds": secs, "run": run} for label, secs, run in tests],
            "missing_line": missing, "refused_logs": refused, "notes": notes}


def seconds_per_target(shards, kind, own=None, by_run=None):
    """Median of the real seconds per target over the shards of `kind` that hold no verdict of their own, or None.
    The tests that have a time of their own leave both the seconds and the target count of their shard, so a slow
    test is not counted twice (once in the shard's seconds, once as its own time); a shard that holds nothing else
    gives no value. The shards that took the libraries from the cache give no value either: core and std were proved
    by the job `rattle-libraries`, so their time is not what a shard of its kind pays."""
    own = own or {}
    by_run = by_run or {}
    values = []
    for s in shards:
        if s.get("kind") != kind or s.get("libraries") or (s.get("limit") and s["limit"] >= HEAVY_LIMIT):
            continue
        targets = s.get("targets", [])
        rest = [t for t in targets if t.lstrip("/") not in own]
        if not rest:
            continue
        if len(rest) == len(targets):
            values.append(s["real"] / max(len(targets), 1))
            continue
        # the seconds the slow tests of this shard took in this run, or their own time when no line of it says
        held = by_run.get(s.get("run"), {})
        gone = sum(held.get(t.lstrip("/"), own[t.lstrip("/")]) for t in targets if t.lstrip("/") in own)
        if s["real"] > gone:
            values.append((s["real"] - gone) / len(rest))
    return round(median(values), 1) if values else None


def own_times(tests):
    """{label: (median seconds, how often seen)} over the PASSED lines, with the leading `//` taken off the labels."""
    seen = {}
    for item in tests:
        seen.setdefault(item["label"].lstrip("/"), []).append(item["seconds"])
    return {label: (round(median(times), 1), len(times)) for label, times in seen.items()}


def seconds_by_run(tests):
    """{run id: {label without `//`: the seconds it took there}}, the most of one label in one run."""
    out = {}
    for item in tests:
        label = item["label"].lstrip("/")
        day = out.setdefault(item["run"], {})
        if item["seconds"] > day.get(label, 0):
            day[label] = item["seconds"]
    return out


def own_labels(tests):
    """{label: median seconds} of the tests that get a time of their own: slow in at least two runs (MIN_OBS) and
    long enough to be one (MIN_OWN_SECONDS)."""
    return {label: secs for label, (secs, seen) in own_times(tests).items()
            if seen >= MIN_OBS and secs >= MIN_OWN_SECONDS}


def propose(obs, current, made=""):
    """The proposed file: defaults from whole shards, own times of the slow tests, everything else carried over."""
    about = (f"{'Generated ' + made + ' by ' if made else 'Generated by '}python3 tools/ci/durations.py timings from "
             f"{len(obs['shards'])} shard timings and {len(obs['tests'])} PASSED lines of the finished runs of "
             f"{obs['days']} days (docs/ci.md). The defaults are the median of real seconds per target over whole "
             "shards: a shard pays the set-up once, so the number falls when a shard holds more targets. A slow test "
             "has the median of its own PASSED time, seen in at least two runs; entries without a new measurement "
             "are carried over from the file before. The numbers are weights for balancing the shards, not wall time: "
             "what counts is how they compare to each other, and the real time of a shard is what the runner takes.")
    defaults = dict(current.get("defaults", {}))
    own = own_labels(obs["tests"])
    by_run = seconds_by_run(obs["tests"])
    for kind in ("tests", "proofs"):
        measured = seconds_per_target(obs["shards"], kind, own, by_run)
        if measured is not None:
            defaults[kind] = measured
    targets = dict(current.get("targets", {}))
    for label, secs in own.items():
        targets[label] = max(ROUND_TO, round(secs / ROUND_TO) * ROUND_TO)
    return {"about": about, "defaults": defaults, "packages": current.get("packages", {}),
            "targets": dict(sorted(targets.items()))}


def changes(proposed, current):
    """What moved, in words: a default or a target whose number is new by more than a quarter, or new at all."""
    out = []
    for kind, secs in proposed["defaults"].items():
        old = current.get("defaults", {}).get(kind)
        if old and abs(secs - old) > 0.25 * old:
            out.append(f"default {kind}: {old:g} -> {secs:g}")
    for label, secs in proposed["targets"].items():
        old = current.get("targets", {}).get(label)
        if old is None or abs(secs - old) > 0.25 * old:
            out.append(f"{label}: {'new' if old is None else format(old, 'g')} -> {secs:g}")
    return out


def ratios(shards, kind):
    """(count, low, middle, high) of real / planned over the shards of `kind`, or None for none."""
    values = sorted(s["real"] / max(s["planned"], 1) for s in shards if s.get("kind") == kind and s.get("planned"))
    if not values:
        return None
    edge = lambda share: values[min(len(values) - 1, int(share * len(values)))]  # noqa: E731
    return len(values), edge(0.1), median(values), edge(0.9)


def report_text(obs, current):
    """The summary of the collector: counts, the distance between estimate and real time, and what to look at."""
    lines = ["## Durations of the shards", "",
             f"{obs.get('runs_read', 0)} runs, {len(obs['shards'])} shard timings, {len(obs['tests'])} test lines", ""]
    if obs.get("missing_line"):
        lines.append(f"{obs['missing_line']} green shard job(s) left no timing line (they ran before the line existed, "
                     "or their log did not carry it).")
    lines += ["", "| kind | shards | real / planned, low | median | high |", "|---|---|---|---|---|"]
    for kind in ("tests", "proofs"):
        r = ratios(obs["shards"], kind)
        lines.append(f"| {kind} | {r[0]} | {r[1]:.2f} | {r[2]:.2f} | {r[3]:.2f} |" if r else f"| {kind} | 0 | | | |")
    lines.append("")
    big = sorted((s for s in obs["shards"] if s.get("planned") and s["real"] > 2 * s["planned"]),
                 key=lambda s: s["real"] / s["planned"], reverse=True)[:6]
    if big:
        lines += [f"- run `{s['run']}`, {s['kind']} shard {s['shard']}/{s['of']}: {s['real'] // 60} min against "
                  f"{s['planned'] // 60} min expected ({len(s['targets'])} targets)" for s in big]
    else:
        lines.append("No shard took more than twice its estimate.")
    far = []
    for label, (secs, seen) in own_times(obs["tests"]).items():
        written = current.get("targets", {}).get(label) or current.get("defaults", {}).get("tests")
        if seen >= MIN_OBS and written and (secs < written / 2 or secs > 2 * written):
            far.append(f"- `{label}`: {secs:g} s measured against {written:g} written")
    lines += ["", "Own times that do not match the written weight" + (":" if far else ": none.")] + far[:10]
    lines += [f"> {note}" for note in obs.get("notes", [])]
    return "\n".join(lines) + "\n"


def main(argv, runner=subprocess.run):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect", help="read the logs of the finished runs of the window")
    c.add_argument("--repo", required=True)
    c.add_argument("--days", type=int, default=7)
    c.add_argument("--out", required=True)
    c.add_argument("--max-logs", type=int, default=400, help="the most logs this run may ask for")
    t = sub.add_parser("timings", help="write a proposal for bazel_timings.json from a collected file")
    t.add_argument("--in", dest="inp", required=True)
    t.add_argument("--current", default=str(HERE / "bazel_timings.json"))
    t.add_argument("--out", required=True)
    r = sub.add_parser("report", help="say how far the estimate and the real time are apart")
    r.add_argument("--in", dest="inp", required=True)
    r.add_argument("--current", default=str(HERE / "bazel_timings.json"))
    r.add_argument("--summary", help="append the report to this file ($GITHUB_STEP_SUMMARY); without it, to stdout")
    a = ap.parse_args(argv)

    if a.cmd == "collect":
        doc = collect(a.repo, a.days, max_logs=a.max_logs, runner=runner)
        if doc["logs_read"] and doc["refused_logs"] == doc["logs_read"]:
            print(f"collect: every one of the {doc['logs_read']} logs it asked for was refused, so the window says "
                  "nothing about the week; a night that collected no log is not collected", file=sys.stderr)
            return 1
        Path(a.out).write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        print(f"{doc['runs_read']} runs read: {len(doc['shards'])} shard timings, {len(doc['tests'])} test lines, "
              f"{doc['missing_line']} jobs without a line, {doc['refused_logs']} logs that did not come")
        return 0
    obs = json.loads(Path(a.inp).read_text(encoding="utf-8"))
    current = json.loads(Path(a.current).read_text(encoding="utf-8"))
    if a.cmd == "timings":
        proposed = propose(obs, current, made=datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d"))
        Path(a.out).write_text(json.dumps(proposed, indent=1) + "\n", encoding="utf-8")
        moved = changes(proposed, current)
        print(f"proposal written: {len(moved)} number(s) moved")
        for line in moved[:40]:
            print(f"  {line}")
    else:
        text = report_text(obs, current)
        if a.summary:
            with open(a.summary, "a", encoding="utf-8") as fh:
                fh.write(text)
        else:
            print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
