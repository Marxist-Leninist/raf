// Copyright 2026 Rattle Foundation contributors
// SPDX-License-Identifier: Apache-2.0
//
// node --test tools/wasm/page-examples.test.mjs
//
// The last test runs the module that ANTT_WASM names, and is skipped without it.
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { verdict, wrong } from "./page-examples.mjs";

const here = path.dirname(fileURLToPath(import.meta.url));
const examples = JSON.parse(fs.readFileSync(path.join(here, "page-examples.json"), "utf8"));
const summary = (admitted, rejected, holes) => `${admitted} declaration(s) admitted, ${rejected} rejected, ${holes} with holes; 1 ms`;

test("the exit status and the summary give the page's verdict", () => {
  assert.equal(verdict(0, summary(2, 0, 0)), "accepted");
  assert.equal(verdict(0, ""), "none");
  assert.equal(verdict(0, summary(2, 0, 1)), "none");
  assert.equal(verdict(1, summary(1, 1, 0)), "refused");
  assert.equal(verdict(1, summary(1, 0, 1)), "unfinished");
  assert.equal(verdict(3, summary(2, 0, 0)), "none");
});

test("another verdict, or a missing sentence, is named", () => {
  assert.equal(wrong({ expect: "accepted" }, 0, summary(2, 0, 0)), null);
  assert.match(wrong({ expect: "refused" }, 0, summary(2, 0, 0)), /expected refused, got accepted/);
  assert.match(wrong({ expect: "refused", says: "counterexample" }, 1, summary(1, 1, 0)), /does not say "counterexample"/);
});

test("the module passes the page's examples, and a wrong expectation makes it fail", { skip: !process.env.ANTT_WASM }, () => {
  const antt = path.join(here, "../..");
  const run = (...more) =>
    spawnSync(process.execPath, ["--no-warnings", path.join(here, "page-examples.mjs"), "--wasm", path.resolve(process.env.ANTT_WASM), ...more], {
      cwd: antt,
      encoding: "utf8",
    });
  const right = run();
  assert.equal(right.status, 0, right.stdout + right.stderr);
  const folder = fs.mkdtempSync(path.join(os.tmpdir(), "page-examples-test-"));
  try {
    const changed = path.join(folder, "changed.json");
    const hole = examples.find((e) => e.id === "hole");
    fs.writeFileSync(changed, JSON.stringify([{ ...hole, expect: "accepted" }]));
    const bad = run("--examples", changed);
    assert.equal(bad.status, 1, bad.stdout + bad.stderr);
    assert.match(bad.stdout, /FAIL hole: expected accepted, got unfinished/);
  } finally {
    fs.rmSync(folder, { recursive: true, force: true });
  }
});
