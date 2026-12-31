// Copyright 2026 Rattle Foundation contributors
// SPDX-License-Identifier: Apache-2.0
//
// Checks the examples of the web page where you can try a proof (https://rattlefoundation.org/check/) with the
// WebAssembly module, and fails if one of them gets another verdict than the page tells the reader to expect.
// page-examples.json holds a copy of the examples: when the page's examples change, change it too.
//
//   node tools/wasm/page-examples.mjs --wasm target/wasm32-wasip1/release/antt.wasm [--examples FILE] [--cache DIR]
//
// Run it from antt's folder. Node 22.22.3 or later (exnref exceptions).
import { WASI } from "node:wasi";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { pathToFileURL } from "node:url";
import { newFile, ownDir } from "./own_dir.mjs";

/** The verdict as the page reads it: the exit status, and the counts of the checker's summary line. */
export function verdict(status, said) {
  const count = (re) => Number(re.exec(said)?.[1] ?? 0);
  const holes = count(/(\d+) with holes/);
  if (status === 0) return count(/(\d+) declaration\(s\) admitted/) > 0 && holes === 0 && count(/(\d+) axioms?\b/) === 0 ? "accepted" : "none";
  if (status === 1) return holes > 0 && count(/(\d+) rejected/) === 0 ? "unfinished" : "refused";
  return "none";
}

/** Why `example` did not get what it expects, or null if it did. */
export function wrong(example, status, said) {
  const got = verdict(status, said);
  if (got !== example.expect) return `expected ${example.expect}, got ${got} (exit status ${status})`;
  if (example.says !== undefined && !said.includes(example.says)) return `the answer does not say ${JSON.stringify(example.says)}`;
  return null;
}

// the project file of the page's scratch library, as pack.mjs writes it, two folders below antt's
const PROJECT = '{"name":"try","mounts":{"std":"../../lib","native":"../../lib/native"},"native-extensions":["nat"]}\n';

async function run(module, file, cache) {
  const out = path.join(os.tmpdir(), `antt-page-${process.pid}-${Math.random().toString(36).slice(2)}`);
  const fd = newFile(out);
  const wasi = new WASI({
    version: "preview1",
    args: ["antt", "check", file],
    env: { ANTT_CACHE_DIR: "/cache", ANTT_STACK_KIB: "1100" },
    preopens: { "/": process.cwd(), "/cache": cache },
    stdout: fd,
    stderr: fd,
    returnOnExit: true,
  });
  let status;
  try {
    status = wasi.start(await WebAssembly.instantiate(module, wasi.getImportObject()));
  } catch (e) {
    status = -1;
    fs.writeSync(fd, `\nthe module trapped: ${e?.message ?? e}\n`);
  }
  fs.closeSync(fd);
  const said = fs.readFileSync(out, "utf8");
  fs.unlinkSync(out);
  return { status, said };
}

async function main() {
  const arg = (name, fallback) => {
    const i = process.argv.indexOf(`--${name}`);
    return i < 0 ? fallback : process.argv[i + 1];
  };
  const examples = JSON.parse(fs.readFileSync(arg("examples", "tools/wasm/page-examples.json"), "utf8"));
  if (!Array.isArray(examples) || examples.length === 0) {
    console.error("no example to check: that is an error, not a pass");
    process.exit(2);
  }
  const named = arg("cache", null);
  const cache = named === null ? ownDir(path.join(os.tmpdir(), `antt-wasm-cache-${process.getuid?.() ?? "user"}`)) : path.resolve(named);
  fs.mkdirSync(cache, { recursive: true });
  const module = await WebAssembly.compile(fs.readFileSync(arg("wasm")));
  // Each text is checked as the page checks it (pack.mjs): the module `Try` of a small library of its own, with
  // antt's own library mounted. The libraries are made in antt's folder, which is what the module can see.
  const folder = fs.mkdtempSync(path.join(process.cwd(), "page-examples-"));
  let failed = 0;
  try {
    for (const example of examples) {
      const project = path.join(folder, example.id);
      const file = path.join(project, "src", "Try.antt");
      fs.mkdirSync(path.dirname(file), { recursive: true });
      fs.writeFileSync(path.join(project, "antt-project.json"), PROJECT);
      fs.writeFileSync(path.join(project, "src", "Lib.antt"), "pub mod Try\n");
      fs.writeFileSync(file, example.text);
      const { status, said } = await run(module, path.relative(process.cwd(), file).replaceAll("\\", "/"), cache);
      const why = wrong(example, status, said);
      console.log(`${why === null ? "ok  " : "FAIL"} ${example.id}: ${why ?? example.expect}`);
      if (why !== null) {
        failed += 1;
        console.log(said.slice(0, 2000));
      }
    }
  } finally {
    fs.rmSync(folder, { recursive: true, force: true });
  }
  process.exit(failed === 0 ? 0 : 1);
}

if (import.meta.url === pathToFileURL(process.argv[1] ?? "").href) await main();
