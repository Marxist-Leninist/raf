# Copyright 2026 Open Rattle contributors
# SPDX-License-Identifier: Apache-2.0

"""Tests for what a Rust programmer meets in the first hour and that needs one more sentence: a build in plain
Rattle that does not check overflow or indexes, a program that ends by a panic or a division by zero, `test`
in a package, a folder with a Cargo.toml and no Rattle.json, a crate from crates.io, and an `overflow_` goal.

Run: python3 -m unittest discover -s tests -v
"""

import argparse
import json
import unittest
from unittest import mock

from test_build import Base, write
from test_cargo_rattle import cargo_rattle
from test_prove import ProveBase


class SourceDialect(Base):
    def test_a_package_from_new_is_plain(self):
        folder = self.project()
        self.assertEqual(cargo_rattle.source_dialect(folder), "plain")

    def test_the_rust_dialect_attribute_or_a_rs_file_makes_it_rust(self):
        folder = self.project()
        write(folder / "src" / "main.rt", "#![dialect(Rust)]\nfn main() {}\n")
        self.assertEqual(cargo_rattle.source_dialect(folder), "rust")
        other = self.project("other")
        write(other / "src" / "extra.rs", "pub fn f() {}\n")
        self.assertEqual(cargo_rattle.source_dialect(other), "rust")

    def test_no_source_is_neither(self):
        self.assertIsNone(cargo_rattle.source_dialect(self.work / "nothing"))

    def test_the_build_note_comes_for_plain_and_not_for_the_rust_dialect_or_quiet_or_check(self):
        folder = self.project()
        self.assertIn(cargo_rattle.PLAIN_DIALECT_NOTE, self.build(folder)[2])
        self.assertNotIn(cargo_rattle.PLAIN_DIALECT_NOTE, self.build(folder, "-q")[2])
        code, _, err = self.run_in(folder, "check", "--compiler", str(self.compiler))
        self.assertNotIn(cargo_rattle.PLAIN_DIALECT_NOTE, err)
        write(folder / "src" / "main.rt", "#![dialect(Rust)]\nfn main() {}\n")
        self.assertNotIn(cargo_rattle.PLAIN_DIALECT_NOTE, self.build(folder)[2])


class ExitHint(unittest.TestCase):
    def test_a_panic_a_zero_divisor_and_a_wild_index_each_get_a_sentence(self):
        self.assertIn("panics", cargo_rattle.exit_hint(-4))
        self.assertIn("division or remainder by zero", cargo_rattle.exit_hint(-8))
        self.assertIn("index", cargo_rattle.exit_hint(-11))
        self.assertIn("panics", cargo_rattle.exit_hint(0xC000001D))
        self.assertIn("by zero", cargo_rattle.exit_hint(0xC0000094))

    def test_an_ordinary_end_gets_none(self):
        for code in (1, 2, 101, -9, -15, 0xC00000FD):
            self.assertIsNone(cargo_rattle.exit_hint(code), code)


class RunEnd(Base):
    def test_run_explains_a_signal(self):
        folder = self.project()
        self.build(folder)

        class Done:
            def wait(self):
                return -4

        real = cargo_rattle.subprocess.Popen

        def start(argv, **options):
            """The program (started without options) ends by the signal; the compiler, asked for its version, runs."""
            return real(argv, **options) if options else Done()

        # No age is old enough here, so that the version is asked for in each run and not only on a slow machine.
        with mock.patch.object(cargo_rattle, "_COMPILER_FACTS_AGE_NS", 1 << 62), \
                mock.patch.object(cargo_rattle.subprocess, "Popen", start):
            code, _, err = self.run_in(folder, "run", "--compiler", str(self.compiler))
        self.assertIn("(signal: 4, SIGILL)", err)
        self.assertIn("starts with `panicked`", err)
        self.assertGreater(err.index("starts with `panicked`"), err.index("didn't exit successfully"))


class TestCommand(Base):
    def test_in_a_package_it_is_not_sent_to_bazel(self):
        folder = self.project()
        _, _, err = self.run_in(folder, "test")
        self.assertNotIn("MODULE.bazel", err)

    def test_at_the_root_of_a_workspace_it_says_what_build_says(self):
        folder = self.project("app")
        root = write(self.work / "Rattle.json", '{"workspace": {"members": ["app"]}}')
        words = "%s is a workspace root: go into a member, or name one with --manifest-path" % root
        (self.work / "notes").mkdir()
        for where, argv in ((self.work, ()), (self.work, ("--lib",)), (self.work / "notes", ())):
            with self.subTest(where=where.name, argv=argv):
                code, _, err = self.run_in(where, "test", *argv)
                self.assertEqual(code, 1)
                self.assertIn(words, err)
        self.assertIn(words, self.run_in(self.work, "build")[2])
        _, _, err = self.run_in(self.work, "test", "--manifest-path", str(folder / "Rattle.json"))
        self.assertIn("no Rattle compiler found", err)  # so the member was read, and the next step began

    def test_what_looks_into_one_package_does_not_say_of_a_workspace_that_there_is_nothing(self):
        app = self.project("app")
        write(app / "src/lib.rt", "/// ```\n/// assert!(true);\n/// ```\npub fn one() {}\n")
        write(app / "benches/speed.rt", "fn main() {}\n")
        write(app / "fuzz/fuzz_targets/parse.rt", "fn main() {}\n")
        root = write(self.work / "Rattle.json", '{"workspace": {"members": ["app"]}}')
        words = "%s is a workspace root: go into a member" % root
        named = words + ", or name one with --manifest-path"
        (self.work / "notes").mkdir()
        doc, member = ("test", "--doc"), str(app / "Rattle.json")
        for where in (self.work, self.work / "notes"):
            for argv, said in ((doc, named), ((*doc, "--", "--list"), named), ((*doc, "--manifest-path", str(root)), named),
                               (("bench",), words), (("fuzz", "list"), words), (("fuzz", "run", "parse"), words)):
                with self.subTest(where=where.name, argv=argv):
                    code, out, err = self.run_in(where, *argv)
                    self.assertEqual((code, out), (1, ""))
                    self.assertEqual(err.strip(), "cargo rattle: " + said)
        self.assertIn("1 test, 0 benchmarks", self.run_in(self.work, *doc, "--manifest-path", member, "--", "--list")[1])
        self.assertEqual(self.run_in(app, "fuzz", "list")[1], "parse\n")
        self.assertIn("1 benchmark, and no compiler", self.run_in(app, "bench")[2])
        write(self.work / "MODULE.bazel")  # Bazel finds the tests of such a workspace
        for argv, said in ((doc, "no doc tests in"), (("bench",), "no benchmarks in")):
            code, out, _ = self.run_in(self.work, *argv)
            self.assertEqual(code, 0)
            self.assertIn(said, out)

    def test_a_list_of_packages_with_no_crates_is_still_for_bazel(self):
        write(self.work / "Rattle.json", '{"packages": {}}')
        self.assertIn("no MODULE.bazel in", self.run_in(self.work, "test")[2])

    def test_a_workspace_in_a_bazel_module_is_still_for_bazel(self):
        self.project("app")
        write(self.work / "Rattle.json", '{"workspace": {"members": ["app"]}}')
        write(self.work / "MODULE.bazel")
        with mock.patch.object(cargo_rattle, "run_bazel", return_value=(0, "")) as bazel:
            _, _, err = self.run_in(self.work, "test")
        self.assertEqual([call.args[0][0] for call in bazel.call_args_list[:1]], ["query"], err)

    def test_outside_a_package_the_old_sentence_stays(self):
        code, _, err = self.run_in(self.work, "test")
        self.assertEqual(code, 1)
        self.assertIn("no MODULE.bazel in", err)


class CargoFolder(Base):
    def test_a_folder_with_a_cargo_toml_is_sent_to_init(self):
        write(self.work / "app" / "Cargo.toml", '[package]\nname = "app"\n')
        for command in ("run", "build", "check", "prove"):
            with self.subTest(command=command):
                code, _, err = self.run_in(self.work / "app", command)
                self.assertEqual(code, 1)
                self.assertIn("has a Cargo.toml", err)
                self.assertIn("cargo rattle init", err)

    def test_a_folder_with_neither_keeps_the_old_sentence(self):
        (self.work / "plain").mkdir()
        code, _, err = self.run_in(self.work / "plain", "run")
        self.assertEqual(code, 1)
        self.assertIn("`cargo rattle new NAME` starts a package", err)
        self.assertNotIn("Cargo.toml", err)

    def test_init_says_what_it_does_not_take_over(self):
        write(self.work / "app" / "Cargo.toml", '[package]\nname = "calc"\nedition = "2021"\n')
        write(self.work / "app" / "src" / "main.rs", "fn main() {}\n")
        code, _, err = self.run_in(self.work / "app", "init")
        self.assertEqual(code, 0, err)
        self.assertIn("Cargo.toml is not read: the package is named `app` after its folder", err)
        self.assertIn("cargo-rattle search NAME --index maraca", err)
        self.assertNotIn("there is no package index", err)
        self.assertIn("crates.io", err)

    def test_init_in_a_folder_without_one_says_nothing_of_it(self):
        (self.work / "bare").mkdir()
        code, _, err = self.run_in(self.work / "bare", "init")
        self.assertEqual(code, 0, err)
        self.assertNotIn("Cargo.toml", err)


class CratesIo(Base):
    def refuse(self, folder):
        def compiler(cmd, cwd, *rest):
            if cmd[1] in ("bodies", "build", "interface"):
                return 1, "", "error: nothing named `rand` is in scope\n --> src/main.rt:1:5\n"
            return self.fake(cmd, cwd, *rest)
        with mock.patch.object(cargo_rattle, "run_compiler", compiler):
            return self.build(folder)

    def test_a_listed_dependency_that_is_not_in_scope_gets_one_line(self):
        folder = self.project()
        write(folder / "Cargo.toml", '[package]\nname = "x"\n[dependencies]\nrand = "0.8"\nserde-json = "1"\n')
        code, _, err = self.refuse(folder)
        self.assertEqual(code, 101)
        self.assertIn("help: `rand` is listed in Cargo.toml, which Rattle does not read", err)
        self.assertIn("cargo-rattle search NAME --index maraca", err)
        self.assertNotIn("there is no package index", err)
        self.assertGreater(err.index("help: `rand`"), err.index("could not compile"))

    def test_a_name_that_is_not_a_dependency_gets_none(self):
        folder = self.project()
        write(folder / "Cargo.toml", '[package]\nname = "x"\n[dependencies]\nserde = "1"\n')
        self.assertNotIn("help:", self.refuse(folder)[2])
        other = self.project("none")
        self.assertNotIn("help:", self.refuse(other)[2])

    def test_dependency_names_read_dashes_as_underscores_and_every_table(self):
        write(self.work / "Cargo.toml",
              '[dependencies]\nserde-json = "1"\n[dev-dependencies.tempfile]\nversion = "3"\n[build-dependencies]\ncc = "1"\n')
        self.assertEqual(cargo_rattle.cargo_dependency_names(self.work), {"serde_json", "tempfile", "cc"})
        write(self.work / "Cargo.toml", "this is not toml [")
        self.assertEqual(cargo_rattle.cargo_dependency_names(self.work), set())


def not_in_scope(file, text, name, line=1):
    """What the compiler says of the first NAME in LINE of FILE, which has TEXT."""
    source = text.split("\n")[line - 1]
    return ("error: nothing named `%s` is in scope\n --> %s:%d:%d\n  |\n%d | %s\n  |     ^^\n\nfound 1 error\n"
            % (name, file, line, source.index(name) + 1, line, source))


class UnlistedCrate(Base):
    def refuse(self, folder, crate, name, text="fn g() { %s::f(); }", file="src/main.rt", line=1, more="", command="build"):
        """What `build` says when the compiler, at the program CRATE, finds no NAME in the source FILE, which gets TEXT."""
        text = text.replace("%s", name) + "\nfn main() {}\n"
        write(folder / file, text)

        def compiler(cmd, cwd, *rest):
            if cmd[1] in ("bodies", "build", "interface") and cmd[cmd.index("--crate-name") + 1] == crate:
                return 1, "", not_in_scope(file, text, name, line).replace("^^\n", "^^\n" + more)
            return self.fake(cmd, cwd, *rest)
        with mock.patch.object(cargo_rattle, "run_compiler", compiler):
            code, _, err = self.run_in(folder, command, "--compiler", str(self.compiler))
        self.assertEqual(code, 101, err)
        self.assertIn("could not compile `%s`" % crate, err)
        return err

    def deps(self, folder, crate, *deps):
        manifest = json.loads((folder / "Rattle.json").read_text(encoding="utf-8"))
        manifest["crates"][crate]["deps"] = list(deps)
        write(folder / "Rattle.json", json.dumps(manifest))

    def with_tally(self):
        """A program and beside it a library, which `add` put into its `packages`."""
        self.assertEqual(self.run_in(self.work, "new", "--lib", "tally")[0], 0)
        folder = self.project("app")
        self.assertEqual(self.run_in(folder, "add", "--path", "../tally")[0], 0)
        return folder

    def test_a_package_that_add_put_in_is_named(self):
        folder = self.with_tally()
        write(folder / "Cargo.toml", '[package]\nname = "app"\n[dependencies]\ntally = "1"\n')
        err = self.refuse(folder, "app", "tally")
        self.assertIn("help: `tally` is a crate that `app` does not list: add \"tally\" to its `deps` in Rattle.json\n", err)
        self.assertNotIn("Cargo.toml", err)  # it is not that one
        self.deps(folder, "app", "std", "tally")
        self.assertEqual(self.build(folder)[0], 0)

    def test_a_crate_of_the_package_and_of_the_standard_library_is_named(self):
        folder = self.two_crates()
        self.deps(folder, "app", "std", "app_a")
        self.assertIn("`app_b` is a crate that `app` does not list: add", self.refuse(folder, "app", "app_b"))
        self.assertIn("`os` is a crate that `app` does not list: add", self.refuse(folder, "app", "os"))

    def test_the_crate_whose_file_it_is_gets_the_line(self):
        folder = self.two_crates()
        write(folder / "crates/app_a/src/lib.rt", "mod deep;\n")
        for command in ("build", "run"):  # they compile the program and what is below it in one step
            err = self.refuse(folder, "app", "os", file="crates/app_a/src/deep.rt", command=command)
            self.assertIn("help: `os` is a crate that `app_a` does not list: add \"os\" to its `deps` in Rattle.json\n", err)
            self.assertEqual(err.count("help:"), 1)

    def test_a_package_by_its_path_has_a_manifest_of_its_own(self):
        folder = self.with_tally()
        self.deps(folder, "app", "std", "tally")
        said = self.refuse(folder, "app", "os", file="../tally/src/lib.rt")
        self.assertIn("`os` is a crate that `tally` does not list: add", said)
        self.assertRegex(said, r"to its `deps` in \S*tally.Rattle\.json\n")
        # That manifest has no such package, so its `deps` alone don't mend it.
        self.assertEqual(self.run_in(self.work, "new", "--lib", "zed")[0], 0)
        self.assertEqual(self.run_in(folder, "add", "--path", "../zed")[0], 0)
        self.assertNotIn("help:", self.refuse(folder, "app", "zed", file="../tally/src/lib.rt"))
        tally = json.loads((self.work / "tally/Rattle.json").read_text(encoding="utf-8"))
        tally["crates"]["more"] = {"path": "more", "deps": ["std"]}
        tally["packages"] = {"zed": {"version": "0.1.0", "path": "../zed"}}
        write(self.work / "tally/more/src/lib.rt", "")
        write(self.work / "tally/Rattle.json", json.dumps(tally))
        for name in ("zed", "more"):  # now it has the one, and the other is its own
            self.assertIn("`%s` is a crate that `tally` does not list" % name,
                          self.refuse(folder, "app", name, file="../tally/src/lib.rt"))
        write(self.work / "tally/src/lib.rt", "")
        # The program's `packages` has what its packages need too, so its crates can list that.
        self.assertIn("`zed` is a crate that `app` does not list", self.refuse(folder, "app", "zed"))

    def test_a_package_that_was_downloaded_is_not_one_to_change(self):
        folder = self.with_tally()
        self.deps(folder, "app", "std", "tally")
        for source, lines in (("path", 1), ("https://example.org/tally.zip", 0)):
            project, job = self.job(folder)
            project.crates["tally"].package.source = source
            write(self.work / "tally/src/lib.rt", "fn g() { os::f(); }\n")
            said = cargo_rattle.unlisted_crate_help(
                job, list(project.crates.values()), not_in_scope("../tally/src/lib.rt", "fn g() { os::f(); }\n", "os"))
            self.assertEqual(said.count("help:"), lines, source)

    def test_a_file_of_no_crate_or_of_two_gets_no_line(self):
        folder = self.two_crates()
        self.assertNotIn("help:", self.refuse(folder, "app", "os", file="other/x.rt"))
        self.deps(folder, "app_a", "std")
        manifest = json.loads((folder / "Rattle.json").read_text(encoding="utf-8"))
        manifest["crates"]["app_a"]["path"] = "src/inner"
        write(folder / "Rattle.json", json.dumps(manifest))
        write(folder / "src/inner/src/lib.rt", "")
        self.assertNotIn("help:", self.refuse(folder, "app", "os", file="src/inner/src/lib.rt"))

    def test_the_program_beside_a_library_is_named_as_the_manifest_does(self):
        folder = self.two_crates()
        write(folder / "src" / "lib.rt", "pub fn f() {}\n")
        self.deps(folder, "app", "std", "app_a")
        self.assertIn("`app_b` is a crate that `app` does not list: add", self.refuse(folder, "app_main", "app_b"))
        self.deps(folder, "app_b", "std", "app")  # now `app` can't list it: the two would need each other
        self.assertNotIn("help:", self.refuse(folder, "app_main", "app_b"))

    def test_only_a_name_in_the_place_of_a_crate_counts(self):
        folder = self.project("app")
        for text in ("fn g() { %s::f(); }", "use %s;", "pub use %s as t;", "use {std::a, %s};", "use {std::a, %s::f};", "extern crate %s;",
                     "fn g(x: %s :: T) {}", "fn g() { f(<%s::T>::g()); }", "use std::a; fn g() { %s::f(); }", "fn g() { %s /* : */ :: f(); }",
                     "fn g() { \"\u00e9 \\\" ::\"; %s::f(); }"):
            self.assertIn("help: `heap` is a crate", self.refuse(folder, "app", "heap", text), text)
        self.assertIn("help:", self.refuse(folder, "app", "heap", "use {\n    std::a,\n    %s,\n};", line=3))
        self.assertIn("help:", self.refuse(folder, "app", "heap", "fn g() { %s\n    ::f(); }"))
        for text in ("fn g() { let x = %s; }", "fn g() { %s(3); }", "fn g() { %s::<u8>(3); }", "fn f(x: %s) {}", "fn g() { %s = 3; }",
                     "fn g() { crate::%s::f(); }", "use super::%s::f;", "use shapes::{%s};", "use shapes::{%s::f};", "use {shapes::{%s}};",
                     "fn g() { let x = %s; // %s::f()\n}", "fn g() { let x = (%s, \"%s::f\"); }", "fn g() { %s /* ::f */; }",
                     "fn g() { let x = %s + my_heap::f(); }", "use std::a; fn g() { %s(3); }"):
            self.assertNotIn("help:", self.refuse(folder, "app", "heap", text), text)
        self.assertNotIn("help:", self.refuse(folder, "app", "heap", "use shapes::{\n    %s::f,\n};", line=2))

    def job(self, folder):
        """The project in FOLDER, and what the help asks a build for."""
        project = cargo_rattle.load_project(argparse.Namespace(manifest_path=str(folder / "Rattle.json"), package=None))
        return project, mock.Mock(project=project, compiler=mock.Mock(libraries=lambda: ["os", "heap"]), path=lambda path: path.name)

    def help_at(self, folder, text, line, column):
        """The help for a place that is given."""
        write(folder / "src/main.rt", text)
        project, job = self.job(folder)
        return cargo_rattle.unlisted_crate_help(
            job, [project.crates["app"]], "error: nothing named `heap` is in scope\n --> src/main.rt:%d:%d\n" % (line, column))

    def test_the_name_has_to_be_at_the_place_that_the_compiler_says(self):
        folder = self.project("app")
        for line, column in ((1, 11), (1, 29), (1, 400), (9, 1)):
            self.assertEqual(self.help_at(folder, "fn g() { heap::f(); let x = mine::f(); }", line, column), "")
        for start in ("", "\ufeff"):  # the compiler doesn't count that mark
            self.assertIn("help:", self.help_at(folder, start + "fn g() { heap::f(); }", 1, 10))

    def test_a_name_that_a_macro_wrote_gets_no_line(self):
        note = "note: in the macro call at src/main.rt:2:13\n  |\n2 | fn main() { m!(); }\n  |             ^^^^\n"
        self.assertNotIn("help:", self.refuse(self.project("app"), "app", "heap", more=note))

    def test_two_crates_that_lack_one_get_a_line_each(self):
        folder = self.two_crates()
        said = ""
        for file, names in (("src/main.rt", ("os", "heap", "os")), ("crates/app_a/src/lib.rt", ("os",))):
            text = "\n".join("fn g%d() { %s::f(); }" % (i, name) for i, name in enumerate(names))
            write(folder / file, text)
            said += "".join(not_in_scope(file, text, name, i) for i, name in enumerate(names, 1))
        project, job = self.job(folder)
        self.assertEqual(cargo_rattle.unlisted_crate_help(job, list(project.crates.values()), said),
                         "help: `os`, `heap` are crates that `app` does not list: add \"os\", \"heap\" to its `deps` in Rattle.json\n"
                         "help: `os` is a crate that `app_a` does not list: add \"os\" to its `deps` in Rattle.json")

    def test_a_file_of_tests_is_not_said_to_have_deps(self):
        folder = self.project("app")
        text = "#[test]\nfn t() { os::f(); }\n"
        write(folder / "tests" / "smoke.rt", text)
        project, job = self.job(folder)
        crate = cargo_rattle._test_crate(project, "smoke", folder / "tests" / "smoke.rt")
        said = not_in_scope("tests/smoke.rt", text, "os", 2)
        self.assertEqual(cargo_rattle.unlisted_crate_help(job, [project.crates["app"], crate], said), "help: `os` is a crate that your package does "
                         "not list: add \"os\" to the `deps` of its crate in Rattle.json")

    def test_a_name_that_deps_can_not_mend_gets_no_line(self):
        folder = self.two_crates()
        a = "crates/app_a/src/lib.rt"
        for file, name in (("src/main.rt", "other"),    # no crate
                           ("src/main.rt", "app_a"),    # listed
                           (a, "app_b"),                # it needs `app_a` itself
                           (a, "app")):                 # that too
            self.assertNotIn("help:", self.refuse(folder, "app", name, file=file), name)
        self.deps(folder, "app", "std")
        text = "fn g() { app::f(); }\n"
        write(folder / a, text)
        project, job = self.job(folder)
        self.assertEqual(cargo_rattle.unlisted_crate_help(job, list(project.crates.values()), not_in_scope(a, text, "app")), "")  # a program


class UnlistedCrateInAProof(ProveBase):
    def test_a_proof_names_the_crate_too(self):
        text = "fn g() { point::f(); }\n"
        folder = self.package(self.work / "p", {"point": ("lib", ["std"], {}), "sift": ("lib", ["std"], {"src/lib.rt": text})})

        def fail(command, cwd, env, what):
            if command[1] == "theorem" and command[command.index("--crate-name") + 1] == "sift":
                return 1, "", not_in_scope(command[-1], text, "point")
            self.exec(command, cwd, env, what)
            return 0, "", ""
        with mock.patch.object(cargo_rattle, "_prove_exec", fail):
            code, _, err = self.prove(folder)
        self.assertEqual(code, 101, err)
        self.assertIn("help: `point` is a crate that `sift` does not list: add \"point\" to its `deps` in Rattle.json\n", err)
        self.assertEqual(err.count("does not list"), 1)
        with mock.patch.object(cargo_rattle, "_prove_exec", fail):
            code, out, err = self.prove(folder, "--message-format", "json")
        self.assertNotIn("does not list", out + err)


class OverflowGoal(ProveBase):
    LINES = ("error: `double` has goals that its tactic doesn't prove\n"
             "    goal overflow_mul-result, line 1 : (args.x * 2) < (2 ^ 32)\n")

    def refused(self, source):
        folder = self.package(self.work / "p", {"sift": ("lib", ["std"], {})})
        write(folder / "src" / "lib.rt", source)

        def fail(command, cwd, env, what):
            if command[1] == "theorem":
                return 1, "", self.LINES
            self.exec(command, cwd, env, what)
            return 0, "", ""
        with mock.patch.object(cargo_rattle, "_prove_exec", fail):
            return self.prove(folder)

    def test_plain_rattle_is_told_about_requires_and_the_rust_dialect(self):
        code, _, err = self.refused("fn double(x: u32) -> u32 { x * 2 }\n")
        self.assertEqual(code, 101, err)
        self.assertIn("help: a goal that starts `overflow_` or `in_bounds-`", err)
        self.assertIn("#![dialect(Rust)]", err)
        self.assertIn("at the top of src/lib.rt", err)  # a library has no src/main.rt

    def test_the_rust_dialect_gets_no_such_line(self):
        code, _, err = self.refused("#![dialect(Rust)]\nfn double(x: u32) -> u32 { x * 2 }\n")
        self.assertNotIn("starts `overflow_`", err)


if __name__ == "__main__":
    unittest.main()
