# Copyright 2026 The Rattle contributors
# SPDX-License-Identifier: Apache-2.0
"""python3 -B -m unittest discover -s tools/contracts -p test_callers.py"""
import json
import os
import sys
import tempfile
import unittest
import unittest.mock
from pathlib import Path
from types import SimpleNamespace

import callers


OPEN = '''error: `replace_array` has goals that its tactic doesn't prove
  --> caller/src/lib.rt:27:1
   |
27 | pub fn replace_array()
   | ^
    goal returns-clause-left, line 32 : items.new ≡ replacement

found 1 error
'''


class Compare(unittest.TestCase):
    def test_report_the_actual_postcondition_not_a_position(self):
        goals = callers.refusal(OPEN.replace('line 32', 'line 42'))
        self.assertEqual(goals, {'replace_array::returns-clause-left': 'items.new ≡ replacement'})
        good, bad = {'status': 'proved', 'goals': {}}, {'status': 'open', 'goals': goals}
        for old, new in [(good, bad), (bad, good)]:
            report, code = callers.compare(old, new)
            self.assertEqual(code, 1)
            self.assertEqual(report['observations'], [{'goal': 'replace_array::returns-clause-left',
                                                       'before': old['status'], 'after': new['status']}])

    def test_not_reported_is_not_proved(self):
        a = {'status': 'open', 'goals': {'a::returns': 'old', 'b::returns': 'same'}}
        b = {'status': 'open', 'goals': {'b::returns': 'same', 'c::returns': 'new'}}
        rows = callers.compare(a, b)[0]['observations']
        self.assertEqual([(row['goal'], row['before'], row['after']) for row in rows],
                         [('a::returns', 'open', 'not reported'), ('b::returns', 'open', 'open'),
                          ('c::returns', 'not reported', 'open')])

    def test_no_goals_after_an_error_does_not_clear_an_old_goal(self):
        for state in ['incomplete', 'timeout', 'refused']:
            self.assertEqual(callers.compare({'status': 'open', 'goals': callers.refusal(OPEN)}, {'status': state}),
                             ({'status': 'incomplete'}, 2))
        for text in [OPEN + '\nerror: unknown name\n', OPEN + '\n' + OPEN, OPEN.split('    goal')[0], 'error: wrong proof']:
            self.assertIsNone(callers.refusal(text))

    def test_a_changed_proof_is_not_a_regression_in_core(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp, 'a'), Path(tmp, 'b')
            for root in a, b:
                callers.write_tree(root / 'tests/rows', {'src/lib.rt': b'fn f() {}', 'proofs/Lib.antt': root.name.encode()})
            report = {}
            self.assertEqual(callers.review(SimpleNamespace(before=a, after=b, caller=Path('tests/rows')), report), 2)
            self.assertEqual(report, {'status': 'caller changed', 'files': ['proofs/Lib.antt']})

    @unittest.skipUnless(sys.platform.startswith('linux'), 'the release proof kit runs on Linux')
    def test_freeze_vendored_inputs_and_refuse_a_missing_one(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp, 'core')
            vendor = Path(tmp, 'third_party')
            root.mkdir()
            callers.write_tree(vendor, {'src/x.rt': b'first'})
            target = vendor / 'src/x.rt'
            (root / 'x.rt').symlink_to(target)
            files = callers.snapshot(root, ['*'], third_party=vendor)
            target.unlink()
            self.assertEqual(files, {'x.rt': b'first'})
            with self.assertRaises(ValueError):
                callers.snapshot(root, ['*'], third_party=vendor)

    def test_the_change_can_be_in_an_impl_not_the_forwarding_method(self):
        file = 'src/array/traits.rt'
        old = b'impl TryFrom<X> for Y { ghost try_from_gives = { kept }; }'
        change, = callers.findings({file: old}, {file: old.replace(b'kept', b'other')})
        self.assertIn('try_from_gives', change['subject'])
        self.assertEqual(change['file'], 'rattle/library/core/' + file)
        self.assertEqual(change['line'], 1)


class PackageReview(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for side in ('old', 'new'):
            for name, deps, below in [('prices', [], []), ('ledger', ['prices'], ['prices']),
                                      ('shop', ['ledger'], ['ledger', 'prices'])]:
                manifest = {'name': name, 'version': '1.0.0', 'crates': {name: {'deps': deps}},
                            'packages': {d: {'path': '../' + d, 'version': '1.0.0'} for d in below}}
                callers.write_tree(self.root / side / name, {'Rattle.json': json.dumps(manifest).encode(),
                                                            'src/lib.rt': b'pub fn count() {}'})
        self.routes = {'shop': ['shop', 'ledger', 'prices'], 'ledger': ['ledger', 'prices']}

    def selection(self):
        report = {}
        args = SimpleNamespace(before=self.root / 'old', after=self.root / 'new', library='prices')
        names = callers.discover(args, report)
        return names, report

    def test_find_both_directions_of_a_changed_dependency(self):
        for side in ('old', 'new'):
            with self.subTest(side=side):
                path = self.root / side / 'shop/Rattle.json'
                saved = path.read_text()
                data = json.loads(saved)
                data['crates']['shop']['deps'] = []  # prices still in packages, but not used
                path.write_text(json.dumps(data))
                names, report = self.selection()
                self.assertEqual(names, [Path('ledger'), Path('shop')])
                self.assertEqual(report['library_path'], 'prices')
                self.assertEqual(report['selection'], [
                    {'caller': 'ledger', 'before': [['ledger', 'prices']], 'after': [['ledger', 'prices']]},
                    {'caller': 'shop', ('after' if side == 'old' else 'before'): [['shop', 'ledger', 'prices']]}])
                self.assertIn('not a caller', callers.markdown(dict(report, status='listed')))
                path.write_text(saved)

    def test_disappearing_caller_and_unreadable_graph(self):
        path = self.root / 'new/shop/Rattle.json'
        path.unlink()
        names, report = self.selection()
        self.assertIn(Path('shop'), names)
        self.assertNotIn('after', report['selection'][-1])
        path.write_text('{')
        with self.assertRaisesRegex(ValueError, 'after shop'):
            self.selection()

    def test_one_package_can_contain_a_library_and_its_own_program(self):
        for side in ('old', 'new'):
            (self.root / side / 'prices/src/main.rt').write_text('fn main() {}')
        names, report = self.selection()
        self.assertIn(Path('prices'), names)
        own = next(row for row in report['selection'] if row['caller'] == 'prices')
        self.assertEqual(own['before'], [['prices_main', 'prices']])

    def test_discovery_refuses_to_pool_different_libraries_with_the_same_name(self):
        import shutil
        shutil.copytree(self.root / 'new', self.root / 'old/unrelated')
        with self.assertRaisesRegex(ValueError, 'different libraries'):
            self.selection()

    def test_discovery_never_loads_an_archive_or_follows_a_package_link(self):
        path = self.root / 'old/shop/Rattle.json'
        saved = path.read_text()
        data = json.loads(saved)
        data['packages']['prices'] = {'url': 'https://example.org/prices.zip', 'version': '1.0.0', 'sha256': 'a' * 64}
        path.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, 'relative path'):
            self.selection()
        path.write_text(saved)
        if sys.platform == 'linux':
            (self.root / 'new/extra').symlink_to(self.root / 'old', target_is_directory=True)
            with self.assertRaisesRegex(ValueError, 'link'):
                self.selection()

    def test_no_caller_is_not_a_successful_proof(self):
        for side in ('old', 'new'):
            for name in ('ledger', 'shop'):
                (self.root / side / name / 'Rattle.json').unlink()
        with self.assertRaisesRegex(ValueError, 'no local caller'):
            self.selection()

    def test_only_the_library_can_differ_even_when_a_caller_is_indirect(self):
        old, new = self.root / 'old', self.root / 'new'
        callers.write_tree(new / 'prices', {'specs/Lib.antt': b'changed'})
        frozen = callers.freeze(new, Path('shop'), 'prices', self.root / 'copy')
        self.assertEqual(frozen.routes, self.routes)
        self.assertEqual(frozen.order, ['prices', 'ledger', 'shop'])
        self.assertIn('prices/specs/Lib.antt', frozen.library)
        self.assertIn('ledger/src/lib.rt', frozen.fixed)
        self.assertIn('prices/Rattle.json', frozen.fixed)
        callers.write_tree(new / 'ledger', {'proofs/Lib.antt': b'changed'})
        result = {}
        code = callers.review_project(SimpleNamespace(before=old, after=new, library='prices'),
                                      Path('shop'), self.root / 'logs', result)
        self.assertEqual((code, result), (2, {'status': 'caller changed', 'files': ['ledger/proofs/Lib.antt']}))

    @unittest.skipUnless(sys.platform == 'linux' and (Path(os.environ.get('RATTLE_COMPILER', '')) / 'prove').is_dir(),
                         'needs a Linux compiler package with the proof kit')
    def test_losing_an_equality_reaches_a_caller_through_a_reexport(self):
        tactic = b'pub from Rattle.core.specs.Lemmas.Auto use auto as default_tactic\n'
        for side, relation in [('old', '≡'), ('new', '≤')]:
            prices = f'pub fn cost(p: u8) -> u8 ensures {{ result {relation} p }} {{ p }}'
            shop = 'pub fn invoice(p: u8) -> u8 ensures { result ≡ p } { ledger::cost(p) }'
            for name, code in [('prices', prices), ('ledger', 'pub use prices::cost;'), ('shop', shop)]:
                callers.write_tree(self.root / side / name, {'src/lib.rt': code.encode(), 'proofs/Lib.antt': tactic})
        args = SimpleNamespace(before=self.root / 'old', after=self.root / 'new', library='prices',
                               package=Path(os.environ['RATTLE_COMPILER']), caller=[Path('shop')], out=self.root, timeout=120)
        report = {}
        self.assertEqual(callers.review_packages(args, report), 1, report)
        project, = report['projects']
        self.assertEqual(project['observations'], [
            {'goal': 'shop::invoice::returns', 'before': 'proved', 'after': 'open'}])
        summary = callers.markdown(report)
        self.assertIn('shop → ledger → prices', summary)
        self.assertIn('shop/src/lib.rt:', summary)
        self.assertIn('result ≡ p → result ≤ p', summary)

    def test_the_copy_cannot_hide_a_left_out_or_rejected_input(self):
        old = self.root / 'old'
        empty = old / 'shop/proofs/group/Missing.ANTT'
        empty.mkdir(parents=True)
        with self.assertRaisesRegex(ValueError, 'leave out.*Missing.ANTT'):
            callers.freeze(old, Path('shop'), 'prices', self.root / 'empty')
        empty.rmdir()
        (old / 'ledger/proofs').write_text('not a folder')
        with self.assertRaisesRegex(ValueError, 'plain folder.*proofs'):
            callers.freeze(old, Path('shop'), 'prices', self.root / 'wrong-kind')

    @unittest.skipUnless(sys.platform == 'linux', 'uses a FIFO')
    def test_a_pipe_is_not_an_absent_proof(self):
        old = self.root / 'old'
        (old / 'shop/specs').mkdir()
        os.mkfifo(old / 'shop/specs/Pipe.antt')
        with self.assertRaisesRegex(ValueError, 'regular input.*Pipe.antt'):
            callers.freeze(old, Path('shop'), 'prices', self.root / 'pipe')

    @unittest.skipUnless(sys.platform == 'linux', 'uses a directory link')
    def test_a_link_to_the_temporary_folder_preserves_the_comparison(self):
        real, link = self.root / 'real', self.root / 'link'
        real.mkdir()
        link.symlink_to(real, target_is_directory=True)
        (self.root / 'new/shop/src/lib.rt').write_text('pub fn changed() {}')
        args = SimpleNamespace(before=self.root / 'old', after=self.root / 'new', library='prices')
        for folder in (real, link):
            with self.subTest(folder=folder), unittest.mock.patch.object(tempfile, 'tempdir', str(folder)):
                result = {}
                code = callers.review_project(args, Path('shop'), self.root / 'logs', result)
                self.assertEqual((code, result), (2, {'status': 'caller changed', 'files': ['shop/src/lib.rt']}))

    def test_a_package_must_be_in_the_tree_and_in_the_graph(self):
        old = self.root / 'old'
        manifest = old / 'shop/Rattle.json'
        data = json.loads(manifest.read_text())
        data['crates']['shop']['deps'] = []
        manifest.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, 'does not use'):
            callers.freeze(old, Path('shop'), 'prices', self.root / 'unused')
        data['packages']['ledger']['path'] = '../../new/ledger'
        manifest.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, 'inside'):
            callers.freeze(old, Path('shop'), 'prices', self.root / 'escape')

    def test_broken_hand_answer_without_an_open_goal(self):
        work = self.root.resolve() / 'old'
        row = dict(reason='error', version=1, severity='error', crate='ledger',
                   message='expected equality', file=str(work / 'ledger/proofs/Lib.antt'), line=15, column=42)
        finish = dict(reason='prove-finished', version=1, target='x86_64-linux', exit_status=101,
                      verdict='refused', errors=1, goals=0)
        order = ['prices', 'ledger', 'shop']
        after = callers.proof_result(map(json.dumps, [row, finish]), 101, self.routes, order)
        callers.locate(after, work, Path('shop'))
        summary, exit_code = callers.compare({'status': 'proved'}, after)
        self.assertEqual((summary, exit_code), ({'status': 'incomplete'}, 2))
        self.assertEqual(after['goals'], {})
        self.assertEqual(after['not_reached'], ['shop'])
        text = callers.markdown(dict(summary, scope='fresh', caller='shop', routes=self.routes, after=after))
        self.assertIn('stopped at: ledger', text)
        self.assertIn('ledger/proofs/Lib.antt:15:42', text)
        self.assertIn('ledger → prices', text)
        self.assertIn('not reached: shop', text)
        self.assertNotIn(str(work), text)
        self.assertNotIn('proved → open', text)

        row.update(crate=None, file='../../kit/Lib.antt')
        unknown = callers.proof_result(map(json.dumps, [row, finish]), 101, self.routes, order)
        callers.locate(unknown, work, Path('shop'))
        self.assertIsNone(unknown['location']['file'])
        self.assertNotIn('not_reached', unknown)

    def proof(self, *goals, **extra):
        code = 101 if goals else 0
        end = dict(reason='prove-finished', version=1, target='x86_64-linux', exit_status=code,
                   verdict='refused' if goals else 'proved', errors=0, goals=len(goals))
        rows = [dict(reason='goal', version=1, id=i, crate=name, declaration='sum', name='returns',
                     status='refused', message='result ≡ total') for i, name in enumerate(goals)]
        return callers.proof_result([json.dumps(row) + '\n' for row in rows + [end | extra]], code, self.routes,
                                    ['prices', 'ledger', 'shop'])

    def test_same_goal_names_do_not_mix_crates_or_invent_coverage(self):
        good = self.proof(checked=[{'crate': 'ledger', 'declaration': 'sum'}])
        bad = self.proof('shop', 'ledger')
        comparison, code = callers.compare(good, bad)
        self.assertEqual(code, 1)
        self.assertEqual(comparison['observations'], [
            {'goal': 'ledger::sum::returns', 'before': 'proved', 'after': 'open'},
            {'goal': 'shop::sum::returns', 'before': 'not reported', 'after': 'open'}])
        self.assertEqual(callers.compare(self.proof('prices'), bad)[1], 2)

    def test_stopping_at_the_middle_crate_does_not_clear_the_top_goal(self):
        stopped = self.proof('ledger')
        self.assertEqual(stopped['not_reached'], ['shop'])
        diff, code = callers.compare(self.proof('shop'), stopped)
        self.assertEqual(code, 1)
        self.assertIn({'goal': 'shop::sum::returns', 'before': 'open', 'after': 'not reported'}, diff['observations'])

    def test_no_positive_verdict_from_a_partial_run_or_an_assumption(self):
        for extra in (dict(assumed=['ffi']), dict(axioms=['choice']), dict(taken=['prices']),
                      dict(errors_found=4), dict(left_out=1)):
            with self.subTest(extra=extra):
                self.assertEqual(callers.compare(self.proof(), self.proof(**extra))[1], 2)
        for extra in (dict(exit_status=101), dict(target='elsewhere'), dict(goals=1), dict(version=42)):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                self.proof(**extra)
        with self.assertRaisesRegex(ValueError, 'ambiguous'):
            self.proof('shop', 'shop')
        with self.assertRaises(ValueError):
            callers.proof_result([], 0, self.routes, [])


COMPILER = '''#!%s
"""A stand-in: core's contracts are the text of its sources and specs, and `replace_array` needs the word KEPT in them."""
import sys
from pathlib import Path
step, args = sys.argv[1], sys.argv[2:]
after = lambda flag: [b for a, b in zip(args, args[1:]) if a == flag]
last = Path(args[-1]).read_text()
if step == 'contracts' and args[-1].startswith('library/core/'):
    last += ''.join(Path(a.split('=')[1]).read_text() for a in after('--antt'))
if 'BAD_' + step.upper() in last:
    sys.exit(print(%r) or 1)
if step == 'theorem':
    last += Path(after('--contracts')[0]).read_text()
    if 'KEPT' not in last:
        sys.exit(print(%r) or 1)
for name in after('--output') + after('--codegen-output') + after('--export-output'):
    if 'NO_' + step.upper() not in last:
        Path(name).write_text(last)
'''


@unittest.skipIf(sys.platform == 'win32', 'the stand-in compiler is a script')
class Review(unittest.TestCase):
    """The whole of `review`, with a stand-in for the kit and its compiler."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp, self.whole, self.count = Path(tmp.name), True, 0
        compiler = self.tmp / 'compiler'
        compiler.write_text(COMPILER % (sys.executable, OPEN, OPEN))
        compiler.chmod(0o755)
        for name in ['source/bazel/x', 'logic.hashes', 'prebuilt/checked_logic']:
            (self.tmp / 'kit' / name).parent.mkdir(parents=True, exist_ok=True)
            (self.tmp / 'kit' / name).write_text('')
        out = callers.cargo._PROVE_BIN + '/library/core/core.'
        def rule(step, kinds, *flags):
            writes = [out + kind for kind in kinds]
            words = [w for pair in zip(flags, writes) for w in pair]
            return {'label': '//library/core:core', 'writes': writes, 'args': [step, *words, 'library/core/src/lib.rt']}
        kit = SimpleNamespace(
            compiler_path=compiler, json_sha='', data={'compiler_sha256': ''}, p=lambda rel: self.tmp / 'kit' / rel,
            recipe=[rule('interface', ['rti', 'rtc'], '--output', '--codegen-output'),
                    rule('bodies', ['rtb'], '--output'), rule('contracts', ['contracts'], '--output')],
            logic_words=lambda *a: [], check_replay=lambda: None, still_whole=lambda: self.whole)
        kit.recipe[2]['args'][1:1] = ['--antt', 'Gone.antt=library/core/specs/Gone.antt']  # only the release has it
        patch = unittest.mock.patch.object(callers.cargo.Kit, 'load', lambda *a, **k: kit)
        patch.start()
        self.addCleanup(patch.stop)

    def review(self, old, new, caller='', builds=('', ''), build='rattle_library(name = "rows")'):
        self.count += 1
        root = self.tmp / str(self.count)
        for name, spec, core in (('a', old, builds[0]), ('b', new, builds[1])):
            callers.write_tree(root / name, {
                'src/lib.rt': b'', 'BUILD.bazel': core.encode(), 'specs/It.antt': spec.encode(),
                'tests/rows/src/lib.rt': caller.encode(),
                'tests/rows/BUILD.bazel': ('load("//bazel:rules.bzl", "rattle_library")\n' + build).encode()})
        (root / 'out').mkdir()
        report = {}
        args = SimpleNamespace(before=root / 'a', after=root / 'b', caller=Path('tests/rows'), out=root / 'out',
                               package=self.tmp, timeout=60)
        return callers.review(args, report), report

    def test_each_side_is_checked_with_its_own_core(self):
        for old, new, states in [('KEPT', '', ('proved', 'open')), ('', 'KEPT', ('open', 'proved'))]:
            with self.subTest(states):
                code, report = self.review(old, new)
                self.assertEqual((code, report['before']['status'], report['after']['status']), (1, *states))
        self.assertEqual(self.review('KEPT', 'KEPT')[0], 0)

    def test_a_step_that_failed_or_wrote_nothing_is_no_verdict(self):
        for word in ['BAD_TYPING', 'NO_TYPING', 'BAD_CONTRACTS', 'NO_THEOREM']:
            with self.subTest(word):
                code, report = self.review('KEPT', 'KEPT', caller='// ' + word)
                self.assertEqual((code, report['status']), (2, 'incomplete'))
                self.assertNotIn('goals', report['after'])

    def test_what_it_does_not_compare_is_refused(self):
        for how in [{'builds': ('', 'x')}, {'build': 'rattle_library(name = "rows", axioms = ["a"])'}]:
            with self.subTest(how), self.assertRaises(ValueError):
                self.review('KEPT', 'KEPT', **how)
        self.whole = False
        with self.assertRaises(ValueError):
            self.review('KEPT', 'KEPT')
