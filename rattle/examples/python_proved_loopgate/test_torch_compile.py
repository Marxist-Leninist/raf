#!/usr/bin/env python3
# Copyright 2027 Rattle contributors
# SPDX-License-Identifier: Apache-2.0
"""Check real and fake PyTorch metadata plus full-graph capture of the native loop-gate op.

Build an extension with `cargo rattle pyext --torch-ops --release` and add its
output directory to PYTHONPATH. Requires PyTorch >= 2.4 and NumPy.
This tests Python glue, not new Rattle proofs or GPU execution.
"""
import unittest

import torch
from torch._subclasses.fake_tensor import FakeTensorMode
import python_proved_loopgate as lg


class TorchCompileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        lg.register_torch_ops()
        cls.rescale = torch.ops.python_proved_loopgate.depth_budget_rescale_into.default
        cls.hinge_mask = torch.ops.python_proved_loopgate.seq_mean_hinge_mask_into.default

    def test_noncontiguous_fake_metadata_matches_eager(self):
        src = torch.tensor([[100, 200, 300], [400, 500, 600]], dtype=torch.uint32).t()
        self.assertFalse(src.is_contiguous())
        original = src.clone()
        out = self.rescale(src, 600)
        self.assertTrue(out.is_contiguous())
        self.assertEqual(out.tolist(), [[28, 114], [57, 142], [85, 171]])
        self.assertTrue(torch.equal(src, original))
        with FakeTensorMode() as mode:
            f_out = self.rescale(mode.from_tensor(src), 600)
            self.assertEqual(f_out.shape, out.shape)
            self.assertEqual(f_out.dtype, out.dtype)
            self.assertEqual(f_out.device, out.device)
            self.assertEqual(f_out.stride(), out.stride())
        # opcheck's metadata comparator alone does not detect every stride mismatch.
        self.assertEqual(
            torch.library.opcheck(self.rescale, (src, 600),
                test_utils=("test_schema", "test_faketensor")),
            {"test_schema": "SUCCESS", "test_faketensor": "SUCCESS"},
        )

    def test_fake_and_eager_reject_bad_dtype(self):
        def check():
            with self.assertRaisesRegex(TypeError, "expected dtype"):
                self.rescale(torch.empty(6, dtype=torch.float32), 600)
            # Validate every read-only buffer, not only the shape source.
            with self.assertRaisesRegex(TypeError, "expected dtype"):
                self.hinge_mask(torch.empty(8, dtype=torch.int64),
                                torch.empty(2, dtype=torch.int32), 250, 4)
        check()
        with FakeTensorMode():
            check()

    def test_fake_and_eager_reject_sparse_layout(self):
        def check():
            with self.assertRaisesRegex(ValueError, "strided tensor"):
                src = torch.empty((2, 3), dtype=torch.uint32, layout=torch.sparse_coo)
                self.rescale(src, 600)
        check()
        with FakeTensorMode():
            check()

    def test_fake_cuda_refused(self):
        # Fake CUDA devices are constructible even on CPU-only machines. The native bridge
        # is CPU-only and must refuse them during tracing instead of promising a CUDA output.
        with FakeTensorMode():
            with self.assertRaisesRegex(ValueError, "requires CPU tensor"):
                self.rescale(torch.empty(6, dtype=torch.uint32, device="cuda"), 600)

    def test_torch_compile_fullgraph_dynamic_shapes(self):
        # A backend returning the captured GraphModule explicitly proves full-graph capture;
        # it does not claim kernel fusion or Inductor/CUDA acceleration.
        captured = []
        def backend(graph, sample_inputs):
            captured.append(graph)
            return graph.forward
        def fn(src):
            return self.rescale(src, 600).view(-1)
        compiled = torch.compile(fn, backend=backend, fullgraph=True, dynamic=True)
        for shape in ((2, 3), (4, 5)):
            x = torch.arange(shape[0] * shape[1], dtype=torch.int64).reshape(shape).t().to(torch.uint32)
            self.assertFalse(x.is_contiguous())
            expect = self.rescale(x, 600).view(-1)
            actual = compiled(x)
            self.assertTrue(torch.equal(expect, actual))
            self.assertEqual(expect.stride(), actual.stride())
        self.assertGreaterEqual(len(captured), 1)
        self.assertTrue(all(any("depth_budget_rescale_into" in str(node.target)
                                for node in graph.graph.nodes) for graph in captured))


if __name__ == "__main__":
    unittest.main(verbosity=2)
