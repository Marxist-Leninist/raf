# SPDX-License-Identifier: Apache-2.0
"""Run with the installed rattle_py example wheel, using local socket pairs."""

from array import array
from concurrent.futures import ThreadPoolExecutor
import socket
import unittest

import rattle_py
from stream_buffers import recv_exact_into, recv_scaled_f32_into, send_exact


class StreamTests(unittest.TestCase):
    def setUp(self):
        self.left, self.right = socket.socketpair()
        for sock in self.left, self.right:
            self.addCleanup(sock.close)
            sock.settimeout(2.0)

    def test_fragmented_native_kernel_roundtrip_and_reuse(self):
        slot = array("f", [0.0] * 6)
        address = slot.buffer_info()
        original = array("f", [-3, 0, 4, 1, -1, 0.5])
        result = array("f", [0.0] * 6)
        expected = array("f", [6, 0, -8, -2, 2, -1])
        receiver = self.right

        class Fragments:
            def recv_into(inner, dst):
                self.assertIs(dst.obj, slot)
                return receiver.recv_into(dst, 3)  # split even individual floats

        for _ in range(2):
            send_exact(self.left, original, 24)
            with memoryview(slot).cast("B").cast("f", shape=[2, 3]) as matrix:
                recv_scaled_f32_into(Fragments(), matrix, 24, -2)
            self.assertEqual(slot.buffer_info(), address)
            send_exact(self.right, slot, 24)
            recv_exact_into(self.left, result, 24)
            self.assertEqual(result, expected)
            self.assertEqual(rattle_py.dot(result, result), 109.0)
        slot.append(0)  # no lingering buffer exports

    def test_opaque_u16_payload_and_next_frame(self):
        # Preserve signed zeros, exceptional float bit patterns and every byte.
        src = array("H", [0, 0x8000, 0x7FC1, 0xFFFF])
        dst = array("H", [1] * 4)
        send_exact(self.left, memoryview(src).toreadonly(), 8)
        send_exact(self.left, b"next", 4)
        recv_exact_into(self.right, dst, 8)
        self.assertEqual(src, dst)
        tail = bytearray(4)
        recv_exact_into(self.right, tail, 4)
        self.assertEqual(tail, b"next")

    def test_large_payload_with_socket_backpressure(self):
        # The entire frame cannot fit in the socket buffer at once.
        self.left.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 16384)
        src = array("H", range(65536)) * 16
        dst = array("H", [0]) * len(src)
        size = len(src) * src.itemsize
        with ThreadPoolExecutor(max_workers=1) as pool:
            sent = pool.submit(send_exact, self.left, src, size)
            recv_exact_into(self.right, dst, size)
            sent.result()
        self.assertEqual(src, dst)

    def test_short_frame_does_not_run_kernel(self):
        dst = array("f", [3.0, 9.0])
        self.left.sendall(array("f", [5.0]))
        self.left.shutdown(socket.SHUT_WR)
        with self.assertRaisesRegex(EOFError, "4 of 8"):
            recv_scaled_f32_into(self.right, dst, 8, 10)
        self.assertEqual(dst, array("f", [5.0, 9.0]))
        dst.append(0)

    def test_invalid_layouts_rejected_before_io(self):
        self.left.sendall(b"abcd")
        for target, size, error in [
            (b"....", 4, ValueError),
            (memoryview(bytearray(8))[::2], 4, ValueError),
            (array("d", [0.0]), 8, TypeError),
            (bytearray(4), 5, ValueError),
            (bytearray(4), -1, ValueError),
        ]:
            with self.subTest(target=target, size=size), self.assertRaises(error):
                recv_exact_into(self.right, target, size)
        with self.assertRaises(TypeError):
            recv_scaled_f32_into(self.right, bytearray(4), 4, 1)
        unaligned = memoryview(bytearray(5))[1:].cast("f")
        with self.assertRaises(ValueError):
            recv_scaled_f32_into(self.right, unaligned, 4, 1)
        with self.assertRaises(ValueError):
            send_exact(self.left, b"tail", 2)
        self.assertEqual(self.right.recv(4), b"abcd")

    def test_empty_frames_do_not_touch_socket(self):
        send_exact(None, b"", 0)
        recv_exact_into(None, bytearray(), 0)
        recv_scaled_f32_into(None, array("f"), 0, 2)


if __name__ == "__main__":
    unittest.main()
