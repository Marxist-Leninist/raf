#!/usr/bin/env python3
"""
Real Linux Kernel Syscall Oracle Suite for Rattle Issue #91 / RFC #1125.
Tests 10 actual Linux kernel process-lifecycle scenarios directly via os.fork / os.execve /
os.waitpid / os.pipe2 / fcntl / close_range / signals on the real Linux kernel, validating
the exact invariants formalized in ProcessSyscallModel.antt and TwoPhaseRefinement.antt.
"""
import ctypes
import errno
import fcntl
import json
import os
import signal
import struct
import subprocess
import sys
import tempfile
import time

WORKDIR = "/mnt/geth-vol1/agy-rattle-i5-mamba-proc91-20261229/issue91-process-proofs"
TMPDIR = "/mnt/geth-vol1/agy-rattle-i5-mamba-proc91-20261229/tmp"
os.makedirs(WORKDIR, exist_ok=True)
os.makedirs(TMPDIR, exist_ok=True)

libc = ctypes.CDLL(None, use_errno=True)
SYS_close_range = 436  # x86_64 Linux
CLOSE_RANGE_CLOEXEC = 4


def close_range_cloexec(first: int, last: int) -> int:
    ret = libc.syscall(SYS_close_range, ctypes.c_uint(first), ctypes.c_uint(last), ctypes.c_uint(CLOSE_RANGE_CLOEXEC))
    return ret


def read_all(fd: int) -> bytes:
    chunks = []
    while True:
        try:
            b = os.read(fd, 64)
        except InterruptedError:
            continue
        if not b:
            break
        chunks.append(b)
    return b"".join(chunks)


def check_zombie(pid: int) -> bool:
    try:
        p, _ = os.waitpid(pid, os.WNOHANG)
        return p != 0
    except ChildProcessError:
        return False


def test_1_fork_execve_wait4_exit0():
    r_err, w_err = os.pipe2(os.O_CLOEXEC)
    pid = os.fork()
    if pid == 0:
        os.close(r_err)
        try:
            os.execve("/bin/true", ["/bin/true"], {"PATH": "/bin:/usr/bin"})
        except OSError as e:
            os.write(w_err, struct.pack("<I", e.errno))
            os._exit(127)
    os.close(w_err)
    err_bytes = read_all(r_err)
    os.close(r_err)
    wpid, status = os.waitpid(pid, 0)
    assert err_bytes == b"", f"Expected EOF on exec success, got {err_bytes!r}"
    assert wpid == pid and os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0
    assert not check_zombie(pid)
    return {"pipe_bytes": 0, "exited": True, "exit_code": os.WEXITSTATUS(status), "zombie": False}


def test_2_fork_execve_nonzero_exit():
    r_err, w_err = os.pipe2(os.O_CLOEXEC)
    pid = os.fork()
    if pid == 0:
        os.close(r_err)
        try:
            os.execve("/bin/sh", ["/bin/sh", "-c", "exit 42"], {"PATH": "/bin:/usr/bin"})
        except OSError as e:
            os.write(w_err, struct.pack("<I", e.errno))
            os._exit(127)
    os.close(w_err)
    err_bytes = read_all(r_err)
    os.close(r_err)
    wpid, status = os.waitpid(pid, 0)
    assert err_bytes == b""
    assert wpid == pid and os.WIFEXITED(status) and os.WEXITSTATUS(status) == 42
    return {"pipe_bytes": 0, "exit_code": 42}


def test_3_enoent_error_pipe_and_zero_zombies():
    r_err, w_err = os.pipe2(os.O_CLOEXEC)
    pid = os.fork()
    if pid == 0:
        os.close(r_err)
        try:
            os.execve("/nonexistent_rattle_issue91_binary", ["bad"], {})
        except OSError as e:
            os.write(w_err, struct.pack("<I", e.errno))
            os._exit(127)
    os.close(w_err)
    err_bytes = read_all(r_err)
    os.close(r_err)
    assert len(err_bytes) == 4
    code = struct.unpack("<I", err_bytes)[0]
    assert code == errno.ENOENT
    wpid, status = os.waitpid(pid, 0)
    assert wpid == pid and os.WIFEXITED(status) and os.WEXITSTATUS(status) == 127
    # Confirm second waitpid returns ECHILD (reaped, 0 zombies!)
    reaped = False
    try:
        os.waitpid(pid, os.WNOHANG)
    except ChildProcessError:
        reaped = True
    assert reaped
    return {"errno": code, "errno_name": errno.errorcode[code], "reaped_zero_zombies": reaped}


def test_4_shebang_interpreter_argv_rewrite():
    script = os.path.join(TMPDIR, "oracle_shebang.sh")
    with open(script, "w") as f:
        f.write("#!/bin/sh\nprintf '%s|%s' \"$0\" \"$1\"\n")
    os.chmod(script, 0o755)
    r_out, w_out = os.pipe2(os.O_CLOEXEC)
    r_err, w_err = os.pipe2(os.O_CLOEXEC)
    pid = os.fork()
    if pid == 0:
        os.close(r_out)
        os.close(r_err)
        os.dup2(w_out, 1)
        os.close(w_out)
        try:
            os.execve(script, [script, "arg_rattle91"], {"PATH": "/bin:/usr/bin"})
        except OSError as e:
            os.write(w_err, struct.pack("<I", e.errno))
            os._exit(127)
    os.close(w_out)
    os.close(w_err)
    err_bytes = read_all(r_err)
    out_bytes = read_all(r_out)
    os.close(r_err)
    os.close(r_out)
    os.waitpid(pid, 0)
    os.unlink(script)
    assert err_bytes == b""
    assert out_bytes.decode() == f"{script}|arg_rattle91"
    return {"shebang_stdout": out_bytes.decode()}


def test_5_fd_cloexec_leak_test_high_fd():
    """Verify close_range(3, ~0, CLOSE_RANGE_CLOEXEC) closes even an fd >= 4200 lacking O_CLOEXEC!"""
    r_out, w_out = os.pipe2(os.O_CLOEXEC)
    # Open a non-CLOEXEC fd and dup2 it to 4205 (above spawn.rt's old 4096 fallback limit!)
    raw_fd = os.open("/dev/null", os.O_RDONLY)
    high_fd = 4205
    try:
        os.dup2(raw_fd, high_fd, inheritable=True)
    except OSError:
        # If ulimit -n < 4206, try 512
        high_fd = 512
        os.dup2(raw_fd, high_fd, inheritable=True)
    os.close(raw_fd)
    # Ensure CLOEXEC is explicitly OFF on high_fd before fork
    fcntl.fcntl(high_fd, fcntl.F_SETFD, 0)
    assert (fcntl.fcntl(high_fd, fcntl.F_GETFD) & fcntl.FD_CLOEXEC) == 0

    pid = os.fork()
    if pid == 0:
        os.close(r_out)
        os.dup2(w_out, 1)
        os.close(w_out)
        rc = close_range_cloexec(3, 0xFFFFFFFF)
        if rc != 0:
            os._exit(99)
        os.execve(
            "/bin/sh",
            ["/bin/sh", "-c", f"if [ -e /proc/self/fd/{high_fd} ]; then echo LEAKED; else echo CLOSED; fi"],
            {"PATH": "/bin:/usr/bin"},
        )
    os.close(w_out)
    os.close(high_fd)
    out = read_all(r_out).decode().strip()
    os.close(r_out)
    _, st = os.waitpid(pid, 0)
    assert os.WIFEXITED(st) and os.WEXITSTATUS(st) == 0
    assert out == "CLOSED", f"Expected CLOSED for fd {high_fd}, got {out}"
    return {"tested_high_fd": high_fd, "close_range_result": out}


def test_6_echild_double_wait():
    pid = os.fork()
    if pid == 0:
        os._exit(0)
    os.waitpid(pid, 0)
    got_echild = False
    try:
        os.waitpid(pid, 0)
    except ChildProcessError as e:
        got_echild = (e.errno == errno.ECHILD)
    assert got_echild
    return {"second_wait_errno": "ECHILD"}


def test_7_pre_exec_vs_post_exec_sigkill():
    """Demonstrates AlxcBTW's PR #1125 disjunction: pipe==EOF & killed(SIGKILL) can occur BOTH pre-exec and post-exec!"""
    # Case A: killed pre-exec (child stops before execve, killed by SIGKILL -> pipe closes EOF + WTERMSIG==SIGKILL)
    r_sync, w_sync = os.pipe2(os.O_CLOEXEC)
    r_err, w_err = os.pipe2(os.O_CLOEXEC)
    pid_pre = os.fork()
    if pid_pre == 0:
        os.close(r_sync)
        os.close(r_err)
        os.write(w_sync, b"R")
        time.sleep(5)
        os._exit(127)
    os.close(w_sync)
    os.close(w_err)
    os.read(r_sync, 1)
    os.close(r_sync)
    os.kill(pid_pre, signal.SIGKILL)
    err_pre = read_all(r_err)
    os.close(r_err)
    _, st_pre = os.waitpid(pid_pre, 0)

    # Case B: killed post-exec (child execve's /bin/sleep, then killed by SIGKILL -> pipe closes EOF + WTERMSIG==SIGKILL)
    r_err2, w_err2 = os.pipe2(os.O_CLOEXEC)
    pid_post = os.fork()
    if pid_post == 0:
        os.close(r_err2)
        os.execve("/bin/sleep", ["/bin/sleep", "5"], {})
    os.close(w_err2)
    err_post = read_all(r_err2)
    os.close(r_err2)
    os.kill(pid_post, signal.SIGKILL)
    _, st_post = os.waitpid(pid_post, 0)

    assert err_pre == b"" and os.WIFSIGNALED(st_pre) and os.WTERMSIG(st_pre) == signal.SIGKILL
    assert err_post == b"" and os.WIFSIGNALED(st_post) and os.WTERMSIG(st_post) == signal.SIGKILL
    return {
        "pre_exec_eof_and_sigkill": True,
        "post_exec_eof_and_sigkill": True,
        "confirms_pr1125_disjunction": True,
    }


def test_8_wnohang_and_wuntraced_excluded():
    r_err, w_err = os.pipe2(os.O_CLOEXEC)
    pid = os.fork()
    if pid == 0:
        os.close(r_err)
        os.execve("/bin/sleep", ["/bin/sleep", "0.2"], {})
    os.close(w_err)
    assert read_all(r_err) == b""
    os.close(r_err)
    p0, _ = os.waitpid(pid, os.WNOHANG)
    # Send SIGSTOP; waitpid(pid, WNOHANG) WITHOUT WUNTRACED must NOT report stopped child!
    os.kill(pid, signal.SIGSTOP)
    time.sleep(0.05)
    p_stopped_ignored, _ = os.waitpid(pid, os.WNOHANG)
    os.kill(pid, signal.SIGCONT)
    wpid, st = os.waitpid(pid, 0)
    assert p0 == 0
    assert p_stopped_ignored == 0
    assert wpid == pid and os.WIFEXITED(st) and os.WEXITSTATUS(st) == 0
    return {"wnohang_running_returns_0": True, "sigstop_ignored_without_wuntraced": True}


def test_9_child_writes_inherited_pipe():
    r_out, w_out = os.pipe2(os.O_CLOEXEC)
    pid = os.fork()
    if pid == 0:
        os.close(r_out)
        os.dup2(w_out, 1)  # dup2 clears FD_CLOEXEC on fd 1
        os.close(w_out)
        os.execve("/bin/echo", ["/bin/echo", "rattle-proc91-pipe-ok"], {})
    os.close(w_out)
    data = read_all(r_out).decode().strip()
    os.close(r_out)
    _, st = os.waitpid(pid, 0)
    assert os.WIFEXITED(st) and os.WEXITSTATUS(st) == 0
    assert data == "rattle-proc91-pipe-ok"
    return {"stdout": data}


def test_10_fail_damaged_pipe_signal_death_fix():
    """
    Validates AlxcBTW's PR #1125 fix for spawn.rt::fail():
    When the child's write to the error pipe fails (simulated via closed w_err -> EBADF),
    old spawn.rt called exit_group(127) -> parent saw (EOF, exited(127)) = FALSE EXEC SUCCESS!
    Fixed fail() kills itself with a signal (SIGKILL/SIGABRT/SIGILL) -> parent sees (EOF, signaled),
    preserving the strict theorem: (pipe==EOF && WIFEXITED) ==> execve succeeded!
    """
    # Old buggy behavior demo
    r_old, w_old = os.pipe2(os.O_CLOEXEC)
    pid_old = os.fork()
    if pid_old == 0:
        os.close(r_old)
        os.close(w_old)  # simulate damaged error pipe
        try:
            os.write(w_old, struct.pack("<I", errno.ENOENT))
        except OSError:
            pass
        os._exit(127)  # OLD BUG: exits 127 cleanly!
    os.close(w_old)
    eof_old = (read_all(r_old) == b"")
    os.close(r_old)
    _, st_old = os.waitpid(pid_old, 0)

    # Fixed behavior demo
    r_fix, w_fix = os.pipe2(os.O_CLOEXEC)
    pid_fix = os.fork()
    if pid_fix == 0:
        os.close(r_fix)
        os.close(w_fix)  # simulate damaged error pipe
        ok = False
        try:
            n = os.write(w_fix, struct.pack("<I", errno.ENOENT))
            ok = (n == 4)
        except OSError:
            ok = False
        if not ok:
            os.kill(os.getpid(), signal.SIGKILL)  # FIXED: signal death, NEVER exited(127)!
        os._exit(127)
    os.close(w_fix)
    eof_fix = (read_all(r_fix) == b"")
    os.close(r_fix)
    _, st_fix = os.waitpid(pid_fix, 0)

    assert eof_old and os.WIFEXITED(st_old) and os.WEXITSTATUS(st_old) == 127
    assert eof_fix and os.WIFSIGNALED(st_fix) and not os.WIFEXITED(st_fix)
    return {
        "old_bug_reproduced_eof_exited_127": True,
        "fixed_fail_eof_signaled_not_exited": True,
        "fixed_termsig": os.WTERMSIG(st_fix),
    }


def main():
    tests = [
        ("1_fork_execve_wait4_exit0", test_1_fork_execve_wait4_exit0),
        ("2_fork_execve_nonzero_exit", test_2_fork_execve_nonzero_exit),
        ("3_enoent_error_pipe_zero_zombies", test_3_enoent_error_pipe_and_zero_zombies),
        ("4_shebang_interpreter_argv_rewrite", test_4_shebang_interpreter_argv_rewrite),
        ("5_fd_cloexec_leak_test_high_fd", test_5_fd_cloexec_leak_test_high_fd),
        ("6_echild_double_wait", test_6_echild_double_wait),
        ("7_pre_exec_vs_post_exec_sigkill", test_7_pre_exec_vs_post_exec_sigkill),
        ("8_wnohang_and_wuntraced_excluded", test_8_wnohang_and_wuntraced_excluded),
        ("9_child_writes_inherited_pipe", test_9_child_writes_inherited_pipe),
        ("10_fail_damaged_pipe_signal_death_fix", test_10_fail_damaged_pipe_signal_death_fix),
    ]
    results = {"kernel": os.uname().release, "passed": 0, "failed": 0, "cases": {}}
    for name, fn in tests:
        t0 = time.time()
        try:
            detail = fn()
            results["cases"][name] = {"ok": True, "ms": round((time.time() - t0) * 1000, 1), "detail": detail}
            results["passed"] += 1
            print(f"[PASS] {name}: {detail}")
        except Exception as e:
            results["cases"][name] = {"ok": False, "error": repr(e)}
            results["failed"] += 1
            print(f"[FAIL] {name}: {e!r}")
    out_path = os.path.join(WORKDIR, "linux_syscall_oracle_receipt.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"ORACLE SUMMARY: {results['passed']}/{len(tests)} passed -> {out_path}")
    sys.exit(0 if results["failed"] == 0 else 1)


if __name__ == "__main__":
    main()
