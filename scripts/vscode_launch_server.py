"""VS Code Run & Debug (F5) launcher for muse-strata-vram16gb-blackwell.

Launches root serve_512k.ps1 / serve_1m.ps1 (or stop_server.ps1) and binds the child
process tree to a Windows Job Object (JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE) so clicking
the red Stop button (Shift+F5) in VS Code always cleans up strata-glimmer.exe /
llama-server.exe and releases GPU VRAM cleanly.
"""
from __future__ import annotations

import argparse
import ctypes
import ctypes.wintypes as wt
import signal
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SERVE_512K_PS1 = ROOT / "serve_512k.ps1"
SERVE_1M_PS1 = ROOT / "serve_1m.ps1"
STOP_PS1 = ROOT / "stop_server.ps1"


class _IO_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("ReadOperationCount", ctypes.c_uint64),
        ("WriteOperationCount", ctypes.c_uint64),
        ("OtherOperationCount", ctypes.c_uint64),
        ("ReadTransferCount", ctypes.c_uint64),
        ("WriteTransferCount", ctypes.c_uint64),
        ("OtherTransferCount", ctypes.c_uint64),
    ]


class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", ctypes.c_int64),
        ("PerJobUserTimeLimit", ctypes.c_int64),
        ("LimitFlags", wt.DWORD),
        ("MinimumWorkingSetSize", ctypes.c_size_t),
        ("MaximumWorkingSetSize", ctypes.c_size_t),
        ("ActiveProcessLimit", wt.DWORD),
        ("Affinity", ctypes.c_size_t),
        ("PriorityClass", wt.DWORD),
        ("SchedulingClass", wt.DWORD),
    ]


class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
        ("IoInfo", _IO_COUNTERS),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


def _create_kill_on_close_job() -> wt.HANDLE | None:
    if sys.platform != "win32":
        return None
    k32 = ctypes.windll.kernel32
    k32.CreateJobObjectW.restype = wt.HANDLE
    k32.SetInformationJobObject.argtypes = [wt.HANDLE, ctypes.c_int, ctypes.c_void_p, wt.DWORD]
    k32.SetInformationJobObject.restype = wt.BOOL
    k32.AssignProcessToJobObject.argtypes = [wt.HANDLE, wt.HANDLE]
    k32.AssignProcessToJobObject.restype = wt.BOOL

    hjob = k32.CreateJobObjectW(None, None)
    if not hjob:
        return None
    info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
    info.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if not k32.SetInformationJobObject(hjob, 9, ctypes.byref(info), ctypes.sizeof(info)):
        k32.CloseHandle(hjob)
        return None
    return hjob


def _assign_to_job(hjob: wt.HANDLE | None, proc: subprocess.Popen) -> None:
    if not hjob or sys.platform != "win32":
        return
    k32 = ctypes.windll.kernel32
    k32.OpenProcess.restype = wt.HANDLE
    hproc = k32.OpenProcess(0x0100 | 0x0001, False, proc.pid)
    if hproc:
        try:
            k32.AssignProcessToJobObject(hjob, hproc)
        finally:
            k32.CloseHandle(hproc)


def _run_stop_script() -> None:
    subprocess.run(
        ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(STOP_PS1)],
        cwd=str(ROOT),
        check=False,
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="VS Code F5 launcher for muse-strata-vram16gb-blackwell")
    ap.add_argument("--preset", default="512k", choices=["512k", "1m", "1m-nodraft", "llama-256k"])
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--effort", default="xhigh", choices=["low", "medium", "high", "xhigh"])
    ap.add_argument("--no-disk-cache", action="store_true")
    ap.add_argument("--stop-only", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        hjob = _create_kill_on_close_job()
        ok = hjob is not None
        if hjob:
            ctypes.windll.kernel32.CloseHandle(hjob)
        print(
            f"SELF_TEST OK: job_object={ok}, "
            f"serve_512k={SERVE_512K_PS1.is_file()}, "
            f"serve_1m={SERVE_1M_PS1.is_file()}, "
            f"stop={STOP_PS1.is_file()}"
        )
        return 0 if (ok and SERVE_512K_PS1.is_file() and SERVE_1M_PS1.is_file() and STOP_PS1.is_file()) else 1

    if args.stop_only:
        _run_stop_script()
        return 0

    script = SERVE_1M_PS1 if args.preset in ("1m", "1m-nodraft") else SERVE_512K_PS1
    cmd = [
        "powershell.exe",
        "-NoProfile",
        "-ExecutionPolicy",
        "Bypass",
        "-File",
        str(script),
        "-Port",
        str(args.port),
        "-ReasoningEffort",
        args.effort,
    ]
    if args.preset == "1m-nodraft":
        cmd += ["-NoDraft", "-Kv", "nvfp4", "-PrefillChunk", "1024"]
    elif args.preset == "llama-256k":
        cmd += ["-Engine", "llama", "-Ctx", "262144"]
    if args.no_disk_cache:
        cmd.append("-NoDiskCache")

    _run_stop_script()

    hjob = _create_kill_on_close_job()
    print(f"[VSCode Launch] Running: {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(cmd, cwd=str(ROOT))
    _assign_to_job(hjob, proc)

    def _handle_stop(signum, frame):
        print("\n[VSCode Launch] Stop signal received -> shutting down server cleanly...", flush=True)
        _run_stop_script()
        if proc.poll() is None:
            proc.terminate()

    for sig_name in ("SIGINT", "SIGTERM", "SIGBREAK"):
        sig = getattr(signal, sig_name, None)
        if sig is not None:
            signal.signal(sig, _handle_stop)

    try:
        return proc.wait()
    except KeyboardInterrupt:
        _handle_stop(signal.SIGINT, None)
        return 0
    finally:
        if proc.poll() is None:
            _run_stop_script()
        if hjob:
            ctypes.windll.kernel32.CloseHandle(hjob)


if __name__ == "__main__":
    raise SystemExit(main())
