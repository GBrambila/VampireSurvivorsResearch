"""Recursos dos processos e limites locais de threads numéricas."""

from contextlib import contextmanager
import os
import sys
from typing import NamedTuple


_THREAD_LIMITS = dict.fromkeys(("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                               "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"), "1")


def limit_numeric_threads() -> None:
    # NumPy e as bibliotecas nativas leem estas variáveis na inicialização.
    os.environ.update(_THREAD_LIMITS)


@contextmanager
def numeric_thread_limits():
    previous = {name: os.environ.get(name) for name in _THREAD_LIMITS}
    limit_numeric_threads()
    try:
        yield
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


if sys.platform == "win32":
    import ctypes as c
    from ctypes import wintypes as w

    class _MemoryCounters(c.Structure):
        # PROCESS_MEMORY_COUNTERS_EX, de psapi.h.
        _fields_ = [("cb", w.DWORD), ("PageFaultCount", w.DWORD)] + [
            (name, c.c_size_t) for name in (
                "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage",
                "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage",
                "PrivateUsage",
            )
        ]

    def _process_memory(handle):
        counters = _MemoryCounters()
        counters.cb = c.sizeof(counters)
        measure = c.windll.psapi.GetProcessMemoryInfo
        measure.argtypes = (w.HANDLE, c.POINTER(_MemoryCounters), w.DWORD)
        if not measure(handle, c.byref(counters), counters.cb):
            raise c.WinError()
        return counters


class ProcessResources(NamedTuple):
    working_set_bytes: int
    private_commit_bytes: int
    cpu_seconds: float


@contextmanager
def process_resource_sampler(pids: list[int]):
    if sys.platform != "win32":
        yield None
        return
    kernel = c.windll.kernel32
    open_process = kernel.OpenProcess
    open_process.argtypes = (w.DWORD, w.BOOL, w.DWORD)
    open_process.restype = w.HANDLE
    close_handle = kernel.CloseHandle
    close_handle.argtypes = (w.HANDLE,)
    get_times = kernel.GetProcessTimes
    get_times.argtypes = (w.HANDLE, *(c.POINTER(w.FILETIME),) * 4)

    handles = []

    def sample() -> ProcessResources:
        rss = private = cpu_ticks = 0
        created, exited, kernel_time, user_time = (w.FILETIME() for _ in range(4))
        for handle in handles:
            memory = _process_memory(handle)
            rss += memory.WorkingSetSize
            private += memory.PrivateUsage
            if not get_times(handle, c.byref(created), c.byref(exited), c.byref(kernel_time), c.byref(user_time)):
                raise c.WinError()
            for ticks in (kernel_time, user_time):
                cpu_ticks += (ticks.dwHighDateTime << 32) + ticks.dwLowDateTime
        return ProcessResources(rss, private, cpu_ticks / 10_000_000)

    try:
        for pid in pids:
            handle = open_process(0x0400 | 0x0010, False, pid)  # Query information e VM read.
            if not handle:
                raise c.WinError()
            handles.append(handle)
        yield sample
    finally:
        for handle in handles:
            close_handle(handle)


def peak_rss_bytes() -> int | None:
    if sys.platform == "win32":
        process = c.windll.kernel32.GetCurrentProcess
        process.restype = w.HANDLE
        try:
            return _process_memory(process()).PeakWorkingSetSize
        except OSError:
            return None

    if sys.platform.startswith(("linux", "darwin")):
        import resource

        scale = 1 if sys.platform == "darwin" else 1024
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale
    return None
