"""Medição de memória residente para os comandos de pesquisa."""

import sys


def peak_rss_bytes() -> int | None:
    if sys.platform == "win32":
        import ctypes as c
        from ctypes import wintypes as w

        class Counters(c.Structure):
            # PROCESS_MEMORY_COUNTERS, de psapi.h.
            _fields_ = [("cb", w.DWORD), ("PageFaultCount", w.DWORD)] + [
                (name, c.c_size_t) for name in (
                    "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage",
                    "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage",
                )
            ]

        counters = Counters()
        counters.cb = c.sizeof(counters)
        process = c.windll.kernel32.GetCurrentProcess
        process.restype = w.HANDLE
        measure = c.windll.psapi.GetProcessMemoryInfo
        measure.argtypes = (w.HANDLE, c.POINTER(Counters), w.DWORD)
        return int(counters.PeakWorkingSetSize) if measure(process(), c.byref(counters), counters.cb) else None

    if sys.platform.startswith(("linux", "darwin")):
        import resource

        scale = 1 if sys.platform == "darwin" else 1024
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale
    return None
