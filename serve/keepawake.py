"""Opt-in "prevent_sleep" (#1727): while at least one request is running or queued, the PC is kept awake.

Windows only.  SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED) keeps the system from idling into sleep
(not the display: no ES_DISPLAY_REQUIRED); ES_CONTINUOUS alone puts the normal behaviour back.  The state belongs
to the thread that set it, so one daemon thread sets and clears it; it is cleared when idle and on exit.
Elsewhere this does nothing.
"""
from __future__ import annotations

import atexit
import sys
import threading

ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001


def _windows_call():
    import ctypes
    fn = ctypes.windll.kernel32.SetThreadExecutionState
    fn.argtypes = [ctypes.c_uint32]
    fn.restype = ctypes.c_uint32
    return fn


class KeepAwake:
    def __init__(self, call=None):
        self._call = call
        self._count = 0
        self._cond = threading.Condition()
        self._closed = False
        self._thread = None
        self._pending = []      # state changes in order, so a hold shorter than a thread slice is not lost

    @classmethod
    def create(cls, enabled: bool, say=print):
        """None when off.  On a system without SetThreadExecutionState: one line, and None."""
        if not enabled:
            return None
        if not sys.platform.startswith("win"):
            say('[strata] "prevent_sleep" is for Windows only: ignored here', flush=True)
            return None
        try:
            ka = cls(_windows_call())
        except (ImportError, AttributeError, OSError) as e:
            say(f'[strata] "prevent_sleep" could not be set up: {e}', flush=True)
            return None
        atexit.register(ka.close)
        say('[strata] prevent_sleep: Windows stays awake while a request is running or queued', flush=True)
        return ka

    def _loop(self):
        while True:
            with self._cond:
                while not self._pending and not self._closed:
                    self._cond.wait()
                if not self._pending:
                    break
                state = self._pending.pop(0)
            try:
                self._call(state)
            except Exception:         # noqa: BLE001  never fail a request over this
                pass

    def _start(self):
        if self._thread is None:
            self._thread = threading.Thread(target=self._loop, daemon=True, name="keep-awake")
            self._thread.start()

    def acquire(self):
        with self._cond:
            if self._closed:
                return
            if self._count == 0:      # the first concurrent request starts a hold; the others share it
                self._pending.append(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
            self._count += 1
            self._start()
            self._cond.notify_all()

    def release(self):
        with self._cond:
            if self._count == 0:
                return
            self._count -= 1
            if self._count == 0:
                self._pending.append(ES_CONTINUOUS)
            self._cond.notify_all()

    def close(self):
        with self._cond:
            if self._count > 0 or (self._pending and self._pending[-1] != ES_CONTINUOUS):
                self._pending.append(ES_CONTINUOUS)
            self._count = 0
            self._closed = True
            self._cond.notify_all()
        t = self._thread
        if t is not None and t is not threading.current_thread():
            t.join(timeout=2)
