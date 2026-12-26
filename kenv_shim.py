"""kenv_shim - keeps `kenv` lines in your code harmless outside a kenv session (CI, GitHub, a teammate's laptop).

    from kenv_shim import kenv

    kenv.time_start()
    model.fit(X, y)
    kenv.time_end()
    kenv.time_output()              # inside a session: prints the change in time, RAM, VRAM, disk, CPU
    kenv.cli("kenv v2 -r champ")    # inside a session: runs the command; elsewhere: does nothing

Inside a kenv session this is the real kernel-side module. Anywhere else every call does nothing and returns None
(so kenv.time_output() is None there), and `with kenv.timed():` just runs its body. The kenv lines stay visible
in your code; that is the trade for never breaking a run that has no kenv. `kenv init` puts this file in your
project root; copy it next to any other code you want to protect.
"""
import os
from contextlib import nullcontext


def _real():
    try:
        import kenv as m
    except ImportError:
        m = None
    if m is not None and getattr(m, "__kenv_kernel__", False):
        return m
    pkg = os.environ.get("KENV_PKG")  # set on kenv kernels; guards against another module named kenv shadowing it
    path = os.path.join(pkg, "kenv.py") if pkg else ""
    if path and os.path.isfile(path):
        import importlib.util
        spec = importlib.util.spec_from_file_location("kenv_kernel", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    return None


class _NoOp(object):
    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        return lambda *a, **k: None

    def timed(self, *a, **k):
        return nullcontext()

    def __repr__(self):
        return "<kenv: not inside a kenv session - calls do nothing>"


kenv = _real() or _NoOp()
