"""Compatibility shim for Transformers 5.6 and current SwanLab releases.

Transformers checks whether a run exists by expecting ``get_run()`` to return
``None``. SwanLab now raises ``RuntimeError`` for the same state. Normalize only
that no-active-run case; all other SwanLab errors keep their original behavior.
"""

try:
    import swanlab
except ImportError:
    pass
else:
    _original_get_run = swanlab.get_run

    def _get_run_or_none():
        if hasattr(swanlab, "has_run") and not swanlab.has_run():
            return None
        return _original_get_run()

    swanlab.get_run = _get_run_or_none
