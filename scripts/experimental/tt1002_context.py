"""Isolate partner context per independent launch for TT524 snapshots."""
from contextlib import contextmanager, ExitStack
from pathlib import Path
from unittest.mock import patch

from . import tt1002_native_exit as R
from .tt4_transfer_trial import _read, _write, _hash


@contextmanager
def isolated(_):
    a = R.S.M.WORLD[0][0]
    original = a.launch
    with ExitStack() as stack:
        def launch(*args, **kwargs):
            stack.close()
            stack.enter_context(enabled([]))
            return original(*args, **kwargs)
        with patch.object(a,'launch',launch):
            yield


enabled = R.S.C.NEAR.local.partner.enabled
if __name__ == '__main__':
    f = R.ROOT/'context.json'
    if not f.exists():
        done = [i for i in range(24) if R.path(i).exists()]
        _write(f,dict(protocol=_hash(R.PLAN),runner=_hash(Path(__file__)),done=done,
            reason='TT524 requires one opponent context per native launch. The original '
                   'runner stopped during game 4 with a previous-launch entry present. '
                   'Restart the original partner context per point, preserving all '
                   'completed games and unchanged controller, awards and replay checks.'))
    assert _read(f)['runner']==_hash(Path(__file__))
    with patch.object(R.S.C.NEAR.local.partner,'enabled',isolated):
        R.run()
