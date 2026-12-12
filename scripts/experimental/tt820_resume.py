"""Resume the TT820 assignment with a fresh physical helper context per launch."""
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

from . import tt820_mixed_coach as J
from .tt4_transfer_trial import _read,_write,_hash


def run():
    note = J.ROOT/'resume.json'
    pins = [Path(__file__),J.PLAN,J.path(0)]
    expected = dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in pins},
        reason='First lesson saved. On next launch the native snapshot check rejected '
        'the prior launch in TT478 helper context. Enter a fresh TT478 context per '
        'physical point, keeping the original check, assignments and scoring.')
    if not note.exists():
        _write(note,expected)
    assert _read(note)==expected
    partner = J.T.S.C.NEAR.local.partner
    enabled,play = partner.enabled,J.T.play
    def single(r):
        with enabled([]):
            return play(r)
    with patch.object(partner,'enabled',lambda log:nullcontext()),patch.object(J.T,'play',single):
        J.run()


if __name__=='__main__':
    run()
