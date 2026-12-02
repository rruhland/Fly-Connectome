"""Resolve the existing centered ready callback without changing sealed TT326 bytes."""
from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

from . import tt326_supported_left_course as t
from .tt4_transfer_trial import _hash, _read, _write


def run(stage,role='trained'):
    p=t.checked(); path=t.ROOT/'session-receipt.json'
    fix=dict(plan=_hash(t.PLAN),original_code=_hash(Path(t.__file__)),scope='The initial calibration invocation hit an unresolved name '
        'for the unchanged stock ready-context helper before opening any physical arena. Bind the same already imported TT324 helper '
        'without changing the immutable protocol, targets, initial body or gating. The original attempt saved no outcome.',
        helper_module=t.old.centered.__module__,source_hash=_hash(Path(__file__)))
    if path.exists() and _read(path)!=fix:raise ValueError('Existing scoped compatibility changed')
    if not path.exists():_write(path,fix)
    with patch.object(t,'centered',t.old.centered,create=True):
        if stage=='calibration': t.test_cal()
        elif stage=='held': t.held()
        else:t.course(stage,role)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__); p.add_argument('stage',choices=('calibration','held','live','right','left','ordinary','mixed'))
    p.add_argument('role',choices=('trained','entry','whole'),default='trained',nargs='?');a=p.parse_args();run(a.stage,a.role)
