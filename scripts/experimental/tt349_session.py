"""Resolve the original-path recursion before the sealed TT349 physical branch."""
from pathlib import Path
from unittest.mock import patch

from . import tt349_forecast_factorization as f
from .tt4_transfer_trial import _hash, _read, _write


def run():
    f.head.check_worker(); f.seal()
    receipt=f.ROOT/'probe-session.json'
    original=f.donor.paths
    intact=f.earned_unchanged_suffix
    doc=dict(protocol_sha256=_hash(f.PLAN),factor_sha256=_hash(f.FACTORS),runtime_source_sha256=_hash(Path(__file__)),
             preserved_dispatch_sha256=_hash(Path(f.__file__)),
             scope='The first probe runner recursed through its monkeypatched base-path function before '
                   'branching or applying any alternative motor control. Use the original documented base '
                   'path to reissue the archived untouched suffix. Sealed motion, case, gate, and offline '
                   'factor results unchanged. No new native state in the learner.')
    if receipt.exists() and _read(receipt)!=doc:raise ValueError('Changed the scoped base-path correction')
    if not receipt.exists():_write(receipt,doc)
    def base_or_intact(v,w,kind,stride,limits):
        return (original if kind=='base' else intact)(v,w,kind,stride,limits)
    with patch.object(f,'earned_unchanged_suffix',base_or_intact):
        f.probe()


if __name__=='__main__':
    run()
