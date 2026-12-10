"""Seal final outcomes before native; record the unqualified auxiliary honestly.

This separate helper preserves the bytes of the shared native runner already
used for the original stock baseline. It uses TT579's FIT interface and does
not admit its non-improving auxiliary policy to the native exam.
"""
from pathlib import Path

from . import tt573_whole_games as W,tt579_effect_servo as effect
from .tt4_transfer_trial import _read,_write,_hash


def main():
    W.check();p=W.C.check();m=_read(W.fit.MODEL)
    for f,h in m['pins'].items():
        if _hash(Path(f))!=h:raise ValueError(f'Changed final factual training data:{f}')
    blocked={v['id']for v in p['permanently_held']}|set(p['deck']['continuation_ids'])
    blocked.update(v['id']for v in p['deck']['assessment'])
    if blocked&set(m['training_releases']):raise ValueError('Prior held or reserved exam entered fit')
    z=dict(protocol=_hash(W.PLAN),practice=_hash(W.C.PLAN),models={
        'outcome':dict(file=str(W.fit.MODEL),sha256=_hash(W.fit.MODEL),source=str(Path(W.law.__file__)),source_sha256=_hash(Path(W.law.__file__))),
        'effect':dict(file=str(effect.FIT),sha256=_hash(effect.FIT),source=str(Path(effect.__file__)),source_sha256=_hash(Path(effect.__file__)))},
        native_admitted=['outcome'],auxiliary_not_admitted=dict(role='effect',
            reason='Final64root preflight tied zero with no acquired choices; flight residual prediction '
                   'did not materially beat nochange. Root approved withholding its native role before '
                   'any candidate exam. This is an unqualified auxiliary, not an unplayed zero score.'),
        sealer=dict(file=str(Path(__file__)),sha256=_hash(Path(__file__))))
    if W.ENDPOINTS.exists():
        if _read(W.ENDPOINTS)!=z:raise ValueError('Frozen final endpoint changed')
    else:_write(W.ENDPOINTS,z)
    print('TT573 frozen primary endpoint',_hash(W.ENDPOINTS),m['training_roots'],len(m['facts']),flush=True)


if __name__=='__main__':main()
