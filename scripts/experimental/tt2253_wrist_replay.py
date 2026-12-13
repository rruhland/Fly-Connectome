"""Compare the recorded assembly to the same initial posture once per arena."""
import sys

if __name__=='__main__':
    sys.setrecursionlimit(5000)

from . import tt2251_wrist_streaks as study
from .tt4_transfer_trial import _hash, _read, _write


def verify(slot):
    G = study.G
    study.checked()
    with G.rig.setup(slot,'common134') as (env,_):
        env[0].max_steps = 1000000
        limits = [v.tolist() for v in env[5]]
        hardware = G.rig.hardware(env[0])
        for i in range(slot,G.N,4):
            game = _read(study.path(i))
            assert game['protocol']==_hash(study.PLAN)
            assert game['hardware']==hardware
            actor = study.pilot.player()
            actor.restore(study.start(i))
            records = []
            for point in game['points']:
                rec = study.W.replay(env,study.pilot.FIT,point)
                study.W.reconstruct(actor,rec,point,limits)
                records.append(rec)
            assert game['end']==actor.checkpoint()
            replay = dict(source=_hash(study.path(i)),limits=limits,records=records)
            if study.evidence(i).exists():
                assert replay==_read(study.evidence(i))
            else:
                _write(study.evidence(i),replay)
            print(i,G.rig.cpu(),flush=True)


if __name__=='__main__':
    verify(int(sys.argv[1]))
