"""CL1609. Predict a first-inward approach and start a subset of its joints."""
from pathlib import Path

import numpy as np

from . import joint_pace as pace, rim_target as target

ROOT = Path('artifacts/cl1609_split_pace')
LOCK = '64ce07838c27552299f070fcefe50621df919b4188d3a662484a51a2d828a260'
ROLES = ('original','wait','full','lateral','pitch','fast','scrambled')
LATERAL = np.array([1.,0.,0.,0.,1.])


def practice(bank,games):
    memory = []
    ids = set()
    for game in games:
        p, = game['points']
        ids.add(p['card']['id'])
        obs = p['obs']
        for previous,r in zip(game['requests'],game['requests'][1:]):
            cue = r['tick']
            credit = next(j for j in range(previous['tick']+1,cue+1) if obs[j][0])
            at,key = pace.vision.read(((obs[j][1],j==cue) for j in range(credit,cue+1)),0)
            if key is None:
                continue
            f = np.array(r['choice']['f'])
            code = target.baseline(bank,f)
            memory.append((key,pace.approach(code,60.*f[2],cue-credit-at)))
    return memory,ids


def intent(history,x,role):
    if role not in ROLES:
        raise ValueError(role)
    if role in ('original','wait'):
        return np.zeros(5)
    rate = pace.vision.predict(history,x/pace.vision.SCALE,role=='scrambled')
    if role=='lateral':
        return rate*LATERAL
    if role=='pitch':
        return rate*(1.-LATERAL)
    return 1.5*rate if role=='fast' else rate


def finish(bank,f,start,reference,velocity,limits,revision,role):
    # The revision is used only for commands from tick four onward.
    if role=='original':
        from .stroke_attribution import replay
        return replay(bank,f,start,limits,revision)
    return pace.direct(bank,f,start,reference,velocity,limits,revision)


def commands(bank,f,start,limits,revision,lead,rate,role):
    # Lead sets when the cue interrupts this prefix. Commands before it
    # depend on the elapsed count alone, including the very first command.
    before,ref,velocity = pace.begin(rate,lead,start,limits)
    after = finish(bank,f,start,ref,velocity,limits,revision,role)
    return np.vstack([before,after])
