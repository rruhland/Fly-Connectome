"""CL1757. Optical estimates can keep changing after the last persistent update."""
from copy import deepcopy
from pathlib import Path

import numpy as np

from . import packet_revision as optical

ROOT = Path('artifacts/cl1757_prefix_calibration')
LOCK = '246f8e11ae4e167fd9105336c9850bc87fa8a351ba1b5456a37c407034267a45'


def describe(gain,n):
    return dict(n=n,numerator=gain.cross,denominator=gain.norm,estimate=gain.read())


def learn(gain,request):
    """Read only optical information already visible by the end of the attempt."""
    revision = request['revision']
    if 'later' not in revision:
        return 0
    delta = revision['weight']*np.array(revision['delta'])
    gain.update(delta,np.subtract(revision['later'],request['choice']['f']))
    return 1


def commit(start,n,requests):
    """Replay only the permitted part of the current game's optical statistics."""
    durable = deepcopy(start)
    for request in requests:
        n += learn(durable,request)
        if request['revision']['length']<=optical.K:
            break
    return durable,n


def retain(history,agent):
    """Transfer the whole additional judge and the protected ordinary calibration."""
    history.gain,history.n = commit(history.gain,history.n,agent.requests)
    history.model = agent.player.competition
