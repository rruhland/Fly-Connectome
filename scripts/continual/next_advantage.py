"""CL1816. Change pitch coordination on older films, leaving the camera inputs fixed."""
import json
from pathlib import Path
import sys

import numpy as np

from . import cycle_feedback_fit as fit, message_cross as cross
from .message_cross import base, study, player, motor, old, pair, src

ROOT = Path('artifacts/cl1816_next_advantage')


def offsets():
    coeff = np.random.default_rng(1816001).normal(size=(48,4,3))
    coeff /= np.arange(1,5)[None,:,None]
    curve = np.polynomial.legendre.legvander(np.linspace(-1.,1.,len(motor.KNOTS)),3)
    values = curve@coeff
    values *= 4./np.max(abs(values),axis=(1,2),keepdims=True)
    return np.concatenate([np.zeros_like(values[:1]),values,-values])


def apply(y,basis,curves):
    z = np.repeat(y[None],len(curves),axis=0)
    z[:,:,2::11] += basis@curves
    return z


def one(i,ref,constants,play,sim):
    r, = pair.read(study.path(i,'base'))
    state = old.audit.initial(r)['table']
    p = base.mechanics(i,r,constants)
    with base.config(i,'active',base.folder(i)):
        e = pair.example(base.study.slot(i),r,p,'active')
    x = pair.fit.baseline(e)
    law = np.asarray(json.loads(player.FIT.read_bytes())['w'])[None]
    y = player.fit.apply(e,x,player.fit.basis(e),player.fit.projection(e['frames']),law)[0]
    z = apply(y,motor.basis(e['frames']),offsets())
    u,q = play(p,e,z,np.repeat(state[None],len(z),axis=0),detail=True)
    fit.common.validate(e,u)
    np.testing.assert_array_equal(u[0],e['tape'])
    np.testing.assert_allclose(q[0,:,:3],[t['measured'][1:4] for t in r['trace'][16:]],atol=1.e-8,rtol=0)
    n,h = fit.common.grade(sim,e,u)
    np.testing.assert_array_equal(n[:,0],ref['phases'])
    np.testing.assert_array_equal(h[:,0],ref['high_phases'])
    outcomes = np.stack([sim(fit.fit.timing.desynchronize(p,k),u,e['setup']) for k in (0,-6,6)])
    gain,nominal = fit.reward(outcomes,e['deadline'])
    np.testing.assert_array_equal(nominal,n[6])
    if e['r']['start'] is None:
        # No active window. Keep the release with zero opportunity for any change.
        assert not (u!=u[:1]).any()
        assert not nominal.any()
        cost,actual,issued,tail = np.zeros((4,len(z)))
    else:
        cost,actual,issued,tail = fit.common.base.motion.motion(e,q[:,:,:3],u)
    value = gain-.42*(cost-cost[0])
    assert abs(value[0])<1.e-10
    changed = np.any(u!=u[:1],axis=(1,2))
    return dict(i=i,value=value,nominal=nominal,high=h[6],floor=n.min(0),strong=h.min(0),
                measured=actual,issued=issued,changed=changed,tail=tail,phases=n)


def generate(g):
    refs = base.ROOT/f'check-{g}.json.gz'
    data = pair.read(refs)
    assert src.pins(list(map(Path,data['pins'])))==data['pins']
    files = [ROOT/'PROTOCOL.md',refs,Path(__file__),Path(cross.__file__),*study.inputs(),
             *[Path(m.__file__) for m in (pair,fit,fit.common,fit.common.base.motion,old)]]
    constants = old.archive.sim.constants()
    with pair.runtime() as (play,sim):
        results = [one(r['i'],r['active'],constants,play,sim) for r in data['rows']]
    base.write(ROOT/f'scan-{g}.json.gz',dict(rows=results,pins=src.pins(files),cpu=pair.cpu()))


if __name__=='__main__':
    for k in map(int,sys.argv[1:]):
        generate(k)
