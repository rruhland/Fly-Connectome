"""CL1762. Carry a public estimate of camera pace into actual rates."""
import json
import gzip
from pathlib import Path

import numpy as np

from . import exposure_pace as clock
from .strike_revision import base, study
from .exposure_pace import common

ROOT = Path('artifacts/cl1762_pace_action')
TABLE = clock.ROOT/'results.json.gz'
TIMES = ('original','learn','fixed','reverse')
ACTORS = ('ready','carry','ready_held','carry_held')


def motor(e, w, shifts):
    x = np.repeat(base.fit.baseline(e)[None],len(shifts),axis=0)
    if e['cut'] == e['stop']:
        assert not np.any(shifts)
        return x
    start = e['cut']-e['r']['start']
    ratio = e['ratio']
    fit = base.fit.prior
    late = fit.repertoire()[1][95 if ratio>.71 else 0]
    h = np.asarray([f['choice']['originalH'] for f in e['frames'][start:]])
    speed = e['speed']
    for i,dt in enumerate(shifts):
        if not dt:
            continue
        age = h+dt*30
        weight = np.exp(-.5*((np.clip(age[:,None],-25.,11.)-base.run.fit.CENTERS)/1.55)**2)
        weight /= weight.sum(axis=1,keepdims=True)
        a = weight@w.reshape(len(base.run.fit.CENTERS),8)
        raw = (a[:,:1]+a[:,1:2]*np.clip((speed-2.1)/.35,-1.5,1.5)
               +a[:,3:4]*np.clip((ratio-.65)/.15,-1.5,1.5)
               +a[:,4:5]*e['origin']/14.+a[:,5:6]*[-1.,0.,1.]
               +a[:,6:7]*[1.,0.,1.]+a[:,7:8]*float(ratio!=.55))
        extra = fit.basis(age,fit.LATE)@late
        x[i,start:,2::11] = raw + extra[:,None]
        x[i,start:,3::11] = a[:,2:3]
    # Preserve braking, limits, phase branch and commitments.
    np.testing.assert_array_equal(x[:,:start], np.broadcast_to(x[0,:start],x[:,:start].shape))
    return x


def run(play, sim, e, w, tape, read, matched, bank):
    info = tape['info']
    shifts = [0.]*len(TIMES)
    if info is not None:
        assert info['matched'] and info['i'] == e['cut']+16
        shifts = [info['dt'][clock.MODES.index(mode)] for mode in TIMES]
    x = motor(e, w, shifts)
    outputs = []
    count = len(TIMES)
    p, = e['p']
    for role in ACTORS:
        m = bank[role]
        if role.startswith('ready'):
            m[:] = base.run.start(1)
            m[:,:24] = read['initial'][0]
        u, q = play(p, e, x, m, learning='snapshot' if role.endswith('_held') else 'carry')
        if role.startswith('ready') or not read['offer']:
            for i in range(1,count):
                np.testing.assert_array_equal(u[i,:e['cut']], u[0,:e['cut']])
        outputs.append((u, q))
    u,q = (np.concatenate(part) for part in zip(*outputs,strict=True))
    common.validate(e,u)
    np.testing.assert_array_equal(u[0,:,1:4], matched['active']['pitch'][0])
    np.testing.assert_array_equal(u[count], e['tape'])
    np.testing.assert_array_equal(u[2*count,:,1:4], matched['fixed']['pitch'][0])
    n, high = common.grade(sim,e,u)
    for j, k in ((0,'active'), (2*count,'fixed')):
        for values, key in ((n,'phases'),(high,'high_phases')):
            np.testing.assert_array_equal(values[:,j],np.asarray(matched[k][key])[:,0])
    k = e['r']['start']
    if k is None:
        turns,issued,tail = [np.zeros(len(u),int)]*3
    else:
        turns,issued,tail = base.motion.motion(e,q,u)[1:]
    first = [next((j-e['cut'] for j,a in enumerate(t) if not np.array_equal(a,u[i-i%count,j])),None)
             for i,t in enumerate(u)]
    return dict(seed=read['seed'],panel=read['panel'],offer=read['offer'],first=first,
                pitch=u[:,:,1:4].astype(int), hits=n[6], high=high[6], phases=n,
                high_phases=high, floor=n.min(0), strong=high.min(0),
                turns=turns, issued=issued, tail=tail)


def summary(rows):
    data = {}
    for j,key in enumerate(ACTORS):
        a = np.array([r['hits'] for r in rows])[:,4*j:4*j+4]
        d = a-a[:,:1]
        data[key] = dict(n=len(rows), opening=(a>0).sum(0),
                         gains=d.clip(min=0).sum(0), losses=(-d).clip(min=0).sum(0),
                         lost=((a==0)&(a[:,:1]>0)).sum(0),
                         peak=np.max([r['tail'][4*j:4*j+4] for r in rows],0),
                         **{k:np.sum([r[k][4*j:4*j+4] for r in rows],0)
                         for k in ('hits','high','floor','strong','turns','issued')})
    return data


def main():
    files = [*common.inputs(), Path(__file__), ROOT/'PROTOCOL.md', TABLE, Path(clock.__file__),
             Path(base.fit.prior.__file__), clock.OPTICS]
    readings = json.loads(gzip.decompress(TABLE.read_bytes()))
    assert base.src.pins(list(map(Path,readings['pins']))) == readings['pins']
    w = np.array(json.loads(base.run.BASE.read_bytes())['models']['free']['w'])
    rows = []
    with base.fit.runtime() as (play,sim):
        for (e,read,old),cue in zip(common.episodes(files),readings['rows'],strict=True):
            if not read['offer']:
                bank = {a:base.run.start(len(TIMES)) for a in ACTORS}
            assert read['seed'] == cue['seed']
            rows.append(run(play, sim, e, w, cue, read, old, bank))
    stats = {name:summary(part) for name,part in [('all',rows), ('recent',rows[72:]),
             ('new',rows[120:]), ('first',[r for r in rows if not r['offer']])]}
    common.write(ROOT,dict(rows=rows,stats=stats,times=TIMES,actors=ACTORS), files)


if __name__ == '__main__':
    main()
