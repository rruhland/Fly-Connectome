"""Separate dynamic timing limits from gaps in the stored movement set."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import tt970_pose_coach as P,tt980_fast_donors as F
from .tt4_transfer_trial import _read,_write,_hash

W,S,A,U = P.W,F.S,F.A,F.U
ROOT = Path('artifacts/tt981_fast_teacher')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = _read(F.PLAN)
    files = [Path(__file__),F.PLAN,F.ROOT/'summary.json',P.PLAN,Path(P.__file__),
        Path(P.U.__file__),Path(W.__file__)]
    p['pins'].update(_read(P.PLAN)['pins'])
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    p.update(seed=981121226,
        method='For each fast right arrival, construct TT40 teacher '
        'poses around the incoming ball trajectory once. Ask TT970 '
        'for a movement from the earliest stored public packet and '
        'from the actual TT954 optical trigger. Same teacher, same '
        'budget, same random seed. Replay every selected sequence of '
        'joint commands on the full native court. For diagnosis only. '
        'No physical features for the player, no discarding hard shots.',
        decision='For at least three repairs from the cue compare '
        'transfer of the resulting target schedules from public data. '
        'If only earlier works, study the earliest usable optical '
        'packet. Otherwise leave this group and seek a more general '
        'strategy. Include four winning controls to calibrate the teacher.')
    _write(PLAN,p)


def path(i):
    return ROOT/f'case-{i:02}.json'


def trial(a,work,ik,stride,b,seed):
    pt,c = A.episode(b['job']),b['c']
    k = c['k']
    w = pt['windows'][k]
    z = P.U.scout(a,work,stride,pt,k)
    a.launch(pt['shot'],card=pt['card'])
    a.partner.reset(seed=pt['card']['seed'])
    t = 0
    result = {}
    for mode,n in [('first',len(w['pre'])),('cue',c['lead'])]:
        while t<w['t']-n:
            end,cap,_ = A.O.advance(a,np.asarray(pt['actions'][t]))
            assert not end and not cap
            t += 1
        assert np.array_equal(a.joints,w['pre'][-n]['q'])
        poses = []
        for r in z['records']:
            ticks = np.abs(np.array(r['q'])-w['pre'][-n]['ref'][:5])/(.8*stride[:5])
            delta = r['time']-(t-z['start'])
            if delta>0 and ticks.max()<delta:
                poses.append(dict(r,time=delta,ticks=ticks.tolist(),ratio=float(ticks.max()/delta)))
        origin = A.O.save(a)
        v = P.search(a,ik,dict(records=poses),seed) if poses else dict(history=[])
        if 'tape' in v:
            arrival = A.J.K.B.W.A.receipts.arrival(pt['events'],pt['placements']['delivered'][k])
            v['confirm'] = A.O.branch(dict(leg=k,arrival=arrival),origin,np.array(v['tape']))
        result[mode] = dict(v,t=t,poses=len(poses))
    return result


def run(slot):
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    S.C.worker([slot])
    a,(_,_,stride,_,_) = S.M.WORLD[0]
    a.max_steps = 1000000
    ik = W.Faces(a)
    work = W.Workspace(a,np.array(_read(S.C.NEAR.source.PLAN)['ready']))
    for i,b in enumerate(p['jobs']):
        if i%3!=slot or path(i).exists():
            continue
        t = process_time()
        with U.Y.course(a),S.C.NEAR.local.partner.enabled([]):
            z = trial(a,work,ik,stride,b,p['seed']+i)
        _write(path(i),dict(protocol=_hash(PLAN),cpu=process_time()-t,rows=z))
        print(i,b['c']['paid'],[(v['poses'],v.get('confirm',{}).get('legal')) for v in z.values()],flush=True)


def report():
    files,cpu,rows = [],0.,[]
    for i,b in enumerate(_read(PLAN)['jobs']):
        z = _read(path(i))
        assert z['protocol']==_hash(PLAN)
        files.append(_hash(path(i)))
        cpu += z['cpu']
        rows.append([b['c']['paid']]+[z['rows'][mode].get('confirm',{}).get('legal',False)
                                     for mode in ('first','cue')])
    print(np.array(rows,int),cpu)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),files=files,cpu=cpu,rows=rows))


if __name__=='__main__':
    if sys.argv[1]=='run':
        run(int(sys.argv[2]))
    else:
        globals()[sys.argv[1]]()
