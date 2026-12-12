"""Reissue early and late teaching choices in native physics on the ten TT719 opening misses."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import numpy as np
from . import tt720_opening_authority as U
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json

J,M = U.O,U.M
O,A,S,N = J.O,J.A,J.S,J.N
ROOT = Path('artifacts/tt721_opening_coach')
PLAN = ROOT/'protocol.json'
ROLES = ('drive','late','early','both','combined')


def choices(r):
    a = np.array(r['early_and_both'])
    grades = np.stack([r['late'],a[:,0],a[:,1]])
    assert grades.shape==(3,16,3)
    def best(z):
        k = int(np.lexsort((z[:,0],-z[:,1]))[0])
        return k
    ids = [best(z) for z in grades]
    joint = best(grades.reshape(-1,3))
    return ids,joint//16


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    p = U.check()
    src = U.ROOT/'summary.json'
    a = _read(src)
    assert a['summary']['early'] and a['summary']['joint'] and a['protocol']==_hash(U.PLAN)
    files = [Path(__file__),Path(U.__file__),Path(J.__file__),Path(O.__file__),Path(N.__file__),
             src,U.PLAN,J.PLAN,M.F.MODEL]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        cases=p['active'],roles=ROLES,
        method='Ten TT719 actual fixed drive opening faults. For each TT720 intervention timing '
        'select nominal legal first, then lowest cost. Combined uses the same rule across timings. '
        'Freeze all choices. Issue actual signed prefix, adjust TT553 archived preparation and/or '
        'TT655 drive, use measured native encoder feedback throughout the finish. Cache TT719 optics '
        'through +10. Replay every issued tape from first cue with independent body reset. No '
        'replacement, future ball information, live policy or fresh score claim.',
        gate='Confirm earlier authority if >=6/10 early and >=2 net ahead of late. Confirm '
        'joint teaching if combined >=7/10 and >=2 net ahead of late. Require all ten unchanged '
        'native labels and reissued events. Earlier timing changes the body, camera consistency '
        'remains to be tested separately in a direct controller.'))


def check():
    p = _read(PLAN)
    assert all(_hash(Path(k))==h for k,h in p['pins'].items())
    U.check()
    return p


def run_case(i,row,actor):
    a,(_,_,stride,lo,hi) = S.M.WORLD[0]
    _,pt = J.opening(i)
    v = _read(J.path(i))
    case,h,t = v['case'],v['history'],v['onset']
    assert not v['base']['legal'] and case['arrival']==row['arrival']
    a.launch(pt['shot'],card=pt['card'])
    a.partner.reset(seed=pt['card']['seed'])
    start = np.array(_read(S.C.NEAR.source.PLAN)['ready'])
    for u in pt['actions'][:t]:
        end,cap,_ = O.advance(a,u)
        assert not end and not cap
        start = np.clip(start+stride*u,lo,hi)
    assert a.joints.tolist()==h[14]['q'] and start.tolist()==h[14]['ref']
    state = O.save(a)
    k = M.D.E.T.J.key(h[24]['x'],h[24]['q'],h[24]['ref'],h[23]['q'])
    drive = actor.opt.predict(k[:6])[-50:].reshape(10,5)
    indices,combined = choices(row)
    outcomes = []
    for mode,j in enumerate([-1]+indices):
        O.load(a,state)
        ref = start.copy()
        shift = U.probes()[j] if mode else np.zeros((10,5))
        commands = np.array(pt['actions'][t:t+10])
        if mode in (2,3):
            commands[:,:5] = np.clip(commands[:,:5]+shift,-.8,.8)
        for u in commands:
            prev = a.joints.copy()
            end,cap,_ = O.advance(a,u)
            assert not end and not cap
            ref = np.clip(ref+stride*u,lo,hi)
        if mode<2:
            assert a.joints.tolist()==h[24]['q'] and ref.tolist()==h[24]['ref']
        handoff = [dict(q=prev.tolist()),dict(q=a.joints.tolist(),ref=ref.tolist())]
        chosen = drive+shift if mode in (1,3) else drive
        z = N.execute(case,O.save(a),handoff,chosen,actor,False)
        if mode==0:
            assert not z['legal'] and z['events']==v['base']['events'] and z['tape']==v['base']['tape']
        tape = np.concatenate([commands,np.array(z['tape'])])
        replay = O.branch(case,state,tape)
        assert (replay['legal'],replay['events'],replay['ticks'])==(z['legal'],z['events'],10+z['ticks'])
        outcomes.append(dict(z,approach=commands.tolist(),handoff=handoff,replayed=True))
    return dict(i=i,arrival=case['arrival'],indices=indices,combined=combined+1,results=outcomes,
                paid=[v['legal'] for v in outcomes]+[outcomes[1+combined]['legal']])


def path(i):
    return ROOT/f'opening-{i:02}.json.gz'


def run(part):
    p = check()
    S.C.worker([part])
    actor = M.F.Policy()
    rows = _read(U.ROOT/'summary.json')['rows']
    for i in p['cases'][part::4]:
        f = path(i)
        if f.exists():
            assert _read(f)['protocol']==_hash(PLAN)
            continue
        start = process_time()
        with patch.object(S.M.C.core,'draw',A.DRAW),S.C.NEAR.local.partner.enabled([]):
            z = run_case(i,rows[i],actor)
        _write(f,dict(z,cpu=process_time()-start,protocol=_hash(PLAN)))
        print(i,z['paid'],flush=True)


def report():
    p = check()
    rows = [_read(path(i)) for i in p['cases']]
    for i,r in zip(p['cases'],rows,strict=True):
        assert r['protocol']==_hash(PLAN) and r['i']==i
        assert all(v['replayed'] for v in r['results'])
        assert r['paid'][-1]==r['results'][r['combined']]['legal']
    y = np.array([r['paid'] for r in rows])
    assert len(y)==10 and not y[:,0].any()
    _,late,early,both,joint = totals = y.sum(0).tolist()
    stats = dict(totals=totals,early=early>=6 and early>=late+2,joint=joint>=7 and joint>=late+2,
                 union=int(y.any(1).sum()),cpu=sum(r['cpu'] for r in rows))
    print(stats)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),stats=stats,roles=ROLES,
            files={path(i).name:_hash(path(i)) for i in p['cases']}))


if __name__=='__main__':
    cmd = sys.argv[1]
    globals()[cmd]() if cmd in ('design','report') else run(int(cmd))
