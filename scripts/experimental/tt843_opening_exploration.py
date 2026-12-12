"""Explore coherent joint variations on the three immediate misses using only binary credit."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import numpy as np
from scipy.stats import qmc
from . import tt842_full_opening as F
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json

M,T,A,S,O = F.M,F.T,F.M.A,F.M.S,F.M.O
ROOT = Path('artifacts/tt843_opening_exploration')
PLAN = ROOT/'protocol.json'


def patterns():
    # Two smooth modes per joint. Common proposals across all alerts.
    u = qmc.Sobol(10,scramble=True,seed=843).random_base2(5)*2.-1.
    phase = np.arange(20)
    b = np.exp(-.5*((phase[:,None]-[5.,13.])/3.5)**2)
    y = .19*(b@u.reshape(-1,2,5))
    return np.concatenate([np.zeros((1,20,5)),np.stack([y,-y],axis=1).reshape(-1,20,5)])


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    s = _read(F.ROOT/'summary.json')
    assert not s['advance']
    files = [Path(m.__file__) for m in (M,T,F,A,O,S)]
    files += [Path(__file__),F.ROOT/'summary.json',F.PLAN,M.PLAN]
    jobs = []
    for c in sum(_read(M.PLAN)['jobs'],[]):
        f = F.ROOT/f"lesson-{c['idx']:02}.json.gz"
        files += [f,Path(c['origin'])]
        assert _hash(f)==s['files'][c['idx']]
        jobs.append(dict(case=c,file=str(f)))
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        jobs=jobs,patterns=digest_json(patterns().tolist()),
        method='Historical TT841 openings. Center on actual TT806 and TT842 '
        'rate tapes at onset. On each of the three original misses, apply the '
        'same 32 signed pairs of smooth, two-phase variations in five active '
        'joints. Score through native award. The training search sees binary '
        'legal only. No native contact or flight data for choosing actions. '
        'Independently reissue every paid variation. Cross each first positive '
        'TT806 change to all other openings including four paid controls. '
        'These are probes about recorded strokes, never a deployment oracle.',
        gate='Seek a verified legal suffix for both teacher failures and '
        'report first reward index for each center. For shared motor credit '
        'require a single first positive change from an actual pupil failure '
        'to save at least one other and preserve all four wins. Otherwise '
        'do not fit a selector over this sample.'))


def job(p,record,centers,choices):
    c = record['case']
    r = _read(Path(record['file']))
    old = _read(Path(c['origin']))['points'][c['point']]
    assert c==r['case'] and r['onset']==c['cut']-6
    t = r['onset']
    a = S.M.WORLD[0][0]
    a.launch(old['shot'],card=old['card'])
    a.partner.reset(seed=old['card']['seed'])
    assert digest_json(old['actions'][:t])==r['prefix']
    for u in old['actions'][:t]:
        end,cap,_ = O.advance(a,u)
        assert not end and not cap
    assert a.joints.tolist()==r['history'][14]['q']
    state = O.save(a)
    bank = patterns()
    assert p['patterns']==digest_json(bank.tolist())
    results = {}
    for role in centers:
        src = old['actions'][t:t+20] if role=='arm' else r['tape']
        base = np.zeros((20,6))
        base[:len(src[:20])] = src[:20]
        assert np.max(abs(base))<=.8000001
        runs = []
        for idx in choices:
            u = base.copy()
            u[:,:5] = np.clip(u[:,:5]+bank[idx],-.8,.8)
            trial = O.branch(c,state,u)
            if idx==0:
                assert trial['legal']==(c['paid'] if role=='arm' else r['replay']['legal'])
            if trial['legal']:
                assert O.branch(c,state,u)==trial
            runs.append(dict(idx=idx,**trial))
        results[role] = dict(base=base.tolist(),runs=runs)
    return results


def path(i):
    return ROOT/f'probe-{i:02}.json.gz'


def first(z):
    return next((x['idx'] for x in z['runs'] if x['legal'] and x['idx']),None)


def run():
    p = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p['pins'].items())
    S.C.worker([2])
    S.M.WORLD[0][0].max_steps = 1000000
    rows = []
    choices = set()
    with patch.object(S.M.C.core,'draw',A.DRAW),S.C.NEAR.local.partner.enabled([]):
        for r in sorted(p['jobs'],key=lambda r:r['case']['paid']):
            c = r['case']
            f = path(c['idx'])
            use = sorted({0,*choices}) if c['paid'] else list(range(65))
            roles = ['arm'] if c['paid'] else ['arm','teacher']
            if not f.exists():
                start = process_time()
                out = job(p,r,roles,use)
                _write(f,dict(case=c,protocol=_hash(PLAN),results=out,cpu=process_time()-start))
            z = _read(f)
            assert z['protocol']==_hash(PLAN) and z['case']==c
            assert [v['idx'] for v in z['results']['arm']['runs']]==use
            win = first(z['results']['arm'])
            if not c['paid'] and win:
                choices.add(win)
            rows.append(dict(i=c['idx'],paid=c['paid'],digest=_hash(f),cpu=z['cpu'],
                arms={k:dict(first=first(v),legal=[t['idx'] for t in v['runs'] if t['legal']])
                      for k,v in z['results'].items()}))
            print(c['idx'],{k:(v['first'],len(v['legal'])) for k,v in rows[-1]['arms'].items()},flush=True)
    transfer = {str(idx):[r['i'] for r in rows if idx in r['arms']['arm']['legal']] for idx in sorted(choices)}
    ok = any(len(group)>=6 and all(not r['paid'] or r['i'] in group for r in rows) for group in transfer.values())
    print(transfer,ok)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),rows=rows,transfer=transfer,shared=ok,
        cpu=sum(r['cpu'] for r in rows)))


if __name__=='__main__':
    globals()[sys.argv[1]]()
