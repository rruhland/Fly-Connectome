"""CL1645. Check the common preparation and grade the paired counterfactuals."""
import json
from pathlib import Path

import numpy as np

from . import award_pan as pan, award_pan_capture as capture
from .award_pan_capture import ROOT, cpu, digest, history, pins

MODES = ('original','fitted','gated')
TRIALS = ROOT/'trials.json.gz'


def motion(u,q):
    m = history.motion(u,q)
    # As in CL1623 a turn requires consecutive increments in opposite directions.
    # Also count successive turns no more than three 60 Hz reads apart.
    for k,x in [('command',u),('encoder',np.diff(q,axis=0))]:
        n = 0
        for v in x.T:
            turns = np.flatnonzero((v[1:]*v[:-1]<0)&(abs(v[1:])>.001)&(abs(v[:-1])>.001))
            n += int((np.diff(turns)<=3).sum())
        m[k+'_rapid'] = n
    return {k:float(np.sum(x)) for k,x in m.items() if k!='peak_speed'}


def outcome(r,before,old,record,limits,n,k):
    legal = [x['legal'][k] for x in r['tests']]
    hit = [x['hit'][k] for x in r['tests']]
    assert all(not a or b for a,b in zip(legal,hit,strict=True))
    nominal = r['tests'][0]
    departure = nominal['exit'][k]
    code = old['codes'][old['best']-1] if k else old['prior_code']
    at = round(code[10]+60*old['f'][2])
    error = None
    if at<len(r['q'][k]):
        error = r['q'][k][at][0]-(code[0]+old['ref'][0])
    start,cue = pan.window(record)
    u = np.array(record['actions'][start-1:cue])[:,:5].copy()
    u[1:pan.WIDTH+1] = pan.pulse(r['offset'],limits)
    q = np.vstack((record['obs'][start-1][2],before,r['q'][k][:n]))
    u = np.vstack((u,r['rates'][k][:n]))
    assert u.shape==q.shape and abs(u).max()<=.8
    return dict(legal=legal,hit=hit,stable=all(legal),pan_error=error,at=at,
                radius_mm=1000*departure[8] if departure[1]==1 else None,
                velocity=departure[2:5] if departure[1]==1 else None,
                movement=motion(u,q))


def detail(trials,records,source,cuts):
    assert len(trials)==len(records)*len(pan.OFFSETS)==36
    limits = np.array(source['limits'])
    branches = []
    for i,(record,old) in enumerate(zip(records,source['rows'],strict=True)):
        start,cue = pan.window(record)
        slices = trials[i*3:i*3+3]
        n = min(len(q) for r in slices for q in r['q'])
        assert n>4
        key = dict(id=old['id'],shift=old['offset'],start=start,cue=cue,common=n,
                   gate=old['radius']>pan.meeting.THRESHOLD)
        arms = []
        for j,(r,d) in enumerate(zip(slices,pan.OFFSETS,strict=True)):
            index = i*3+j
            assert r['offset']==cuts['offset'][index]==d
            assert all(r[k]==key[k] for k in ('id','shift','start','cue'))
            assert r['id']==cuts['id'][index] and r['shift']==cuts['shift'][index]
            assert [v['height'] for v in r['tests']]==[0.,-.001,.001]
            ref = cuts['ref'][index,:5]
            np.testing.assert_allclose(ref,np.array(old['ref'])+[d,0,0,0,0],rtol=0,atol=1.e-10)
            np.testing.assert_array_equal(r['rates'],pan.endings(old,np.array(old['ref'])+[d,0.,0.,0.,0.],limits))
            before = cuts['before'][index,:cue-start]
            np.testing.assert_array_equal(before[-1],cuts['prev'][index,:5])
            if i%2:
                other = index-3
                assert cuts['start'][other]==start and cuts['id'][other]==key['id']
                np.testing.assert_array_equal(before[:pan.WIDTH],cuts['before'][other,:pan.WIDTH])
                np.testing.assert_array_equal(cuts['ref'][other,:5],ref)
            arm = dict(offset=d,pan_at_cue=float(cuts['q'][index,0]))
            for k,name in enumerate(MODES[:2]):
                np.testing.assert_array_equal(r['q'][k][0],cuts['q'][index,:5])
                arm[name] = outcome(r,before,old,record,limits,n,k)
                if not d:
                    b = old['best'] if k else 0
                    np.testing.assert_array_equal(r['rates'][k],old['rates'][b])
                    np.testing.assert_array_equal(r['q'][k],old['q'][b])
                    assert arm[name]['legal']==[h[b] for h in old['wins']]
                    assert arm[name]['hit']==[h[b] for h in old['hits']]
            arms.append(arm)
        branches.append(dict(key,arms=arms))
    return branches


def arm(r,j,name):
    if name=='gated':
        name = 'fitted' if r['gate'] else 'original'
    return r['arms'][j][name]


def score(branches,j,name):
    old = [arm(r,0,'original') for r in branches]
    new = [arm(r,j,name) for r in branches]
    def differences(target):
        return [[r['id'],r['shift']] for r,a,b in zip(branches,old,new,strict=True)
                if b['legal'][0]==target and a['legal'][0]!=target]
    return dict(offset=pan.OFFSETS[j],ending=name,
        legal=np.sum([r['legal'] for r in new],axis=0).tolist(),
        hit=np.sum([r['hit'] for r in new],axis=0).tolist(),
        stable=sum(r['stable'] for r in new),rescues=differences(True),losses=differences(False),
        motion={k:float(np.mean([r['movement'][k] for r in new])) for k in new[0]['movement']})


def headroom(branches):
    pairs = []
    robust = {d:[] for d in pan.OFFSETS[1:]}
    for a,b in zip(branches[::2],branches[1::2],strict=True):
        assert a['id']==b['id'] and a['shift']==0 and b['shift']==6
        assert not arm(a,0,'original')['hit'][0]
        protected = arm(b,0,'original')['stable']
        assert arm(b,0,'original')['hit'][0] and protected==arm(b,0,'original')['legal'][0]
        choices = []
        for j,d in enumerate(pan.OFFSETS):
            def wins(r,key):
                return [m for m in MODES[:2] if arm(r,j,m)[key][0]]
            def stable(r):
                return [m for m in MODES[:2] if arm(r,j,m)['stable']]
            saves = [m for m in stable(a) if not arm(a,0,m)['stable']]
            if protected and d and saves and stable(b):
                robust[d].append(a['id'])
            choices.append(dict(offset=d,touch=wins(a,'hit'),win=wins(a,'legal'),stable=stable(a),
                                sibling_win=wins(b,'legal'),sibling_stable=stable(b)))
        pairs.append(dict(id=a['id'],protected=protected,choices=choices))
    all_ids = sorted(set().union(*robust.values()))
    return dict(pairs=pairs,robust=[dict(offset=d,ids=ids) for d,ids in robust.items()],
                union=all_ids,advance=len(all_ids)>=2 and max(map(len,robust.values()))<len(all_ids))


def summarize(branches):
    return dict(grades=3*2*len(pan.OFFSETS)*len(branches),
                scores=[score(branches,j,k) for j in range(len(pan.OFFSETS)) for k in MODES],
                opportunity=headroom(branches),branches=branches)


def main():
    trials = history.load(TRIALS)
    assert all(digest(k)==v for k,v in trials['pins'].items())
    records,source = capture.archives()
    with np.load(ROOT/'cuts.npz') as cuts:
        branches = detail(trials['rows'],records,source,cuts)
    report = summarize(branches)
    report['pins'] = pins({TRIALS,Path(__file__),Path(history.__file__),Path(capture.__file__)})
    report['cpu'] = dict(capture=json.loads((ROOT/'capture.json').read_bytes())['cpu'],
                         native=trials['cpu'],score=cpu())
    with (ROOT/'results.json').open('x') as dest:
        json.dump(report,dest,indent=2,allow_nan=False)
        dest.write('\n')
    for x in report['scores']:
        print(x['offset'],x['ending'],x['hit'],x['legal'],x['stable'],x['rescues'],x['losses'])
    print(report['opportunity']['robust'],report['cpu'])


if __name__=='__main__':
    main()
