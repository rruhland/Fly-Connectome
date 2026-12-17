"""CL417. Separate synthetic interface identification from native legal returns."""
from pathlib import Path
import numpy as np
from . import joint_play_trials as trial,motion_span_score as audit
from .joint_play_trials import ROOT,policy,table,skill,job,old,digest,_read,_write
from .joint_play import ROLES


def stats(rows):
    legal = np.array([[bool(v['side']) for v in r['outcomes']] for r in rows])
    stable = np.array([[v['stable'] for v in r['outcomes']] for r in rows])
    hit = np.array([[v['hit'] for v in r['outcomes']] for r in rows])
    assert not (stable&~legal).any() and not (legal&~hit).any()
    change = np.stack([audit.movement(r) for r in rows])
    def ids(mask):
        return [[r['id'],r['leg']] for r,k in zip(rows,mask,strict=True) if k]
    result = {}
    for i,k in enumerate(ROLES):
        j = 0 if i<6 else 6
        result[k] = dict(n=len(rows),legal=int(legal[:,i].sum()),stable=int(stable[:,i].sum()),hit=int(hit[:,i].sum()),
            saves=ids(legal[:,i]&~legal[:,j]),lost=ids(~legal[:,i]&legal[:,j]),
            rescues=ids(stable[:,i]&~legal[:,j]&(change[:,i]>=.01)) if i<6 else [])
        if i<6:
            result[k]['peak'] = float(np.median(change[:,i]))
    return result


def assess(groups):
    def gain(g,k,b,m):
        return groups[g][k][m]-groups[g][b][m]
    support = all(gain(g,'supplied','none',m)>=4 for g in ('a','b') for m in ('legal','stable'))
    learned = (support and all(gain(str(i),'learn','none','legal')>0 for i in range(4)) and
        all(gain('all','learn',k,m)>0 for k in ('scalar','shuffle') for m in ('legal','stable')) and
        len(groups['all']['learn']['rescues'])>=3 and gain('all','ordinary_learn','ordinary','legal')>=-2)
    return dict(support=support,learned=learned)


def report():
    from scripts.experimental import tt1065_rotary_transfer as body
    files = {Path(__file__),Path(trial.__file__),Path(audit.__file__)}
    player = table.Player(body.Arm(),'cold',table.skill.Policy(job.motor.Motor(False).limits[0]))
    limits = player.bank.limits
    cells,practice = [],[]
    for slot in range(4):
        path = ROOT/f'case-{slot}.json.gz'
        files.add(path)
        d = _read(path)
        assert all(digest(k)==v for k,v in d['pins'].items())
        e = d['practice']
        (uid,s,h,sign),samples = old.inputs(slot,files)
        radius = trial.PROFILES[slot%2]
        np.testing.assert_array_equal(radius,d['radius'])
        assert uid==e['id']
        u,y = trial.lesson(player,h,sign,radius)
        np.testing.assert_array_equal(u,e['issued'])
        np.testing.assert_array_equal(y,e['delivered'])
        estimates = trial.learn(player,h,u,e['encoders'])
        np.testing.assert_array_equal(estimates,e['estimates'])
        counts = np.rint(np.stack(estimates)/skill.PERIOD).astype(int)
        practice.append(dict(id=uid,fit_ns=e['fit_ns'],cpu=d['cpu'],counts=counts.tolist(),
            actual=np.rint(radius/skill.PERIOD).astype(int).tolist(),
            branches=e['branches']+sum(r['branches'] for r in d['rows'])))
        for r,(i,j,uid,s,h,sign) in zip(d['rows'],samples,strict=True):
            assert (r['i'],r['leg'],r['id'])==(i,j,uid)
            sent,out = trial.actions(player,h,sign,radius,estimates)
            for actions,key in ((sent,'issued'),(out,'delivered')):
                np.testing.assert_array_equal(actions,r[key])
                assert abs(actions).max()<=.8
                targets = np.asarray(h['ref'])+np.cumsum(actions*limits[0,:5],axis=1)
                assert (targets>=limits[1,:5]-1e-12).all() and (targets<=limits[2,:5]+1e-12).all()
                if key=='issued':
                    assert abs(skill.sensor.encoder(targets)-targets).max()<1e-12
        cells.append(d['rows'])
    rows = sum(cells,[])
    assert len({v['id'] for v in practice})==4 and len(rows)==136
    assert {v['id'] for v in practice}.isdisjoint(r['id'] for r in rows)
    groups = {str(i):stats(c) for i,c in enumerate(cells)}
    groups.update(all=stats(rows),a=stats(cells[0]+cells[1]),b=stats(cells[2]+cells[3]),
                  first=stats([r for r in rows if r['leg']==0]),later=stats([r for r in rows if r['leg']]))
    return dict(practice=practice,groups=groups,decision=assess(groups),
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print(ROLES)
    for k,v in d['groups'].items():
        print(k,[(x['legal'],x['stable'],len(x['rescues'])) for x in v.values()])
    print(d['decision'])
    for p in d['practice']:
        print(p)
