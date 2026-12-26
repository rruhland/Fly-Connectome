"""CL1571. Validate full gameplay and independently attribute changed commands."""
from pathlib import Path
from time import process_time

import numpy as np

from . import packet_gate_games as study, crossing_games_score as history
from .packet_gate_games import ROOT,DECK,ROLES,digest,fresh,gate

revision = history.revision
revise = fresh.job.revise


def checked(files):
    from scripts.experimental import tt1188_switch_witness as witness
    paths = (DECK,ROOT/'sources.json.gz')
    files.update((Path(witness.__file__),*paths))
    allocation,sources = map(fresh._read,paths)
    for pins in (allocation['pins'],sources):
        assert all(digest(p)==h for p,h in pins.items())
    cards = allocation['deck']['assessment']
    assert len(cards)==study.assignment.N
    result = []
    for i,role in enumerate(ROLES):
        inputs = (ROOT/role/f'live-{i}.json.gz',ROOT/role/f'replay-{i}.json')
        files.update(inputs)
        live,proof = map(fresh._read,inputs)
        assert all(digest(p)==h for d in (live,proof) for p,h in d['pins'].items())
        assert live['role']==role
        for card,g,records in zip(cards,live['games'],proof['proofs'],strict=True):
            assert card==g['points'][0]['card'] and g['complete']
            assert g['points'][-1]['reason']=='arm_fault' and len(g['requests'])==g['returns']+1
            for p,record in zip(g['points'],records,strict=True):
                assert witness.digest_json(p['events'])==record['events']
                assert witness.digest_json(p['placements'])==record['placements']
                assert p['closing_count']==record['count']['closing']
            assert g['returns']==g['points'][-1]['closing_count']
        result.append(live['games'])
    return result


def approaches(series,train,model):
    """Rebuild original and raw motions from the choice, then verify issued rates."""
    records = {}
    for i,g in enumerate(series):
        obs = [o for p in g['points'] for o in p['obs']]
        actions = np.asarray([u for p in g['points'] for u in p['actions']])
        times = [t for p in g['points'] for t in p['times']]
        for j,r in enumerate(g['requests']):
            v = r['revision']
            if v['length']>4:
                assert 'check' not in v
                continue
            t = r['tick']
            at = t+gate.cal.K
            sample = gate.cal.replacement(obs[at][1])
            f = np.asarray(r['choice']['f'])
            key = np.r_[f,r['choice']['key']]
            initial = revise.motor.recall(*train,key,'small')
            baseline = revise.revise(train,key,initial,v['delta'],v['weight']*v['gain'])
            selected = False
            issued = baseline
            d = None
            if sample is not None:
                old = f+v['gain']*(v['weight']*np.asarray(v['delta']))
                d = gate.distance(old,model.fit.predict(sample))
                selected = d>model.radius()
                if selected:
                    raw = revise.motor.recall(*train,np.r_[sample[0],key[6]],'small')
                    issued = gate.cal.reconcile(initial,raw)
                assert v['check']==dict(distance=d,radius=model.radius(),selected=selected)
            n = min(len(issued),len(actions)-t,r.get('recovery',t+46)-t)
            np.testing.assert_array_equal(actions[t:t+n,:5],issued[:n])
            changed = np.flatnonzero(np.any(issued[:n]!=baseline[:n],axis=1))
            records[i,j] = dict(game=i,leg=j,tick=t,selected=selected,distance=d,
                radius=model.radius(),gain=v['gain'],won=j<g['returns'],changed=len(changed),
                first=int(changed[0]) if len(changed) else None,
                ms=(np.asarray(times[at])/1.e6).tolist())
    return records


def compare(left,right,records):
    rows = []
    for i,(a,b) in enumerate(zip(left,right,strict=True)):
        row = dict(id=a['points'][0]['card']['id'],rolling=a['returns'],practice=b['returns'],
                   delta=b['returns']-a['returns'])
        diff = revision.checks.earlier.first(a,b)
        if diff:
            k,t = diff
            at = t+sum(len(p['obs']) for p in b['points'][:k])
            j = max(j for j,r in enumerate(b['requests']) if r['tick']<=at)
            ra,rb = a['requests'][j],b['requests'][j]
            assert ra['tick']==rb['tick'] and ra['choice']['f']==rb['choice']['f']
            assert ra['choice']['key']==rb['choice']['key']
            rel = at-rb['tick']
            v = records[i,j]
            gains = [r['revision']['gain'] for r in (ra,rb)]
            direct = v['first']==rel
            assert direct or gains[0]!=gains[1]
            assert rel>=gate.cal.K
            row.update(point=k,leg=j,read=rel,direct=direct,gains=gains,
                       won=[j<g['returns'] for g in (a,b)],
                       later_returns=[max(0,g['returns']-j-1) for g in (a,b)])
        else:
            assert row['delta']==0
        rows.append(row)
    delta = [r['delta'] for r in rows]
    return dict(rows=rows,total=sum(delta),without_best=sum(delta)-max([0,*delta]),
        longer=sum(d>0 for d in delta),shorter=sum(d<0 for d in delta),
        saved=sum(r.get('won')==[False,True] for r in rows),
        displaced=sum(r.get('won')==[True,False] for r in rows))


def run():
    start = process_time()
    modules = (study,study.assignment,gate,gate.cal,history,revision,revision.checks,
               revision.checks.earlier,revision.checks.audit,revision.checks.audit.timing,
               fresh.base.fit,revise,revise.motor)
    files = {Path(__file__),*[Path(m.__file__) for m in modules]}
    left,right = checked(files)
    stats = {name:history.statistics(games) for name,games in zip(ROLES,(left,right),strict=True)}
    train = [a[::16] for a in fresh.base.fit.load(files)[1:]]
    records = approaches(right,train,study.practice())
    contrast = compare(left,right,records)
    costs = [ROOT/f'cpu-{slot}.txt' for slot in (0,1,4,5)]
    files.update(costs)
    pins = {str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}
    result = dict(stats=stats,contrast=contrast,checks=list(records.values()),pins=pins,
                  cpu=sum(float(p.read_text()) for p in costs),score_cpu=process_time()-start)
    fresh._write(ROOT/'results.json',result)
    print(contrast,result['checks'],result['cpu'],result['score_cpu'])


if __name__=='__main__':
    run()
