"""CL1570. Chronologically reissue the new input and verify every active joint read."""
import gzip
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import settle_credit as run, flight_band_score as grade
from .settle_credit import ROOT, CLOCK, MODES, job, motor, view
from .flight_band_score import old, audit


def check_selection(rows, player, model):
    memory = [0.,0]
    corrections = []
    weights = np.array(json.loads((motor.ROOT/'fit.json').read_bytes())['w'])[None]
    for r in rows:
        assert r['earlier']==memory
        marks, start = view.frames(r)
        q = view.feature(marks,'rise')
        event = run.selector(marks[:q[0]+1],model,memory,player) if q else None
        assert event==r['estimate_rise']
        if event:
            # Re-evaluate the decision from its corresponding public prefix.
            x = q[1]
            pre = sum(a*b for a,b in zip(x,model['duration'],strict=True))
            duration = pre+(memory[0]/(memory[1]+1) if player=='online' else 0.)
            w = [np.exp(-.5*((t-duration)/32)**2) for t in model['observed']]
            score = sum(z*(v-model['mean']) for z,v in zip(w,model['value'],strict=True))
            assert event['use']==(player=='always' or player in ('prior','online') and score>0)
            assert abs(event['duration']-duration)<1.e-8
        last = np.zeros(3)
        origin = np.array(r['prefix']['origin'][1:4])/old.replay.STEP
        previous = origin.copy()
        for t in r['trace']:
            n, log = t['choice'], t.get('braking')
            if n:
                use = bool(event and event['use'] and
                           1000*(t['obs']['now']-start) >= marks[q[0]].read-1.e-7)
                assert log['used']==use and abs(log['h']-n['originalH'])<1.e-7
                limit = 7 if n['period'] is None else 4
                assert limit==log['limit']
                if use:
                    state = motor.basis(n['originalH'],event['gap'],n['body'],origin,[event['location']])
                    bias = motor.policy(weights,state)[0]
                else:
                    bias = np.zeros(3)
                np.testing.assert_allclose(bias,log['bias'],atol=1.e-8,rtol=0)
                corrections.append((use,bias,last,limit))
            now = np.array(t['issued'][1:4])/old.replay.STEP
            last,previous = now-previous,now
        assert run.update(marks,memory,event)==r['duration']
    return corrections


def verify(rows,g,player,model):
    corrections = iter(check_selection(rows,player,model))
    safe = old.law.safe
    def amend(d,u,o):
        use,b,v,limit = next(corrections)
        if use:
            d = np.clip(np.floor(d+b+.5), np.maximum(-8,v-limit), np.minimum(8,v+limit))
        return safe(d,u,o)
    with (patch.multiple(job,FIRST=run.FIRST,HEIGHTS=run.HEIGHTS,OFFERS=run.OFFERS,
                         launch=run.launch,level=run.level,style=lambda g,j:'held' if j==8 else 'mixed'),
          patch.object(old,'OFFERS',run.OFFERS), patch.object(old.law,'safe',amend)):
        checks = old.verify(rows,g,CLOCK,'instant')
    assert next(corrections,None) is None
    return checks


def compare(batch):
    records = []
    for variants in zip(*batch.values(),strict=True):
        arms = dict(zip(batch,variants,strict=True))
        base = arms['base']
        common = set.intersection(*(audit.interval(r) for r in variants))
        row = dict(seed=base['seed'],level=base['level'],offer=base['offer'])
        if row['level'] is not None:
            drift,spin = run.launch(row['seed'])
            row.update(drift=drift,spin=spin.tolist())
        for k,r in arms.items():
            assert r['seed']==base['seed'] and r['level']==base['level']
            row[k] = grade.summarize(r,common)
            row[k].update(event=r['estimate_rise'],label=r['duration'],previous=r['earlier'],
                          used=sum(int(v['braking']['used']) for v in r['trace'] if v.get('braking')))
            change = None
            for t,u in zip(r['trace'],base['trace'],strict=True):
                if not row['offer']:
                    assert t['encoder']==u['encoder'] and t['obs']==u['obs']
                if t['issued']!=u['issued']:
                    change = t['i']
                    break
            row[k]['change'] = change
        if not row['offer']:
            assert arms['prior']==arms['online']
        row['zero'] = row['base']
        records.append(row)
    return records


def metrics(rows):
    stats = grade.aggregate(rows,MODES)
    for k,s in stats.items():
        scored = [r for r in rows if r['level'] is not None]
        visible = [r[k] for r in scored if r[k]['event']]
        errs = [abs(v['label']-v['event']['duration']) for v in visible if v['label'] is not None]
        s.update(available=len(visible), read=len(errs), error=float(np.mean(errs)),
                 changed_commands=sum(r[k]['change'] is not None for r in scored),
                 surfaces={str(level):dict(
                    used=sum(bool(r[k]['used']) for r in scored if r['level']==level),
                    hits=sum(r[k]['hits'] for r in scored if r['level']==level),
                    pairs=sum(r[k]['hits']>=2 for r in scored if r['level']==level)) for level in (.62,.84)})
    for r in rows:
        del r['zero']
    return stats


def desk(pins, model):
    out = {}
    history = view.real(pins)
    for method in ('prior','online'):
        mem = [0.,0]
        rows = []
        for k,marks in history.items():
            q = view.feature(marks,'rise')
            d = run.selector(marks[:q[0]+1],model,mem,method) if q else None
            label = run.update(marks,mem,d)
            rows.append(dict(id=k,decision=d,observed=label))
        out[method] = rows
    return out


def main():
    model = json.loads(run.MODEL.read_text())
    files = grade.sources()+[Path(run.__file__),Path(__file__),Path(motor.__file__)]
    cost, packets = grade.load_costs(ROOT, files)
    rows, proof = [], []
    for g,data in enumerate(packets):
        batch,checks = {},{}
        for player in MODES:
            r = batch[player] = json.loads(gzip.decompress(run.path(g,player).read_bytes()))
            checks[player] = verify(r,g,player,model)
            for case,clock in zip(r,data[player],strict=True):
                grade.timing.verify(case,clock,CLOCK)
        rows.extend(compare(batch))
        proof.append(checks)
        print(g,checks,flush=True)
    stats = metrics(rows)
    for name,s in stats.items():
        print(name,s['hits'],s['pairs'],s['gained'],s['displaced'],s['surfaces'],s['movement']['measured']['fast'])
    pins = motor.src.pins(files)
    physical = desk(pins,model)
    with (ROOT/'results.json').open('x') as f:
        json.dump(dict(rows=rows,proof=proof,stats=stats,pins=pins,desk=physical,
                  generation=cost,audit=job.base.cpu()),f,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    main()
