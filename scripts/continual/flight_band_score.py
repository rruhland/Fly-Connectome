"""CL1551. Verify online preparation chronologically and audit active motion."""
import gzip
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import flight_band as run, stopping_play_score as old
from .flight_band import ROOT, baseline, job
from .stopping_play_score import audit, replay, bound, score, timing

PLAYERS = ('plus', 'zero')


def inspect(rows, g, clock, player, condition):
    """Recover the stored constraint by projecting zero into the per-drop correction range."""
    with condition(g,clock,player,[]) as src:
        assert [r['offer'] for r in rows]==list(job.OFFERS)
        assert src.MODE=='local'
        count = old.rebuild(rows,'instant')
        records = audit.receipts(rows,src.play.job.run.alternate(g))
        camera = src.play.Calibration('online')
        slope = json.loads(src.play.PRIOR.read_text())['slope']
        previous,material = [0.]*5,.62
        shift = 0.
        for r,item in zip(rows,src.play.offers(g),strict=True):
            key,level,angle,j = item[0]
            assert all(r[k]==v for k,v in key.items())
            assert r['angle']==angle and r['level']==level and r['release_z']==.001*job.HEIGHTS[g][j]
            assert r['role']=='online' and len(r['warm'])==int(j==0)
            assert r['framing']['applied']==0 and not r['calibration']
            assert r['x']['views'] is None and not r['x']['q']
            cue = camera.read(r['x'])
            lesson = src.play.throw.learn(r['detections'],slope)
            assert cue==r['cue'] and lesson==r['lesson']
            initial = cue.get('flight',{}).get('initial',cue['estimate'])
            assert abs(r['estimate']-initial-shift)<1.e-9
            camera.update(r['x'],cue,lesson,r['prefix']['origin'])
            if player!='zero' and lesson['drift'] is not None:
                d = lesson['drift']*(-1 if player=='minus' else 1)
                adjust = np.clip(0.,(d-run.LIMIT)/slope,(d+run.LIMIT)/slope)
                if adjust:
                    applied = -sum(r['prefix']['origin'][1:4])-initial
                    shift = float(np.clip(applied+adjust,-3.,3.))
            optical = src.memory.observe(r['detections'],[(t['obs']['now'],t['encoder']) for t in r['trace']])
            assert r['material_prior']==material and r['material_lesson']==optical
            material = src.memory.update(material,optical)
            audit.readiness(r,previous)
            previous = r['trace'][-1]['issued']
    return count,records


def summarize(r, shared):
    result = old.grade(r)
    assert not bound.count(r) and not result['post_expiry'] and not result['invalid']
    until = next((t['obs']['now'] for t in r['trace'] if t['stopped']),float('inf'))
    prep = np.array([t['issued'] for t in [r['idle'][-1], *r['prefix']['prep']]])
    result.update(ordinary=sum(h['time']<until for h in r['contacts']),
                  prep=float(np.linalg.norm(np.diff(prep,axis=0),axis=1).sum()),
                  motion=audit.movement(r,shared), angular=r['estimate'],
                  shift=r['cue'].get('flight',{}).get('correction',0.), drift=r['lesson']['drift'],
                  reference=r['prefix']['origin'])
    return result


def compare(sets):
    result = []
    for i, rows in enumerate(zip(*sets.values(),strict=True)):
        shot = dict(zip(sets,rows))
        reference = shot['zero']
        for arm in shot.values():
            assert arm['seed']==reference['seed'] and arm['level']==reference['level']
            if not i:
                # Same opening, first movement and observations including every delivered frame.
                assert all(v==reference[k] for k,v in arm.items() if k!='cue')
        shared = set.intersection(*(audit.interval(r) for r in rows))
        row = dict(seed=reference['seed'], offer=reference['offer'], level=reference['level'])
        row.update({k:summarize(v,shared) for k,v in shot.items()})
        result.append(row)
    return result


def aggregate(rows, players):
    play = [r for r in rows if r['level'] is not None]
    out = {}
    for k in players:
        val = [r[k] for r in play]
        hits = np.array([x['hits'] for x in val])
        movement = [dict(r,motion={p:r[p]['motion'] for p in players}) for r in play]
        with patch.object(score,'MODES',players):
            motion = score.motion(movement,k)
        out[k] = dict(hits=int(hits.sum()),median=float(np.median(hits)),opens=int((hits>=1).sum()),
            pairs=int((hits>=2).sum()),triples=int((hits>=3).sum()),four=int((hits>=4).sum()),
            eight=int((hits>=8).sum()),runs=hits.tolist(),ordinary=sum(x['ordinary'] for x in val),
            changed=sum(abs(x['shift'])>1.e-8 for x in val),
            shifted=sum(r[k]['reference']!=r['zero']['reference'] for r in play),
            missed=sum(not x['active'] for x in val),held=sum(r[k]['active'] for r in rows if r['level'] is None),
            gained=[r['seed'] for r in play if r[k]['hits']>r['zero']['hits']],
            displaced=[r['seed'] for r in play if r[k]['hits']<r['zero']['hits']],
            offers=hits.reshape(4,-1).sum(0).tolist(),setups=hits.reshape(4,-1).sum(1).tolist(),
            thresholds=np.sum([x['thresholds'] for x in val],0).tolist(),
            movement=motion,prep=sum(x['prep'] for x in val),
            reach=sum(x['ordinary']>=2 for x in val))
    return out


def accept(stats):
    a,b = stats['plus'],stats['zero']
    return bool(a['opens']>b['opens'] and not a['displaced'] and not a['held'] and
                a['movement']['measured']['fast']<=b['movement']['measured']['fast'])


def load_costs(root, files):
    cpu, costs = 0., []
    for g in range(4):
        p = root/f'cost-{g}.json'
        files.append(p)
        record = json.loads(p.read_bytes())
        for source,h in record['pins'].items():
            assert job.base.digest(source)==h
            files.append(Path(source))
        cpu += record['cpu']
        costs.append(record['receipts'])
    return cpu,costs


def sources():
    prior = baseline.ROOT/'results.json'
    files = [prior,*(Path(v.__file__) for v in
                    (run,old,audit,audit.motion,replay,score,bound,timing)),Path(__file__)]
    for p,h in json.loads(prior.read_bytes())['pins'].items():
        if p.startswith('scripts/'):
            assert job.base.digest(p)==h
            files.append(Path(p))
    return files


def main():
    files = sources()
    cost, receipts = load_costs(ROOT,files)
    panels = {}
    for clock in job.CLOCKS:
        rows, proof = [], []
        for g in range(4):
            archive = baseline.path(g,clock,'instant')
            files.append(archive)
            sets = {k:json.loads(gzip.decompress(path.read_bytes())) for k,path in
                    [('plus',run.path(g,clock,'plus')),('zero',archive)]}
            proof.append(inspect(sets['plus'],g,clock,'plus',run.condition))
            for r,rec in zip(sets['plus'],receipts[g][clock],strict=True):
                timing.verify(r,rec,clock)
            rows.extend(compare(sets))
        stats = aggregate(rows,PLAYERS)
        panels[clock] = dict(rows=rows,proof=proof,stats=stats,passed=accept(stats))
        for k,d in stats.items():
            print(clock,k,d['runs'],d['hits'],d['movement']['measured']['fast'],d['gained'],d['displaced'],flush=True)
    with (ROOT/'results.json').open('x') as f:
        json.dump(dict(panels=panels,pins=job.law.source.pins(files),generation=cost,
                       audit=job.base.cpu()),f,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    main()
