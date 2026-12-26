"""CL1559. Separate the gain write from the subsequent late intervention."""
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import crossing_cause as study, signed_response_archive as archive
from .crossing_cause import ROOT


def sufficient(r):
    obs = r['revision']
    if 'later' not in obs:
        return np.zeros(2)
    scale = np.array([.03,.03,.01])
    x = obs['weight']*np.array(obs['delta'][:3])/scale
    y = np.subtract(obs['later'][:3],r['choice']['f'][:3])/scale
    return np.array([x@y,x@x])


def gain(writes):
    x,n = np.sum(writes,axis=0)
    return float(np.clip(x/(1+n),0.,1.5))


def origin(series):
    updates = []
    for games in series:
        a,b = games[:2]
        assert a['points'][0]['card']['id']==11867 and b['points'][0]['card']['id']==5203
        assert len(a['requests'])==3
        history = a['requests']+b['requests'][:7]
        terms = np.array([sufficient(r) for r in history])
        np.testing.assert_allclose(gain(terms),b['requests'][7]['revision']['gain'],atol=1.e-12)
        updates.append(terms)
    left,right = updates
    changed = np.flatnonzero((left!=right).any(1))
    assert changed.tolist()==[2]
    before = np.delete(left,changed,axis=0)
    np.testing.assert_array_equal(before,np.delete(right,changed,axis=0))
    return dict(records=len(left),changed=changed.tolist(),increments=[w[2].tolist() for w in updates],
                entering=[gain(w[:3]) for w in updates],applied=[gain(w) for w in updates],
                remove=gain(before))


def contact(g,leg):
    p, = g['points']
    d = p['placements']['delivered'][leg]
    c = d['near_contact']
    result = dict(bounce=d['near_bounce']['ball'])
    if c:
        exit_event = next(e for e in p['events'] if e['kind']=='separation'
                          and e.get('collider')=='learner_racket' and e['time']>=c['time'])
        radius = float(np.linalg.norm(np.subtract(c['location'],c['racket']))*1000)
        result.update(time=c['time'],radius=radius,velocity=exit_event['velocity'])
    return result


def summarize(rows):
    results = []
    for r in rows:
        legal = np.array([t['legal'] for t in r['trials']])
        hit = r['trials'][0]['hit']
        if r['first'] or not np.array_equal(legal[:,0],legal[:,1]) or hit[0]!=hit[1]:
            results.append(dict(id=r['id'],leg=r['leg'],first=r['first'],read=r['relative'],
                                gains=r['gains'],hit=hit,legal=legal.T.tolist()))
        for t in r['trials']:
            assert len(t['legal'])==(4 if r['first'] else 2)
            assert min(t['checked'],default=5)>4
    scores = np.array([[t['legal'][:2] for t in r['trials']] for r in rows])
    return dict(cases=len(rows),trials=sum(len(t['legal']) for r in rows for t in r['trials']),
                nominal=scores[:,0].sum(0).tolist(),stable=scores.all(1).sum(0).tolist(),
                contact=np.sum([r['trials'][0]['hit'][:2] for r in rows],axis=0).tolist(),
                new=(scores[:,:,1]&~scores[:,:,0]).sum(0).tolist(),
                lost=(scores[:,:,0]&~scores[:,:,1]).sum(0).tolist(),detail=results)


def main():
    start = process_time()
    source = ROOT/'trials.json.gz'
    data = archive.read(source)
    assert all(archive.digest(k)==v for k,v in data['pins'].items())
    files = {source,Path(__file__),Path(archive.__file__),Path(study.__file__),ROOT/'capture_cpu.txt'}
    series = study.load(files)
    ledger = origin(series)
    evidence = {}
    for i,j in ((1,7),(2,2),(3,3)):
        a,b = [contact(gs[i],j) for gs in series]
        delta = np.subtract(a['bounce'][:2],b['bounce'][:2])
        evidence[str(series[0][i]['points'][0]['card']['id'])] = dict(
            leg=j,control=a,active=b,bounce_distance_mm=float(1000*np.linalg.norm(delta)))
    report = summarize(data['rows'])
    pins = {str(p.resolve().relative_to(Path.cwd())):archive.digest(p) for p in files}
    result = dict(report=report,origin=ledger,evidence=evidence,pins=pins,
                  native_cpu=data['cpu'],capture_cpu=float((ROOT/'capture_cpu.txt').read_text()),
                  score_cpu=process_time()-start)
    (ROOT/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print({k:v for k,v in report.items() if k!='detail'},ledger,evidence,result['score_cpu'])


if __name__=='__main__':
    main()
