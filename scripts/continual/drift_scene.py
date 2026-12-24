"""CL971. Can the camera offset from one drop survive a move to a new view?"""
import json
from pathlib import Path
from statistics import mean,median
from time import process_time

from . import scene_vertical_score as vision, throw_probe as throw, relative_grip as pilot
from .body_recheck import score

ROOT = Path('artifacts/cl971_drift_scene')
ROLES = ('zero','pooled','registered','first','latest','strongest','raw','reverse','gravity','combined')


def predict(entries,key,angle,pooled,gravity):
    out = dict.fromkeys(ROLES)
    out.update(zero=0.,gravity=gravity,pooled=pooled)
    matches = []
    if angle is not None:
        for i,row in enumerate(entries):
            match = vision.register(row['key'],key)
            if match:
                offset = angle+row['offset']
                matches.append(dict(index=i,**match,prediction=offset-match['rotation'],
                                    raw=angle+row['raw']-match['rotation'],reverse=offset+match['rotation']))
    if matches:
        best = max(matches,key=lambda v:v['inliers'])
        out.update(registered=mean(x['prediction'] for x in matches),first=matches[0]['prediction'],
                   latest=matches[-1]['prediction'],strongest=best['prediction'],
                   raw=mean(x['raw'] for x in matches),reverse=mean(x['reverse'] for x in matches))
    available = [x for x in (gravity,out['registered']) if x is not None]
    out['combined'] = mean(available) if available else None
    return out,matches


def history(g,archive,slope):
    entries,gravity = [],[]
    pooled = pilot.Offset('broad')
    rows = []
    for row,(key,level,angle,j,camera,room) in zip(vision.sim.play.read(vision.study.path(g)),
                                                   vision.study.cases(g),strict=True):
        assert row['seed']==key['seed'] and row['angle']==angle
        with vision.study.view(camera,room):
            angles,current = vision.observe(key,angle,level)
        assert row['angles']==angles and row['estimate'] is None
        visual = median(angles) if angles else None
        predicted,_ = vision.recall(gravity,current,angles)
        out,matches = predict(entries,current,visual,pooled.read(visual),predicted['bank'])
        if j is not None:
            reference = archive[key['seed']]
            assert reference['predictions']==predicted
        lesson = throw.learn(row['detections'],slope)
        origin = row['prefix']['origin']
        pooled.update(visual,origin,lesson)
        gravity = vision.learn(gravity,current,row['trace'])
        if level is None:
            assert lesson['drift'] is None
            continue
        rows.append(dict(group=g,seed=key['seed'],j=j,angle=angle,visual=visual,predictions=out,
                         matches=matches,lesson=lesson))
        if visual is not None and lesson['adjusted'] is not None:
            entries.append(dict(key=current,offset=lesson['adjusted']-sum(origin)-visual,
                                raw=lesson['original']-sum(origin)-visual))
    return rows


def measure(rows):
    out = dict(n=len(rows))
    for k in ROLES:
        forecasts = [r['predictions'][k] for r in rows]
        errors = [abs((x or 0)-r['angle']) for x,r in zip(forecasts,rows,strict=True)]
        out[k] = dict(n=sum(x is not None for x in forecasts),mae=mean(errors),within=sum(x<=1 for x in errors),
                      worst=max(errors))
    return out


def grade(rows):
    later = [r for r in rows if r['j'] not in (0,4)]
    scores = dict(all=measure(rows),later=measure(later),novel=measure([r for r in rows if r['j'] in (0,4)]),
                  changed=measure([r for r in later if r['j'] in (2,6,7,8,9)]),
                  restored=measure([r for r in later if r['j']==7]))
    omit = [measure([r for r in later if r['group']!=g]) for g in range(4)]
    def beats(v):
        return v['registered']['mae']<min(v[k]['mae'] for k in ('zero','pooled'))
    def improved(v):
        return (v['combined']['mae']<.9*v['gravity']['mae'] and
                v['combined']['within']>=v['gravity']['within'])
    a = scores['later']['registered']
    return dict(scores=scores,omit=omit,passed=a['mae']<=.75 and a['within']>=24 and
                not scores['novel']['registered']['n'] and all(beats(v) for v in [scores['later'],*omit]),
                added=all(improved(scores[k]) for k in ('later','changed')))


def main():
    import cv2
    cv2.setNumThreads(1)
    start = process_time()
    source = vision.study.ROOT/'results.json'
    old = json.loads(source.read_text())
    assert all(score.base.digest(k)==v for k,v in old['hashes'].items())
    archive = {r['seed']:r for r in old['rows']}
    slope = json.loads(pilot.PRIOR.read_text())['slope']
    rows = [r for g in range(4) for r in history(g,archive,slope)]
    assert len(rows)==40
    data = grade(rows)
    files = {source,Path(__file__),pilot.PRIOR,ROOT/'PROTOCOL.md',
             *[vision.study.path(g) for g in range(4)],
             *[Path(x.__file__) for x in (vision,vision.study,pilot,throw,throw.arc,throw.arc.drift.eye)]}
    data.update(rows=rows,cpu=process_time()-start,
                pins={str(p.resolve().relative_to(Path.cwd())):score.base.digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(data,allow_nan=False)+'\n')
    print(data['passed'],data['added'],data['cpu'])
    for name,m in data['scores'].items():
        print(name,[(k,round(m[k]['mae'],2),m[k]['within']) for k in ROLES])


if __name__=='__main__':
    main()
