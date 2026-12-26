"""CL1521. Test practice on the same inputs as the active comparison."""
import json
from pathlib import Path
import numpy as np
from . import response_preload_play_score as score
from .response_preload_feedback import job,src,old,ROOT,PREFIX

ROLES = ('base','stale','first','optics','body','both','active')


def revision(row):
    for idx,t in enumerate(row['trace']):
        if t['choice'] and t['effect']['n']==1 and t['effect']['request']:
            return idx,t['choice']
    raise ValueError('No revised optical estimate')


def hybrid(r,base,live,role):
    initial,c0 = revision(base)
    idx,c1 = revision(live)
    assert idx==initial
    new = role in ('first','optics','both')
    body = (live if role in ('body','both') else base)['local_body']
    model = json.loads(old.BASE.read_text())
    follow = json.loads(old.FOLLOW.read_text())['w']
    actual = json.loads(job.fit.MODEL.read_text())['w']
    weight = np.array(actual)[None]*int(role!='base')
    steps = []
    for j in range(16+r['start'],16+r['stop']):
        x,y = base['trace'][j],live['trace'][j]
        frame = x
        if new and j>=initial:
            # Keep the original descent. Carry the first updated ratio
            # and crossing even if the other actor subsequently expires.
            h = c1['originalH']-(j-initial)
            s = x['opening']['rise']/x['opening']['ratio']
            n = dict(x['choice'],originalH=h,ratio=c1['ratio'])
            if h<=0:
                if j==initial or h>-1:
                    a,b = (n['ratio']-.64)/.10,(s-2.1)/.35
                    clock = json.loads(old.FOLLOW.read_text())['clock']
                    p = float(np.clip(np.array(clock)@[1,a,b,a*b,a*a,h],2,11))
                n.update(period=p,h=h+p)
            else:
                n.update(period=None,h=h)
            frame = dict(x,choice=n)
            if role in ('optics','both') and y['choice']:
                frame.update(renewed=y.get('renewed'))
        h = frame['choice']['originalH']
        steps.append((old.prepare(frame,body,model,follow),job.fit.features(h,body)[None]))
    return job.fit.issue((None,r,steps),weight,None)[0]


def grade(h):
    good = (h[:,1:,0]>.05)&(h[:,1:,1]>=.045)
    return np.cumprod(good,axis=1).sum(axis=1).tolist()


def main():
    data = json.loads(PREFIX.read_text())
    files = [Path(__file__),Path(score.__file__),PREFIX,Path(old.__file__),Path(job.fit.__file__),
             job.fit.MODEL,old.BASE,old.FOLLOW]
    rows = []
    with old.fork.runtime() as test:
        for g in range(4):
            a,b = [score.read(g,k)[:-1] for k in ('base','learned')]
            files.extend(job.path(g,k) for k in ('base','learned'))
            for base,live,r in zip(a,b,data['rows'][g*6:g*6+6],strict=True):
                assert base['seed']==live['seed']==r['seed']
                u = np.stack([hybrid(r,base,live,m) for m in ROLES[:-1]])
                np.testing.assert_array_equal(u[0],r['commands'][0])
                result = test(r['params'],u)
                hits = grade(result)+[score.audit.powered(live['contacts'])]
                assert hits[0]==score.audit.powered(base['contacts'])
                same = min(r['stop']+16,max(score.audit.interval(live))+1)
                active = np.asarray([t['issued'] for t in live['trace'][16:same]])/old.STEP
                error = np.max(abs(active[:,1:4]-u[-1,:same-16,1:4]))
                if r['offer']==0:
                    np.testing.assert_array_equal(active[:,1:4],u[-1,:same-16,1:4])
                delta = [revision(live)[1][key]-revision(base)[1][key] for key in ('originalH','ratio')]
                rows.append(dict(seed=r['seed'],g=g,offer=r['offer'],hits=hits,matched_error=error,
                            correction=delta,contacts=result[:,:4].tolist()))
    counts = np.array([r['hits'] for r in rows])
    summary = dict(hits=counts.sum(0).tolist(),pairs=(counts>=2).sum(0).tolist(),
                   first=counts[::6].sum(0).tolist(),different=(counts!=counts[:,[-1]]).sum(0).tolist(),
                   error=abs(counts-counts[:,[-1]]).sum(0).tolist())
    print(summary)
    with (ROOT/'results.json').open('x') as f:
        json.dump(dict(roles=ROLES,summary=summary,rows=rows,cpu=job.base.cpu(),pins=src.pins(files)),f,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    main()
