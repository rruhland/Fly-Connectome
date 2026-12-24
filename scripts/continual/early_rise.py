"""CL764. Estimate encounter time from one stream, then evaluate on the paired changes."""
import json
from hashlib import sha256
from math import sqrt
from pathlib import Path
from statistics import median
from . import rebound_switch as study

ROOT=Path('artifacts/cl764_early_rise')
G=-json.loads(Path('artifacts/cl666_motion_frame/results.json').read_text())['symmetric'][0][3]


def crossing(sample,dt):
    # Endpoint velocity from a two-height difference, nominal exposure age.
    v=sample['vz']-.5*G*dt
    disc=v*v+2*G*(sample['z']-.026)
    if disc<=0:
        return None
    remaining=(v+sqrt(disc))/G
    if remaining<=0:
        return None
    return sample['t']-.5-1/30+remaining


def detect(stream):
    found={}
    prev=None
    for now,cue,samples in stream:
        if cue is not None:
            found.setdefault('cue',dict(at=now,time=cue['time']-.5))
        for p in samples:
            if not p:
                continue
            assert p['t']-.5<=now+1.e-8
            if prev:
                dt=p['t']-prev['t']
                assert dt>0
                if cue is not None and p['vz']>0 and dt<=.085:
                    for key in (['one','two'] if prev['vz']>0 else ['one']):
                        if key in found:
                            continue
                        t=crossing(p,dt)
                        found[key]=dict(at=now,time=t)
                        blend=None if t is None else .5*(found['cue']['time']+t)
                        found[key+'_blend']=dict(at=now,time=blend)
            prev=p
    return found


def public(r):
    for x in r['trace']:
        e=x['effect']
        yield x['i']/30,e['cue'] if e['n']==1 else None,x['obs']['samples']


def score(rows,key):
    good=[r for r in rows if r['prediction'].get(key,{}).get('time') is not None]
    lead=[1000*(r['actual']-r['prediction'][key]['at']) for r in good]
    pred=lambda r,k:r['prediction'][k]['time']
    errors=lambda k:[1000*(pred(r,k)-r['actual']) for r in good]
    missing=sum(key not in r['prediction'] for r in rows)
    med=lambda a:median(a) if a else None
    s=dict(n=len(good),missing=missing,invalid=len(rows)-missing-len(good),
           late=sum(x<=0 for x in lead),lead=med(lead),
           by100=sum(x>=100-1.e-7 for x in lead),by167=sum(x>=167-1.e-7 for x in lead),
           bias=med(errors(key)),error=med(list(map(abs,errors(key)))),
           cue_error=med(list(map(abs,errors('cue')))))
    return s


def evaluate():
    saved=json.loads((study.ROOT/'results.json').read_text())
    rows=[]
    for path,h in saved['hashes'].items():
        assert sha256(Path(path).read_bytes()).hexdigest()==h
        for r in study.play.read(Path(path)):
            pred=detect(public(r))
            rows.append(dict(seed=r['seed'],flex=r['flex'],level=r['level'],
                             actual=r['contacts'][2]['time'],prediction=pred))
    assert len(rows)==48
    scores={}
    for key in ['cue','one','two','one_blend','two_blend']:
        s=score(rows,key)
        s['levels']={str(x):score([r for r in rows if r['level']==x],key) for x in study.LEVELS}
        matched=correct=0
        for a,b in zip(rows[::2],rows[1::2],strict=True):
            assert a['seed']==b['seed'] and a['flex']==b['flex'] and a['level']<b['level']
            ta,tb=(r['prediction'].get(key,{}).get('time') for r in (a,b))
            if ta is not None and tb is not None:
                matched+=1
                correct+=int((tb-ta)*(b['actual']-a['actual'])>0)
        s.update(matched=matched,correct=correct)
        scores[key]=s
    return dict(scores=scores,records=rows)


if __name__=='__main__':
    report=evaluate()
    (ROOT/'results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    for key,s in report['scores'].items():
        print(key,{k:v for k,v in s.items() if k!='levels'})
