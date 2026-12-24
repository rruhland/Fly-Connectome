"""CL762. Retrospective timing of channel differences across the matched sensor histories."""
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from . import rebound_switch as study

FIELDS={
    'samples': lambda r:r['obs']['samples'],
    'shaft': lambda r:r['obs']['shaft'],
    'issued_pitch': lambda r:r['issued'][1:4],
    'pitch_angles': lambda r:r['measured'][1:4],
    'deadline': lambda r:r['readout']['h'] if r.get('readout') else None,
    'speed': lambda r:r['readout']['speed'] if r.get('readout') else None
}


def first(low,high,f):
    return next((x['i']/30 for x,y in zip(low['trace'],high['trace'],strict=True) if f(x)!=f(y)),None)


def read():
    data=json.loads((study.ROOT/'results.json').read_text())
    rows=[]
    for p,digest in data['hashes'].items():
        assert sha256(Path(p).read_bytes()).hexdigest()==digest
        records=study.play.read(Path(p))
        for a,b in zip(records[::2],records[1::2],strict=True):
            assert a['level']<b['level'] and a['seed']==b['seed'] and a['flex']==b['flex']
            t=a['contacts'][1]['time']
            times={k:first(a,b,f) for k,f in FIELDS.items()}
            assert all(v>t for v in times.values())
            rows.append(dict(seed=a['seed'],flex=a['flex'],time=t,
                             low=a['contacts'][2]['time'],high=b['contacts'][2]['time'],first=times))
    scores={}
    for k in FIELDS:
        s=dict(delay=median(1000*(r['first'][k]-r['time']) for r in rows))
        for label in ('low','high'):
            leads=[1000*(r[label]-r['first'][k]) for r in rows]
            s[label]=dict(lead=median(leads),by100=sum(x>=100-1.e-7 for x in leads),
                          by167=sum(x>=167-1.e-7 for x in leads))
        scores[k]=s
    return dict(scores=scores,records=rows)


if __name__=='__main__':
    result=read()
    (study.ROOT/'channels.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(result['scores'])
