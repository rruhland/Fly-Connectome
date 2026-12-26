"""CL1298. Common observation histories and a separate physical timing audit."""
from hashlib import sha256
import gzip
import json
from pathlib import Path
from statistics import mean,median
from time import process_time

from . import rise_update as model

ROOT = Path('artifacts/cl1298_rise_update')
BANK = ROOT/'fit.json'
G = Path('artifacts/cl666_motion_frame/results.json')
KEYS = ['prior','one','blend1','two','blend2']


def paths(n):
    return sorted(Path('artifacts').glob(f'cl{n}_*/part-*.json.gz'))


def read(n):
    assert len(paths(n))==4
    return [r for p in paths(n) for r in json.loads(gzip.decompress(p.read_bytes())) if r['level'] is not None]


def examine(r,fit,g):
    first = next((t for t in r['trace'] if t['started'] and t['opening']),None)
    phase = 'initial' if r['offer']==0 else 'switch' if r['offer'] in (2,5) else 'later'
    result = dict(seed=r['seed'],phase=phase,contact=len(r['contacts'])>1,active=first is not None)
    if not first:
        return result
    o = first['opening']
    law = o['ratio']
    actual = r['contacts'][1]['time'] if result['contact'] else None
    changes = []
    for i,x in model.samples(r):
        t = r['trace'][i]
        y,b = model.predict(fit,law,x)
        at = t['obs']['now']
        changes.append(dict(i=i,at=at,lead=None if actual is None else 1000*(actual-at),
                            raw=y,blend=b,x=x.tolist()))
    result.update(changes=changes,prior=law)
    if actual is None:
        return result
    estimates = [law]
    for k in range(2):
        if len(changes)>k:
            z = changes[k]
            estimates += [z['raw'],z['blend']]
        else:
            estimates += estimates[-2:] if k else [law,law]
    def forecast(y):
        return 1000*(o['time']-.5+2*o['rise']*(y/law-1)/g-actual)
    result.update(errors={k:forecast(y) for k,y in zip(KEYS,estimates,strict=True)},
                  flipped=[k for k,y in zip(KEYS,estimates,strict=True) if (y<.64)!=(law<.64)])
    return result


def summarize(rows):
    full = [r for r in rows if 'errors' in r]
    out = dict(n=len(full),missed=[r['seed'] for r in rows if not r['active']],
               absent=[r['seed'] for r in rows if not r['contact']])
    for phase in ('initial','switch','later','all'):
        v = [r for r in full if phase=='all' or r['phase']==phase]
        lead = [[r['changes'][i]['lead'] for r in v if len(r['changes'])>i] for i in (0,1)]
        out[phase] = dict(n=len(v),mae={k:mean(abs(r['errors'][k]) for r in v) for k in KEYS},
                          lead=[dict(n=len(t),median=median(t) if t else None,late=sum(x<=0 for x in t),
                                     early=sum(x>=100 for x in t)) for t in lead],
                          flips={k:sum(k in r['flipped'] for r in v) for k in KEYS})
    return out


def main():
    start = process_time()
    files = {Path(model.__file__),Path(__file__),ROOT/'PROTOCOL.md',G,*sum([paths(i) for i in (1272,1293,1296)],[])}
    g = -json.loads(G.read_text())['symmetric'][0][3]
    fit = model.train([r for n in (1272,1293) for r in read(n) if r['role']=='online'])
    BANK.write_text(json.dumps(fit,allow_nan=False)+'\n')
    files.add(BANK)
    data = read(1296)
    rows,stats = {},{}
    for role in ('online','constant','broad'):
        rows[role] = [examine(r,fit,g) for r in data if r['role']==role]
        s = stats[role] = summarize(rows[role])
        for k in ('initial','switch','later','all'):
            print(role,k,s[k]['n'],[round(v,1) for v in s[k]['mae'].values()],s[k]['flips']['blend2'])
    d = dict(stats=stats,rows=rows,cpu=process_time()-start,
             pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')
    print(d['cpu'],fit)


if __name__=='__main__':
    main()
