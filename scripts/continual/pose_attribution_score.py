"""CL1185. Replay what was knowable before each new grip decision."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
from time import process_time
from . import pose_attribution as credit

ROOT = Path('artifacts/cl1185_pose_attribution')
MODEL = ROOT.parent/'cl982_grip_pivot/results.json'
SOURCES = (('cl1175_soft_mount','wide'),('cl1178_frame_age','wide'),('cl1178_frame_age','drive'),
           ('cl1183_range_play','range'),('cl1183_range_play','passive'),('cl1184_mixed_install','full'))


def replay(history,g,model):
    entries = []
    first = history[0]
    start = credit.Example(first['x']['wrist'],first['estimate'],first['estimate'])
    rows = []
    for i,r in enumerate(history):
        assert i==r['offer']
        x = r['x']['wrist']
        forecast = credit.predict(model,start,entries,x)
        assert forecast['source']==r['cue']['source']
        assert abs(forecast['values']['nearest']-r['estimate'])<1.e-8
        pose = credit.pose(r['trace'])
        example = credit.example(x,r['lesson'],r['prefix']['origin'],pose)
        entries.append(example)
        if r['level'] is None:
            continue
        first = r['contacts'][0] if r['contacts'] else None
        rows.append(dict(g=g,offer=i,seed=r['seed'],angle=r['angle'],level=r['level'],prediction=forecast,
                         powered=bool(first and first['speed']>.05 and first['rise']>=.045),
                         pose=pose,origin=sum(r['prefix']['origin']),
                         label=None if example is None else dict(command=example.command,measured=example.measured)))
    return rows


def signed(rows,key):
    delta = [r['label'][key]-r['angle'] for r in rows]
    return dict(mae=mean(map(abs,delta)),bias=mean(delta),positive=sum(v>0 for v in delta))


def assess(rows):
    def summary(v):
        def error(r,k):
            return abs(r['prediction']['values'][k]-r['angle'])
        scores = {k:mean(error(r,k) for r in v) for k in v[0]['prediction']['values']}
        return dict(n=len(v),scores=scores)
    def quality(v):
        usable = [r for r in v if r['label']]
        return dict(n=len(v),usable=len(usable),clock=sum(r['pose'] is not None for r in usable),
                    **({k:signed(usable,k) for k in ('command','measured')} if usable else {}))
    later = [r for r in rows if r['offer']]
    result = dict(all=summary(later),switch=summary([r for r in later if r['offer']==3]),
                  restored=summary([r for r in later if r['offer']==6]),
                  repeat=summary([r for r in later if r['offer'] not in (3,6)]),
                  weak=summary([r for r in later if r['level']==.54]),
                  groups=[summary([r for r in later if r['g']==g]) for g in range(4)],
                  labels=quality(rows),powered=quality([r for r in rows if r['powered']]),
                  other=quality([r for r in rows if not r['powered']]))
    base = result['all']['scores']
    result['omit'] = {k:{b:mean(sorted(s['scores'][b]-s['scores'][k] for s in result['groups'])[:-1])
                         for b in base if k!=b} for k in base}
    return result


def main():
    start = process_time()
    model = json.loads(MODEL.read_text())['model']
    files = {Path(__file__),Path(credit.__file__),ROOT/'PROTOCOL.md',MODEL}
    parts = {}
    for name,role in SOURCES:
        rows = []
        for g in range(4):
            path = ROOT.parent/name/f'part-{g}.json.gz'
            files.add(path)
            with gzip.open(path) as f:
                history = [r for r in json.load(f) if r['role']==role]
            rows.extend(replay(history,g,model))
        assert len(rows)==32
        summary = assess(rows)
        parts[name[:6]+'_'+role] = dict(rows=rows,summary=summary)
        print(name,role,{k:round(x,3) for k,x in summary['all']['scores'].items()},flush=True)
    paired = dict(measured='nearest',credit='pool',blend='pair')
    tests = {}
    for k,other in paired.items():
        old = [p['summary']['all']['scores'] for p in list(parts.values())[:-1]]
        new = parts['cl1184_full']['summary']['omit'][k]
        tests[k] = dict(transfer=all(new[b]>0 for b in ('nearest','anchor')),
                        historical=all(v[k]<min(v['nearest'],v['anchor']) for v in old),
                        motion=new[other]>0 and all(v[k]<v[other] for v in old))
    result = dict(parts=parts,tests=tests,cpu=process_time()-start,
                  pins={str(f.resolve().relative_to(Path.cwd())):sha256(f.read_bytes()).hexdigest() for f in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(tests,result['cpu'])


if __name__=='__main__':
    main()
