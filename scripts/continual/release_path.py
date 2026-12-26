"""CL1342. Chronological approach and return error in held-radius coordinates."""
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean,median
import subprocess
from time import process_time

from . import desk_coverage as cover
from .desk_coverage import lens

ROOT = Path('artifacts/cl1342_release_path')
METHODS = ('zero','latest','mean')


def measure(seq):
    pair = lens.landmarks(seq)
    if not pair or not seq or seq[0].dx is None:
        return None
    dx = {p.frame:p.dx for p in seq}
    return dict(pair,activation=seq[0].dx,approach=dx[pair['first_ms']]-seq[0].dx,
                second=dx[pair['second_ms']])


def forecast(seq):
    past = []
    rows = []
    for key,marks in seq.items():
        current = marks[0].dx if marks else None
        bets = dict(zero=0.,latest=past[-1] if past else 0.,mean=mean(past) if past else 0.)
        label = measure(marks)
        r = dict(seed=key,prior=len(past),bets=bets,observed=label)
        if label:
            r['shift_error'] = {k:abs(v-label['drift_r']) for k,v in bets.items()}
            r['position_error'] = {k:abs(current+v-label['second']) for k,v in bets.items()}
            past.append(label['drift_r'])
        rows.append(r)
    return rows


def summarize(rows,real):
    valid = [r for r in rows if r['observed']]
    later = [r for r in valid if r['prior']]
    pairs = [r['observed'] for r in valid]
    def matches(ref,extra):
        return [r['seed'] for r in valid if cover.distance(ref,r['observed'])<=1+1.e-8
                and (not extra or abs(ref['approach']-r['observed']['approach'])<=.5+1.e-8)]
    links = {k:{r['seed']:matches(r['observed'],extra) for r in real if r['observed']}
             for k,extra in [('old',False),('both',True)]}
    return dict(n=len(rows),valid=len(valid),later=len(later),
                medians={k:median(p[k] for p in pairs) for k in
                         ('activation','approach','drift_r','second','rise_r','interval_ms')},
                inward_out=sum(p['approach']<0<p['drift_r'] for p in pairs),
                errors={x:{k:mean(r[x][k] for r in later) for k in METHODS}
                        for x in ('shift_error','position_error')},
                coverage={k:sum(bool(z) for z in v.values()) for k,v in links.items()},links=links)


def compare(raw):
    return forecast(cover.physical(raw))


def simulation(path):
    import gzip
    with gzip.open(path) as f:
        data = json.load(f)
    seq = {t['seed']:lens.sim_marks(t['detections']) for t in data if t['level'] is not None}
    assert len(seq)==8
    return forecast(seq)


def main():
    start = process_time()
    raw = subprocess.check_output(['git','show',lens.DESK])
    ref = compare(raw)
    rows = dict(desk=ref)
    files = {Path(__file__),Path(cover.__file__),Path(lens.__file__),ROOT/'PROTOCOL.md'}
    for key,folder in [('long','cl1336_changing_arm'),('short','cl1339_short_follow')]:
        base = ROOT.parent/folder
        paths = [base/'initial'/f'part-{g}.json.gz' for g in range(4)]
        files.update(paths)
        rows[key] = sum(map(simulation,paths),[])
    stats = {k:summarize(v,ref) for k,v in rows.items()}
    for k,v in stats.items():
        print(k,{i:j for i,j in v.items() if i!='links'})
    result = dict(rows=rows,stats=stats,source=lens.DESK,desk_hash=sha256(raw).hexdigest(),
                  pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in sorted(files)},cpu=process_time()-start)
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(result['cpu'])


if __name__=='__main__':
    main()
