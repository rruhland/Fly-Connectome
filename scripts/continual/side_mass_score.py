"""CL1793. Compare projected-area checks without changing active controls."""
import json
from pathlib import Path

from . import side_mix_score as earlier
from .side_mass import ROOT,consistent
from .side_mass_images import cpu,digest,archive

ROLES = ('prior','rest','moving')


def test(record,memory,role):
    area = 1. if role=='rest' else memory['area']
    result = {}
    for k,z in record['evidence'].items():
        old = z['answers']['learn']
        keep = role=='prior' or consistent(old['mark'],record['radius'],area)
        result[k] = dict(answers={role:dict(mark=old['mark'] if keep else None,ms=old['ms'])})
    return dict(record,evidence=result)


def main():
    start = cpu()
    files = [Path(__file__),Path(earlier.__file__)]
    summaries = {k:[] for k in ROLES}
    time = 0.
    for i in range(28):
        src = archive.ROOT/f'replay-{i}.json'
        new = ROOT/f'areas-{i}.json'
        files.extend((src,new))
        a,b = [json.loads(p.read_bytes()) for p in (src,new)]
        assert all(digest(k)==v for k,v in b['pins'].items())
        time += b['cpu']
        for j,(r,m) in enumerate(zip(a['records'],b['records'],strict=True)):
            assert m['t']==r['stamp']
            for k in ROLES:
                summaries[k].append(dict(test(r,m,k),i=i,frame=j,seed=a['seed'],memory=m))
    result = {}
    for role,rows in summaries.items():
        d = earlier.report(rows,role)
        others = earlier.summarize([r for r in rows if r['i']<24 and r['raw'] is None and r['frame']!=1],role)
        d['other_losses'] = others
        d['advance'] = d['passive'] and not sum(others['impostors'].values()) and (
                       others['accepted']==others['correct'])
        result[role] = d
        print(role,d['advance'],d['lost'],others)
    payload = dict(data=result,cpu=time+cpu()-start,
        pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files})
    with (ROOT/'results.json').open('x') as out:
        out.write(json.dumps(payload,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
