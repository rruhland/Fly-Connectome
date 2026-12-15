"""CL183. Independent camera and grip roster with CL182's fixed evaluation."""
from pathlib import Path
import sys
from time import process_time
import numpy as np
from . import fresh_jaws as job,jaw_games_score as score
from .fresh_jaws import ROOT,images,base,digest,_read
from .jaw_games_score import practice,fit,archive,_write


def report():
    sys.setrecursionlimit(5000)
    job.verify()
    files = {Path(o.__file__) for o in (job,images,base,score,archive,practice,fit,fit.previous,fit.drop,archive.audit)}
    pre,source = images.ROOT/'results.json',fit.drop.ROOT/'results.json'
    files.update((ROOT/'PROTOCOL.md',Path(__file__),pre,source,score.ROOT/'results.json'))
    for meta in (pre,score.ROOT/'results.json'):
        r = _read(meta)
        assert r['passed'] and all(digest(k)==v for k,v in r['pins'].items())
    past = _read(source)['rows']
    with job.study():
        _,anchor,records,cpu,commands = archive.catalog(files)
        start = process_time()
        camera = practice.reader(files)
        np.testing.assert_array_equal(camera.mask,anchor)
        _,initial = score.scenes(images.ROOT,camera,files)
        bank = {}
        for key in images.schedule():
            s,i = key
            src = ROOT/f'case-{s}/zero/direct/views-{i:02}.npz'
            with np.load(src) as f:
                bank[key] = [camera.decode(v) for v in f['rgb']]
        assert not {r['launch'] for r in past}&{r['launch'] for r in records.values()}
        panels = []
        for j in (1,2):
            examples = []
            for s,i in images.schedule():
                r = past[4*s+i]
                examples.append((initial[s,i][j],r['angles'][1],r['legal']))
            panels.append(score.panel(examples,{k:v[j] for k,v in bank.items()},
                                      {k:v[0] for k,v in bank.items()},records,anchor))
    return dict(panels=panels,passed=all(p['passed'] for p in panels),commands=commands,cpu=cpu+process_time()-start,
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    r = report()
    _write(ROOT/'results.json',r)
    print(r['passed'],r['cpu'],r['commands'])
    for p in r['panels']:
        print(p['passed'],p['locked'],p['continued'],p['acceleration'])
        for k,v in p['scores'].items():
            print(k,v['blocks'],v['openings'],v['total'],v['retention']['openings'],round(v['mae'],4),p['paired'][k])
