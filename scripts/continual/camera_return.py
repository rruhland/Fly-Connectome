"""CL1256. Audit useful moments and an unannounced return to simulation."""
from copy import deepcopy
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from statistics import mean
import subprocess
from time import process_time

from . import camera_future_score as source,return_spot
from .camera_future_score import model

ROOT = Path('artifacts/cl1256_camera_return')


def moments(history,records):
    sets = dict(first=[],early=[],second=[],later_second=[])
    covered = []
    for (name,marks),r in zip(history,records,strict=True):
        assert name==r['id']
        spot = return_spot.Drop(return_spot.History())
        for m in marks:
            spot.observe(m.read,m.frame,m.gap,m.dx)
        low = spot.result.get('second_ms')
        rows = r['rows']
        hits = [v for v in rows if v['frame']==low]
        covered.append(dict(id=name,second=low,forecast=bool(hits)))
        sets['first'].extend(rows[:1])
        sets['early'].extend(v for v in rows if v['at']<=250.)
        sets['second'].extend(hits)
        if r['prior']:
            sets['later_second'].extend(hits)
    return dict(coverage=covered,**{k:dict(n=len(v),mae=model.summary(v)) for k,v in sets.items()})


def revisit(trained,sim):
    rows = []
    for g in range(4):
        h = list(source.simulation(source.PANEL/f'part-{g}.json.gz','balanced'))
        full = list(model.replay(h,deepcopy(trained)))
        rebase = list(model.replay(h,model.Learner(trained.online.weights())))
        for j,(r,b,c) in enumerate(zip(sim[8*g:8*g+8],full,rebase,strict=True)):
            assert r['id']==b['id']==c['id']
            for t,u,v in zip(r['rows'],b['rows'],c['rows'],strict=True):
                assert all(t[k]==u[k]==v[k] for k in ('frame','at','target'))
                predictions = dict(original=t['pred']['online'],retained=u['pred']['online'],reset=v['pred']['online'])
                rows.append(dict(room=g,offer=j,id=r['id'],frame=t['frame'],target=t['target'],pred=predictions))
    return rows


def stats(rows):
    def error(r,k,j):
        return abs(r['pred'][k][j]-r['target'][j])
    def mae(k,records):
        return [mean(error(r,k,j) for r in records) for j in (0,1)]
    result = {}
    for k in ('original','retained','reset'):
        a = mae(k,rows)
        rooms = [mae(k,[r for r in rows if r['room']==g]) for g in range(4) if any(r['room']==g for r in rows)]
        result[k] = dict(mae=a,rooms=rooms,room_ids=sorted({r['room'] for r in rows}))
        base = result['original']
        result[k].update(ratio=[v/b for v,b in zip(a,base['mae'],strict=True)],
                         worse=[sum(v[j]>b[j] for v,b in zip(rooms,base['rooms'],strict=True)) for j in (0,1)])
    return result


def main():
    start = process_time()
    parent = source.ROOT/'results.json'
    saved = json.loads(parent.read_text())
    raw = subprocess.check_output(['git','show',saved['source']])
    assert sha256(raw).hexdigest()==saved['sha256']
    history = list(model.read(StringIO(raw.decode('utf-8-sig'))))
    trained = model.Learner(json.loads(model.WEIGHTS.read_text())['weights'])
    desk = [dict(r,ordinal=i) for i,r in enumerate(model.replay(history,trained))]
    assert desk==saved['records']['desk']
    report = moments(history,desk)
    rows = revisit(trained,saved['records']['sim'])
    data = {k:stats([r for r in rows if bool(r['offer'])==later]) for k,later in [('first',False),('later',True)]}
    files = {parent,Path(__file__),Path(return_spot.__file__),ROOT/'PROTOCOL.md',*map(Path,saved['pins'])}
    result = dict(desk=report,stats=data,rows=rows,
                  pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files},
                  cpu=process_time()-start)
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    for k,v in report.items():
        if k!='coverage':
            print(k,v['n'],{m:[round(t,3) for t in a] for m,a in v['mae'].items()})
    for k,v in data.items():
        print(k,[(m,[round(t,3) for t in a['mae']],a['worse']) for m,a in v.items()])
    print(result['cpu'])


if __name__=='__main__':
    main()
