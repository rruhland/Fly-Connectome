"""CL758. Compare current-interval predictions before the next sensor reading."""
from hashlib import sha256
import json
from statistics import mean
import subprocess
import sys
from time import process_time
import numpy as np
from . import table_tool as study, face_response as audit, repeat_settling as paired

ROOT=study.ROOT
MODELS=('encoder','reset','recall','rotated','mean')


def blocks():
    data=[]
    hashes={}
    for i in range(4):
        p=ROOT/f'part-{i}.json.gz'
        block=study.play.read(p)
        assert block['source']==sha256(study.source(i).read_bytes()).hexdigest()
        hashes[str(p)]=sha256(p.read_bytes()).hexdigest()
        for t,row in zip(block['records'],study.play.read(study.source(i))['rows'][:8],strict=True):
            assert (t['id'],t['leg'])==(row['id'],row['leg'])
            assert [v['u'] for v in t['reads']]==[u[1:4] for u in study.commands(row)]
        data.append([t['reads'] for t in block['records']])
    return data,hashes


def offers():
    rows=[]
    hashes={}
    for directory in (paired.ROOT,paired.previous.ROOT):
        expected=json.loads((directory/'results.json').read_text())['hashes']
        for i in range(4):
            p=directory/f'part-{i}.json.gz'
            hashes[str(p)]=sha256(p.read_bytes()).hexdigest()
            assert hashes[str(p)]==expected[str(p)]
            rows.extend(r for r in study.play.read(p) if r['role']=='center' and r.get('kind','single')=='single')
    assert len(rows)==len({(r['seed'],r['flex']) for r in rows})==48
    return sorted(rows,key=lambda r:(r['seed'],r['flex'])),hashes


def score(row,forecast,target):
    start=next(i for i,t in enumerate(row['trace']) if any(t['issued'][1:4]))
    x=[int(np.ceil(h['time']*30-1.e-9))+14 for h in row['contacts'][1:3]]
    assert len(x)==2 and start<=x[0]<x[1]<len(forecast)
    actual=[a['speed']*1000 for a in row['contacts'][1:3]]
    record=dict(seed=row['seed'],flex=row['flex'],swap=row['swap'],mode=row['mode'],
                actual=actual,prob=[forecast[j]['prob'] for j in x])
    for k in MODELS:
        pred=[v[k] for v in forecast]
        record[k]=dict(full=mean(abs(a-b) for a,b in zip(pred[start:],target[start:],strict=True)),
                       second=abs(pred[x[0]]-actual[0]),third=abs(pred[x[1]]-actual[1]),
                       predicted=[pred[j] for j in x])
        record[k]['pair']=(record[k]['second']+record[k]['third'])/2
    return record


def summarize(records):
    def group(rows):
        return {k:{t:mean(r[k][t] for r in rows) for t in ['second','third','pair','full']} for k in MODELS}
    scores={'all':group(records),'rigid':group([r for r in records if not r['flex']]),
            'flex':group([r for r in records if r['flex']])}
    trim={}
    for k in MODELS:
        delta=[sum(r[k]['pair']-r['recall']['pair'] for r in records if r['seed']==s)
               for s in sorted({r['seed'] for r in records})]
        trim[k]=(sum(delta)-max(delta))/(len(records)-2)
    a=scores['all']
    b=scores['rigid']
    passed=(all(a['recall']['pair']<=.9*a[k]['pair'] for k in ('encoder','rotated','reset'))
            and all(trim[k]>0 for k in MODELS if k!='recall')
            and b['recall']['pair']-b['encoder']['pair']<=10)
    return scores,trim,passed


def forecast(data,batches):
    return json.loads(subprocess.check_output(['node','scripts/continual/table_tool.cjs'],
        input=json.dumps(dict(blocks=data,bouts=batches),allow_nan=False),text=True))


def fit():
    data,_=blocks()
    prior=forecast(data,[])['bank']
    (ROOT/'prior.json').write_text(json.dumps(prior,indent=2)+'\n')


def main():
    start=process_time()
    data,training=blocks()
    rows,sources=offers()
    batches=[audit.packets(r)[:76] for r in rows]
    response=forecast(data,batches)
    assert response['bank']==json.loads((ROOT/'prior.json').read_text())
    records=[]
    with study.play.engine('crossing_room') as step:
        for row,forecast in zip(rows,response['pred'],strict=True):
            # Exact reissue through 2 seconds. Later trajectory is irrelevant to these targets.
            y=truth(row,step)
            records.append(score(row,forecast,y))
    scores,trim,passed=summarize(records)
    for k,s in scores.items():
        print(k,{m:np.round(list(v.values()),2).tolist() for m,v in s.items()})
    print('Bank',np.round(response['bank'],2),'Trim',trim,'Pass',passed)
    result=dict(scores=scores,trim=trim,passed=passed,bank=response['bank'],training=training,
                hashes=sources,records=records)
    (ROOT/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print('Python CPU',process_time()-start)


def truth(row,step):
    world=study.play.desk.World(audit.first_repeat.rig_for(row['mode'],row['flex'])[0],row['seed'],'drop')
    if row['swap']:
        world.flex.omega*=1.27
    y=[]
    init=dict(sign=row['sign'],swap=row['swap'])
    for j,r in enumerate(row['trace'][:76]):
        out=step(init if not j else None,r['issued'])
        assert r['measured']==out['measured']
        z=world.rig.face(world.frames[-1])[2]
        world.advance(r['i'],out['steps'])
        y.append((world.rig.face(world.frames[-1])[2]-z)*30000)
    assert row['contacts'][:3]==world.hits[:3]
    return y


if __name__=='__main__':
    fit() if sys.argv[1:]==['fit'] else main()
