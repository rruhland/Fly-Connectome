"""CL1207. Compare virtual and recorded exchanges with identical command histories."""
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import subprocess
from time import process_time
import numpy as np
from . import response_spread as model,setup_review as tool
from .cross_axis import STEP

ROOT = Path('artifacts/cl1207_response_spread')
PLANT = Path(__file__).with_name('recall_plant.cjs')


def quantize(q):
    return np.floor(q/STEP+.5)*STEP


def replay(records):
    commands = []
    for _,tape in records:
        u = quantize(np.array([t[1] for t in tape]))
        commands.append(json.dumps(np.pad(u,((0,0),(1,1))).tolist()))
    out = subprocess.check_output(['node',str(PLANT)],input='\n'.join(commands)+'\n',text=True)
    for source,(key,tape) in zip(out.splitlines(),records,strict=True):
        q,u = (np.array([r[k] for r in tape]) for k in (2,1))
        positions = {k:np.array(v)[:,1:4] for k,v in json.loads(source).items()}
        yield key,tape,quantize(u),q,positions


def measure(samples,initial,mode,w=None):
    memory = tool.Memory(json.loads(json.dumps(initial)))
    events,trajectory = [],[]
    for key,tape,u,q,plants in samples:
        if mode=='real':
            y = q
        else:
            observation = plants[mode] if w is None else model.apply(w,u,plants['quiet'])
            y = np.round(quantize(observation),2)
        trajectory.extend(y[1:]-q[1:])
        rows = memory.follow([(r[0],r[1],tuple(v)) for r,v in zip(tape,y,strict=True)])
        for item,baseline in zip(tool.turns.events(key,rows),tool.turns.events(key,[
                dict(t,prediction=t['linear']) for t in rows]),strict=True):
            events.append(dict(item,linear=baseline['prediction']))
    def score(v):
        s = tool.turns.summary(v)['all']
        linear = np.mean([abs(t['change']-t['linear']) for t in v])
        return dict(s,linear=linear,benefit=linear-s['mae'],
                    material=sum(abs(round(e['change']/STEP))>=2 for e in v))
    turns = [(e['id'],e['interval'],e['axis'],int(np.sign(e['change']))) for e in events if e['actual']]
    return dict(all=score(events),trajectory=float(np.abs(trajectory).mean()),turns=turns,
                held=score([e for e in events if e['held']]),axes={
                a:score([e for e in events if e['axis']==a]) for a in tool.tool.logs.AXES})


def assess(samples,initial,models):
    results = {name:measure(samples,initial,name,w) for name,w in models.items()}
    target = results['real']
    def flat(v):
        return dict(error=v['all']['mae'],held=v['held']['mae'],benefit=v['all']['benefit'],
                    travel=v['trajectory'],joint_turns=len(v['turns']),
                    shared=len(set(v['turns'])&set(target['turns'])),extra=len(set(v['turns'])-set(target['turns'])))
    scores = {k:flat(v) for k,v in results.items()}
    for kind in ('local','cross'):
        family = [r for k,r in scores.items() if k.startswith(kind+'_')]
        scores[kind] = {key:float(np.mean([r[key] for r in family])) for key in family[0]}
    a,b = scores['real'],scores['quiet']
    checks = {k:dict(gaps=all(abs(c[j]-a[j])<abs(b[j]-a[j]) for j in ('error','held','benefit')),
                  travel=c['travel']<=b['travel'],timing=c['shared']>=b['shared'] and
                    (c['extra']<=b['extra'] or c['shared']>b['shared']))
              for k,c in scores.items() if k!='real'}
    return dict(results=results,scores=scores,checks=checks)


def main():
    start = process_time()
    source = ROOT.parent/'cl1203_setup_review/results.json'
    old = json.loads(source.read_text())
    files = {Path(__file__),Path(model.__file__),ROOT/'PROTOCOL.md',PLANT,source,*map(Path,old['pins'])}
    for name in ('repeat_settling','recorded_motion','lag_probe','delayed_contacts'):
        files.add(PLANT.with_name(name+'.cjs'))
    files.add(ROOT.parent/'cl696_desk_response/results.json')
    text = tool.tool.logs.recorded()
    assert sha256(text.encode()).hexdigest()==old['digest']
    tapes = list(replay(list(tool.tool.logs.read(StringIO(text)))))
    memory = tool.Memory()
    train = []
    models = dict(real=None,quiet=None,plus=None,minus=None)
    for key,tape,u,q,plants in tapes[:10]:
        memory.follow(tape)
        train.append((u,q,plants['quiet']))
        for name,local in [('local',True),('cross',False)]:
            models[f'{name}_{key}'] = model.fit(train[-1:],local)
    models['pooled'] = model.fit(train)
    report = {}
    for key,test in [('all',tapes[10:]),('omit56',[row for row in tapes[10:] if row[0]!='56'])]:
        info = assess(test,memory.save(),models)
        report[key] = info
        for name,t in info['scores'].items():
            if '_' not in name:
                print(key,name,*[round(float(x),5) for x in t.values()])
    assert report['all']['results']['real']['all']['mae']==old['forecast']['all']['mae']
    report.update(cpu=process_time()-start,digest=old['digest'],
                  pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(report,allow_nan=False)+'\n')
    print(report['cpu'])


if __name__=='__main__':
    main()
