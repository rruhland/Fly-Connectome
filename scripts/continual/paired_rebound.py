"""CL1079. Correcting both sides of a moving contact from available observations."""
from pathlib import Path
import json
from statistics import mean
from time import process_time
import numpy as np
from . import paddle_crossing as seen,blade_sessions as first,unfamiliar_settling as second
from . import mode_play as tool,seen_contact as vision,rebound_power_score as rate
from .position_response import digest

ROOT = Path('artifacts/cl1079_paired_rebound')
MODES = ('original','speed','incoming','both','displaced')
G = -json.loads(vision.GRAVITY.read_text())['symmetric'][0][3]


def corrected(trace,model):
    e = trace[-1]['effect']
    cue = e['cue']
    origin = next(t['effect']['request']['time'] for t in reversed(trace[:-1])
                  if t['effect']['n']==0 and t['effect']['request'])
    j = int(np.floor(origin*30+.5))
    i = cue['index']
    assert j<i and i+1<len(trace)
    t = e['request']['time']-origin
    z = np.array([v['encoder'] for v in trace])@rate.LEVER*.001
    delta = np.convolve(np.diff(z,prepend=z[0]),tool.kernel(model))
    v = cue['speed']+15*(delta[i+1]-delta[i-1])
    down = .5*G*t-(z[i]+delta[i]-z[j])/t
    return float(v),float(down)


def forecast(trace,model,displaced):
    e = trace[-1]['effect']
    b = e['cue']
    ratio = b['ratio']
    old_v,old_d = b['speed'],-e['request']['incoming']
    v,d = corrected(trace,model)
    other = corrected(trace,displaced)
    pairs = [(old_v,old_d),(v,old_d),(old_v,d),(v,d),other]
    pred = {}
    for mode,(speed,incoming) in zip(MODES,pairs,strict=True):
        launch = speed+ratio*(speed+incoming)
        pred[mode] = dict(speed=speed,incoming=incoming,launch=launch,time=e['request']['time']+2*launch/G)
    assert abs(pred['original']['time']-b['time'])<1.e-9
    return pred


def evaluate(row,model,displaced):
    record = dict(seed=row['seed'],offer=row['offer'],cue=False,errors={})
    trace = row['trace']
    for j,t in enumerate(trace):
        e = t['effect']
        if e['n']==1 and e['cue'] and t['readout'] and not t['stopped']:
            break
    else:
        return record
    p = forecast(trace[:j+1],model,displaced)
    record.update(cue=True,index=j,pred=p)
    # Only after the prediction, score available contacts.
    contacts = row['contacts']
    if len(contacts)>1:
        actual = dict(launch=contacts[1]['outgoing'][2],speed=contacts[1]['speed'])
        if len(contacts)>2:
            actual['time'] = contacts[2]['time']+.5
        record['errors'] = {k:{f:1000*(v[f]-a) for f,a in actual.items()} for k,v in p.items()}
    return record


def summarize(rows):
    out = dict(n=len(rows),cues=sum(r['cue'] for r in rows))
    for field in ('launch','time','speed'):
        valid = [r['errors'] for r in rows if field in r['errors'].get('original',{})]
        out[field] = dict(n=len(valid),mae={k:mean(abs(r[k][field]) for r in valid) for k in MODES} if valid else {})
    return out


def better(score,field):
    v = score[field]['mae']
    return v['both']<min(v[k] for k in ('original','speed','incoming'))


def panel(m,role,files):
    groups = []
    for i in range(4):
        files.add(m.path(i))
        groups.append([r for r in first.sim.play.read(m.path(i)) if r['role']==role and r['level'] is not None])
    models = [v[0]['start_response'] for v in groups]
    rows = [dict(evaluate(r,models[g],models[(g+2)%4]),group=g) for g,v in enumerate(groups) for r in v]
    result = summarize(rows)
    return dict(rows=rows,overall=result,passed=all(better(result,f) for f in ('launch','time')),
                first=summarize([r for r in rows if not r['offer']]),
                groups=[summarize([r for r in rows if r['group']==g]) for g in range(4)])


def main():
    begin = process_time()
    files = {ROOT/'PROTOCOL.md',Path(__file__),vision.GRAVITY,Path(tool.__file__),Path(rate.__file__),
             Path(tool.fit.__file__),Path(first.sim.play.__file__)}
    audit = {k:panel(seen,k,files) for k in seen.ROLES}
    test = [panel(m,'nearest',files) for m in (first,second)]
    omitted = [summarize([r for i,p in enumerate(test) for r in p['rows'] if 4*i+r['group']!=j]) for j in range(8)]
    passed = all(p['passed'] for p in test) and all(s[f]['mae']['both']<s[f]['mae']['original']
                  for s in omitted for f in ('launch','time'))
    result = dict(audit=audit,test=test,omitted=omitted,passed=passed,pins={
        str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files},cpu=process_time()-begin)
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(passed,result['cpu'])
    for p in [*audit.values(),*test]:
        a = p['overall']
        print(a['n'],a['cues'],p['passed'],[(f,a[f]['n'],[round(v,2) for v in a[f]['mae'].values()])
              for f in ('launch','time','speed')])


if __name__=='__main__':
    main()
