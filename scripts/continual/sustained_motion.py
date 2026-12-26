"""CL1176. Prospective flex forecasts and retrospective sustained-window audit."""
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
from time import process_time
import numpy as np

from . import play_settling as old, soft_mount as fresh, unfamiliar_settling as former
from . import remount_play as remount,alignment_share as share

ROOT = Path('artifacts/cl1176_sustained_motion')
LIMIT = 6
MODES = ('online','short','startup','first','rigid')
CASES = ((former,'nearest'),(remount,'wide'),(remount,'grip'),(share,'share'),
         (fresh,'wide'),(fresh,'anchor'),(fresh,'startup'))


def envelope(q,u,taps,model):
    """Nine future intervals at fixed target. The last read precedes the next write."""
    assert len(q)==len(u)+1 and len(u)>=8
    du = np.diff(np.array(u)[-8:],axis=0)[::-1]
    pending = np.zeros((9,3))
    for j in range(7):
        pending[j] = np.sum(taps[:,j+1:]*du[:7-j].T,axis=1)
    z = np.vstack((q,q[-1]+np.cumsum(pending,axis=0)))@old.test.hold.rates.LEVER
    ticks = (np.arange(len(z))-len(q)+1)/30
    times = np.arange(91)/300
    position = np.interp(times,ticks,z)
    if model and model['gain']:
        position += model['gain']*old.fit.signal(ticks,z,times,model['w'],model['d'])
    segment = np.abs(np.diff(position))
    windows = np.lib.stride_tricks.sliding_window_view(segment,30)[::10]
    return np.maximum(windows.sum(axis=1),windows.max(axis=1)*6)


def forecasts(history):
    models = old.history(history,history[0]['start_response'])
    taps = old.test.impulses(history[0]['warm'])
    for r,state in zip(history,models,strict=True):
        assert all(t['issued']==r['prefix']['origin'] for t in r['trace'][:15])
        prep = r['prefix']['prep']
        u = [t['issued'][1:4] for t in prep]
        q = [t['encoder'][1:4] for t in prep]
        values = {k:[] for k in MODES}
        for i,t in enumerate(r['trace'][:LIMIT+1]):
            assert t['i']==i-15 and not t['started']
            q.append(t['encoder'])
            for k,model in [('online',state['accumulate']),('startup',state['initial']),
                            ('first',state['first']),('rigid',None)]:
                y = envelope(q,u,taps,model)
                values[k].append(float(max(y)))
                if k=='online':
                    values['short'].append(float(y[0]))
                    assert abs(y[0]-old.test.risk(np.array(q),u,taps,model))<1e-8
            u.append(t['issued'][1:4])
        yield dict(seed=r['seed'],held=r['level'] is None,first=not r['offer'],values=values)


def decide(values):
    return next((i for i,x in enumerate(values) if x<=.5),None)


def grade(rows):
    def violation(row,i):
        return any(w['flag'] for w in row['actual'][i:])
    fixed = [[r['seed'] for r in rows if violation(r,i)] for i in range(LIMIT+1)]
    clean = next((j for j,v in enumerate(fixed) if not v),None)
    scores = {}
    for k in MODES:
        selected = [decide(r['values'][k]) for r in rows]
        delays = [LIMIT if i is None else i for i in selected]
        refused = [r['seed'] for r,i in zip(rows,selected) if i is None]
        at = [r['seed'] for r,i in zip(rows,selected) if i is not None and r['actual'][i]['flag']]
        late = [r['seed'] for r,i in zip(rows,selected) if i is not None and
                not r['actual'][i]['flag'] and violation(r,i)]
        errors = []
        for r in rows:
            risk = [max(w['path'],w['speed']/50) for w in r['actual']]
            errors.append(mean(abs(max(risk[j:j+7])-pred) for j,pred in enumerate(r['values'][k])))
        scores[k] = dict(delays=selected,ticks=mean(delays),refused=refused,at=at,late=late,
                         problems=len(refused)+len(at)+len(late),mae=mean(errors),
                         independent=mean(len(fixed[i]) for i in delays))
    a = scores['online']
    passed = (not a['problems'] and a['ticks']<2 and a['independent']>0 and
              (clean is None or a['ticks']<clean) and a['mae']<scores['startup']['mae'])
    return dict(n=len(rows),fixed=fixed,clean=clean,scores=scores,passed=passed)


def main():
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',Path(old.__file__),Path(old.test.__file__),Path(old.fit.__file__)}
    parts = {}
    for module,k in CASES:
        source = module.ROOT/'results.json'
        label = module.ROOT.name[:6]+'_'+k
        doc = json.loads(source.read_text())
        files.update([source,*map(Path,doc['pins'])])
        if module is former:
            truth = {r['seed']:r['actual'] for r in doc['rows']}
        else:
            truth = {r['seed']:r['recovery']['blade']['windows'] for r in doc['groups'][k]+doc['waits'][k]}
        rows = []
        for g in range(4):
            history = [r for r in old.sim.play.read(module.path(g)) if r['role']==k]
            for r in forecasts(history):
                rows.append(dict(r,actual=truth.pop(r['seed'])))
        assert not truth
        report = grade(rows)
        parts[label] = dict(summary=report,rows=rows)
        print(label,report['n'],list(map(len,report['fixed'])),report['passed'],
              {m:(round(v['ticks'],2),v['problems'],round(v['mae'],3),round(v['independent'],2))
               for m,v in report['scores'].items()},flush=True)
    result = dict(parts=parts,pins={str(f.resolve().relative_to(Path.cwd())):sha256(f.read_bytes()).hexdigest()
                                    for f in files},cpu=process_time()-start)
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(result['cpu'])


if __name__=='__main__':
    main()
