"""CL1153. Compare lag filters on the same receipts at different time scales."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from time import process_time
import numpy as np

from . import position_response as prior

ROOT = Path('artifacts/cl1153_response_span')
PANEL = ROOT.parent/'cl1148_roll_grip'
CONTROL = ROOT.parent/'cl1152_level_transfer'
MODES = ('fixed','startup','online','span','generic','generic_span')
# Nominal differential at ready, degree increments to degrees and millimeters.
PROJECT = np.array([[1.,1.,1.],np.deg2rad([227.091386,112.848868,-1.771991]),prior.LEVER/30])
FIELDS = ('pitch','forward','height')


def design(u):
    # Encoder at t precedes the command at t.
    du = np.diff(u,axis=0,prepend=np.zeros((1,3)))
    return np.lib.stride_tricks.sliding_window_view(np.pad(du,((8,0),(0,0))),8,axis=0)[:-1,:,::-1]


def fit(x,q,initial,span=1,until=None):
    """Record posteriors as of each observation. Returned weights never see a later read."""
    p,w = map(lambda key:np.array(initial[key]),('P','mean'))
    out = np.empty((len(x),3,8))
    for i in range(len(x)):
        if i>=span and (until is None or i<until):
            rows = x[i-span+1:i+1].sum(axis=0)/np.sqrt(span)
            change = (q[i]-q[i-span])/np.sqrt(span)
            for j,h in enumerate(rows):
                if not h.any():
                    continue
                sl = slice(8*j,8*j+8)
                gain = p[:,sl]@h
                den = 1+h@gain[sl]
                w += gain*((change[j]-h@w[sl])/den)
                p -= np.outer(gain,gain)/den
        out[i] = w.reshape(3,8)
    return out


def data(history):
    rows,events,labels,predictions = [],[],[],[]
    for j,r in enumerate(history):
        prefix = r['warm']+r['idle']+r['prefix']['prep']
        labels.extend([(j,'prep')]*len(prefix))
        rows.extend(map(prior.readout,prefix))
        if not j:
            stop = len(rows)
        labels.extend([(j,'play')]*len(r['trace']))
        for t in r['trace']:
            predictions.append((len(rows),t['pred']))
            rows.append(prior.readout(t))
        # The evaluator alone knows contact time. Round to the nearest receipt.
        times = np.array([t['obs']['now'] for t in r['trace']])
        for number,contact in enumerate(r['contacts'][1:],2):
            stamp = contact['time']
            index = np.abs(times-stamp).argmin()
            if abs(times[index]-stamp)<=1/60+1e-9:
                events.append((len(rows)-len(times)+int(index),r['seed'],number))
    q,u = (np.array([r[k] for r in rows]) for k in ('q','u'))
    return q,u,stop,labels,predictions,events


def analyze(x,q,weights,labels,events):
    def score(errors):
        return {m:dict(zip(FIELDS,np.abs(e).mean(axis=0).tolist())) for m,e in errors.items()}
    summary = {}
    hits = []
    for n in (1,3,6):
        # All inputs are the same, including later commands. No parameter updates in the window.
        h = np.lib.stride_tricks.sliding_window_view(x[1:],n,axis=0).sum(axis=-1)
        active = np.lib.stride_tricks.sliding_window_view(x[1:].any(axis=(1,2)),n).any(axis=1)
        err = {m:((w[:-n]*h).sum(axis=2)-(q[n:]-q[:-n]))@PROJECT.T for m,w in weights.items()}
        valid = np.array([a==b for a,b in zip(labels,labels[n:])]) & active
        for stage in ('play','prep','first'):
            select = valid & [a==0 and b=='play' if stage=='first' else b==stage for a,b in labels[:-n]]
            if select.any():
                summary[f'{stage}{n}'] = dict(n=int(select.sum()),scores=score({m:v[select] for m,v in err.items()}))
        if n==3:
            for i,seed,num in events:
                if i>=n and valid[i-n]:
                    hits.append(dict(seed=seed,number=num,errors={m:v[i-n].tolist() for m,v in err.items()}))
            if hits:
                summary['contacts'] = dict(n=len(hits),scores=score({m:np.array([r['errors'][m] for r in hits]) for m in err}))
    return dict(summary=summary,hits=hits)


def run(q,u,stop,labels,predictions,events,priors,role=None):
    x = design(u)
    weights = {}
    for k in MODES:
        initial = priors['cold' if k.startswith('generic') else 'broad']
        weights[k] = fit(x,q,initial,3 if k.endswith('span') else 1,
                         0 if k=='fixed' else stop if k=='startup' else None)
    for i,p in predictions:
        pred = (weights[role][i-1]*x[i]).sum(axis=1)
        np.testing.assert_allclose(pred,p,atol=1e-9,rtol=0)
    return analyze(x,q,weights,labels,events)


def aggregate(sessions):
    out = {}
    for key in sessions[0]['summary']:
        parts = [s['summary'][key] for s in sessions if key in s['summary']]
        out[key] = dict(n=sum(p['n'] for p in parts),scores={m:{f:float(np.mean([p['scores'][m][f] for p in parts]))
                     for f in FIELDS} for m in MODES})
    return out


def main():
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',Path(prior.__file__),Path(prior.body.__file__),
             Path(prior.desk.__file__),prior.corrected.STATE,Path(__file__).with_name('action_identity.cjs')}
    arms = json.loads(prior.corrected.STATE.read_text())
    priors = {m:prior.body.prior(arms,m) for m in ('broad','cold')}
    studies = {}
    for folder,k,role in ((PANEL,'blade','online'),(CONTROL,'startup','startup')):
        sessions = []
        for g in range(4):
            path = folder/f'part-{g}.json.gz'
            files.add(path)
            history = [r for r in json.loads(gzip.decompress(path.read_bytes())) if r['role']==k]
            sessions.append(run(*data(history),priors,role))
        studies[k] = dict(sessions=sessions,all=aggregate(sessions))
    # Eight disjoint recordings. Blank the first row of every input history.
    # Fit without windows across trials by replaying each with its inherited posterior.
    recordings,_ = prior.desk.public_rows()
    chunks = [t for t,_ in recordings.values()]
    q = np.concatenate([t.encoder for t in chunks])
    x = np.concatenate([design(t.target) for t in chunks])
    labels = [(i,'play') for i,t in enumerate(chunks) for _ in t.ms]
    weights = {}
    for k in MODES:
        n = 3 if k.endswith('span') else 1
        initial = priors['cold' if k.startswith('generic') else 'broad']
        # A direct independent reconstruction skips all cross-file labels.
        prec = np.linalg.inv(initial['P'])
        rhs = prec@initial['mean']
        post = []
        for i in range(len(x)):
            if i>=n and labels[i]==labels[i-n] and k not in ('fixed','startup'):
                a = (np.eye(3)[:,:,None]*x[i-n+1:i+1].sum(axis=0)[:,None,:]).reshape(3,24)/np.sqrt(n)
                prec += a.T@a
                rhs += a.T@(q[i]-q[i-n])/np.sqrt(n)
            post.append(np.linalg.solve(prec,rhs).reshape(3,8))
        weights[k] = np.array(post)
    studies['desk'] = dict(all=analyze(x,q,weights,labels,[])['summary'])
    for name,s in studies.items():
        for window,row in s['all'].items():
            print(name,window,row['n'],*[k+str(np.round(list(row['scores'][k].values()),4)) for k in MODES[1:4]])
    improved = [field for field in FIELDS[:2] if all(
        s['all']['play3']['scores']['span'][field]<s['all']['play3']['scores']['online'][field]
        for s in studies.values())]
    public = prior.desk.PUBLIC
    result = dict(studies=studies,improved=improved,public=public,
                  sha=sha256(subprocess.check_output(['git','show',public])).hexdigest(),
                  pins={str(f.resolve().relative_to(Path.cwd())):prior.digest(f) for f in files},cpu=process_time()-start)
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(improved,result['cpu'])


if __name__=='__main__':
    main()
