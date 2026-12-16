"""CL323. Forecast the later public cue from earlier RGB evidence on other launches."""
from pathlib import Path
import numpy as np
from . import opponent_pixels_trials as job,recall_motor as motor
from .opponent_pixels_trials import ROOT,cue,eye,cap,digest,_read,_write

ROLES = ('combined','body_ball','shuffle','mean','crop')


def predict(x,y,z):
    if not len(y):
        return np.array([0.,1.1])
    mean = y.mean(0)
    if len(y)==1 or x is None:
        return mean
    # A unit of average feature variance per block. Scale uses previous inputs only.
    design,query = [],[]
    for block,test in zip(x,z,strict=True):
        center = block.mean(0)
        scale = np.maximum(block.std(0),.01)*np.sqrt(block.shape[1])
        design.append((block-center)/scale)
        query.append((test-center)/scale)
    train = np.column_stack(design)
    gram = train.T@train
    return mean+np.concatenate(query)@np.linalg.solve(gram+np.eye(len(gram)),train.T@(y-mean))


def decode(seq,k):
    x = [a[k] for a in seq]
    return eye.features(x)


def trials(files,records):
    player = motor.Motor(False)
    for r,p in cue.arrivals(files):
        key = r['launch'],r['leg']
        data = records.pop(key)
        t,k = data['receipt'],r['leg']
        assert data['panel']==r['panel'] and t==p['credit'][k-1]['t']+1
        assert all(0<t-a['t']<=6 for a in data['seq'])
        prior = {a:(b,c) for a,b,c,_ in p['windows'][k-1]['anticipation']}
        x,ref = prior[t-1]
        ball = np.r_[x,ref,np.subtract(x,prior[t-6][0])]
        normal,h = cap.index(p,k)
        target = player.observer.predict(*motor.cam.features(h['x']))[:2]
        yield dict(launch=key[0],leg=k,panel=r['panel'],low=r['low'],lead=normal-t,early=r['opponent']-t,
                   target=target,ball=ball,combined=decode(data['seq'],'full'),crop=decode(data['seq'],'roi'))


def forecasts(rows,i):
    row = rows[i]
    past = [a for a in rows[:i] if a['launch']!=row['launch']]
    y = np.asarray([a['target'] for a in past])
    x,z = [np.asarray([a['ball'] for a in past])],[row['ball']]
    out = dict(mean=predict(None,y,None),body_ball=predict(x,y,z))
    for role in ('combined','crop'):
        valid = [a for a in past if a[role] is not None]
        if row[role] is None or not valid:
            out[role] = out['body_ball']
            if role=='combined':
                out['shuffle'] = out[role]
            continue
        blocks = [np.stack([a[k] for a in valid]) for k in ('ball',role)]
        z = [row['ball'],row[role]]
        labels = np.stack([a['target'] for a in valid])
        out[role] = predict(blocks,labels,z)
        if role=='combined':
            blocks[1] = np.random.default_rng(323+i).permutation(blocks[1])
            out['shuffle'] = predict(blocks,labels,z)
    return out


def report():
    files = {ROOT/'PROTOCOL.md',motor.BANK,Path(__file__)}
    files.update(Path(m.__file__) for m in (eye,job,cue,cap,motor,motor.prior,motor.cam))
    cases = []
    cpu = 0.
    for slot in range(4):
        path = ROOT/f'case-{slot}.json.gz'
        files.add(path)
        d = _read(path)
        assert all(digest(k)==v for k,v in d['pins'].items())
        cases.extend(d['rows'])
        cpu += d['cpu']
    records = {(a['launch'],a['leg']):a for a in cases}
    rows = list(trials(files,records))
    assert len(rows)==len(cases)==85 and not records
    scored = []
    for i,r in enumerate(rows):
        forecasts_i = forecasts(rows,i)
        scored.append(dict(**{k:v for k,v in r.items() if k not in ('ball','target','combined','crop')},
           full=r['combined'] is not None,crop=r['crop'] is not None,truth=r['target'].tolist(),
           predictions={k:v.tolist() for k,v in forecasts_i.items()}))
    def summary(data):
        def errors(k):
            residual = np.array([np.subtract(r['predictions'][k],r['truth']) for r in data])
            return [float(np.linalg.norm(residual,axis=1).mean()),*np.abs(residual).mean(0).tolist()]
        return dict(n=len(data),launches=len(set(r['launch'] for r in data)),full=sum(r['full'] for r in data),
              crop=sum(r['crop'] for r in data),errors={k:errors(k) for k in ROLES},
              lead=np.percentile([r['lead'] for r in data],[0,50,100]).tolist(),
              early=np.percentile([r['early'] for r in data],[0,50,100]).tolist())
    groups = {k:summary([r for r in scored if filt(r)]) for k,filt in (
             ('all',lambda r:True),('A',lambda r:r['panel']==0),('B',lambda r:r['panel']==1),
             ('low',lambda r:r['low']),('first',lambda r:r['leg']==1),('later',lambda r:r['leg']>1))}
    frames = [r for d in cases for r in d['seq']]
    identical = sum(r['full']==r['roi'] for r in frames)
    cropped = sum(r['cropped'] for r in frames)
    timing = {k:np.percentile([r[k]/1e6 for r in frames],[50,99]).tolist() for k in ('read','capture')}
    e = groups['all']['errors']
    passed = (groups['all']['full']>=68 and groups['low']['full']>=9 and
              e['combined'][0]<min(.9*e['body_ball'][0],e['shuffle'][0],e['mean'][0]) and
              all(groups[k]['errors']['combined'][0]<groups[k]['errors']['body_ball'][0] for k in ('A','B','low')))
    return dict(groups=groups,identical=identical,cropped=cropped,cpu=cpu,passed=passed,timing=timing,rows=scored,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    r = report()
    _write(ROOT/'results.json',r)
    print(r['passed'],r['cpu'],r['timing'])
    for k,v in r['groups'].items():
        print(k,v['n'],v['full'],v['crop'],v['lead'],v['early'],np.round([z[0] for z in v['errors'].values()],4))
