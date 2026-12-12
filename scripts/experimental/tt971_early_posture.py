"""Transfer a common observed recovery posture before the rival has hit."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import tt970_pose_coach as T
from .tt4_transfer_trial import _read,_write,_hash

S,D,A = T.S,T.D,T.A
ROOT = Path('artifacts/tt971_early_posture')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = _read(T.PLAN)
    s = _read(T.ROOT/'summary.json')
    assert not s['advance']
    source = ROOT.parent/'tt40/long-low-cad-clean-optical.json.gz'
    group = _read(source)['groups'][0]
    target = next(r['own_encoders'][:5] for r in group['frames'] if r['tick_from_fork']==30)
    cases = []
    files = [Path(__file__),source,T.PLAN,T.ROOT/'summary.json',Path(__file__).with_name('tt970_run.py')]
    for i,h in enumerate(s['files']):
        f = T.path(i)
        assert _hash(f)==h
        files.append(f)
        if not any(v['touch'] for v in _read(f)['history']):
            cases.append(i)
    assert cases==[1,3,7,8]
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    p.update(cases=cases,target=target,method='Four TT970 approaches '
        'without any trial contact all favored a forward reach. Test '
        'whether a common prior posture makes contact possible. Use '
        'the first TT40 CAD-clean demonstration after 30 preparatory '
        'controls as one fixed target. Move from the first visually '
        'outgoing packet of the previous stroke. At the TT967 fork '
        'repeat the identical TT970 teacher trials. Check actual '
        'physical receipt and native reward. Historical fault selection '
        'and teacher start use hindsight. No deployed planning.',
        gate='Require at least three contacts in search and at least '
        'two verified legal returns before considering an alternate '
        'recovery. No posture tuning.')
    _write(PLAN,p)


def path(i):
    return ROOT/f'case-{i:02}.json.gz'


def run(slot):
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    S.C.worker([slot])
    a,(_,_,stride,lo,hi) = S.M.WORLD[0]
    a.max_steps = 1000000
    ik = T.W.Faces(a)
    target = np.array(p['target'])
    for n,i in enumerate(p['cases']):
        if n%2!=slot:
            continue
        b = p['jobs'][i]
        f = path(i)
        if not f.exists():
            timer = process_time()
            pt = A.episode(b)
            k = b['k']
            z = _read(T.U.path(i))
            start = pt['windows'][k-1]['outgoing'][0][0]
            ref = np.array(_read(S.C.NEAR.source.PLAN)['ready'])
            with D.course(a),S.C.NEAR.local.partner.enabled([]):
                a.launch(pt['shot'],card=pt['card'])
                a.partner.reset(seed=pt['card']['seed'])
                posture = []
                for t,u in enumerate(pt['actions'][:z['start']]):
                    if t>=start:
                        u = np.r_[np.clip((target-ref[:5])/stride[:5],-.8,.8),0.]
                        posture.append(u.tolist())
                    end,cap,_ = A.O.advance(a,np.array(u))
                    assert not end and not cap
                    ref = np.clip(ref+stride*u,lo,hi)
                saved = A.O.save(a)
                q = a.joints.copy()
                r = T.search(a,ik,z,p['seed']+i)
                if 'tape' in r:
                    arrival = A.J.K.B.W.A.receipts.arrival(pt['events'],pt['placements']['delivered'][k])
                    r['confirm'] = A.O.branch(dict(leg=k,arrival=arrival),saved,np.array(r['tape']))
                _write(f,dict(protocol=_hash(PLAN),start=start,posture=posture,q=q.tolist(),
                               cpu=process_time()-timer,**r))
        r = _read(f)
        assert r['protocol']==_hash(PLAN)
        print(i,[z['touch'] for z in r['history']],r.get('confirm',{}).get('legal'),flush=True)


def report():
    files,touch,won = {},[],[]
    for i in _read(PLAN)['cases']:
        r = _read(path(i))
        assert r['protocol']==_hash(PLAN)
        files[str(i)] = _hash(path(i))
        if any(v['touch'] for v in r['history']):
            touch.append(i)
        if r.get('confirm',{}).get('legal'):
            won.append(i)
    print(touch,won)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),files=files,touch=touch,won=won,
           advance=len(touch)>=3 and len(won)>=2))


if __name__=='__main__':
    if sys.argv[1]=='run':
        run(int(sys.argv[2]))
    else:
        globals()[sys.argv[1]]()
