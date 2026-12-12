"""Live native opening comparison on TT595 historical assignments beyond TT719."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import numpy as np
from . import tt726_safe_mixture as L
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json
from .tt_rally_credit import rally_outcomes

T,J,M = L.T,L.T.J,L.T.M
N,O,A,S = J.N,J.O,J.A,J.S
ROOT = Path('artifacts/tt727_mixture_openings')
PLAN = ROOT/'protocol.json'
COHORT = range(48,96)


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    tables = L.check()
    J.check()
    src = L.ROOT/'summary.json'
    z = _read(src)
    assert z['results']['replicate'] and z['protocol']==_hash(L.PLAN)
    training = {v['arrival'] for group in tables.values() for v in group}
    rows = []
    for i in COHORT:
        j,p = J.opening(i)
        rows.append(dict(i=i,point=j,id=p['card']['id'],
                    arrival=A.receipts.arrival(p['events'],p['placements']['delivered'][0])))
    keys = {r['arrival'] for r in rows}
    assert len(keys)==len(rows) and not keys.intersection(training)
    files = [Path(__file__),Path(L.__file__),Path(J.__file__),Path(M.__file__),Path(N.__file__),
             Path(O.__file__),src,L.PLAN,J.PLAN,M.F.MODEL,M.BANK,*[J.source(i) for i in COHORT]]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        shift=z['final'],cases=rows,
        method='TT595 historical learning starts 48:96 in original order, beyond TT719. Compare '
        'archived TT553, unmodified TT708 fixed drive and TT726 final movement with TT723 '
        'separate original reference. Live camera and actual joint feedback throughout the approach '
        'and handoff. Ten TT655 feedback commands, then hold to award. First received ball only. '
        'Reissue all signed intervention suffixes. No fitting or counterfactual access in play.',
        gate='Require >=3 net rescues vs fixed drive with <=1 lost success, >=stock, plus equal '
        'incoming fingerprints and complete reissues. Report both widths. A frozen movement '
        'satisfying this is eligible for whole-game online work, not qualification.'))


def check():
    p = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p['pins'].items())
    return p


class Player(M.Player):
    def __init__(self,model,memory,shift):
        super().__init__(model,memory)
        self.shift = shift
        self.original_ref = None

    def command(self,x,q,ref,stride,lo,hi):
        # Let TT553 see its intended reference while the drive reads the actual body.
        at = self.tick-self.active['start'] if self.active else None
        prior = self.original_ref if at is not None and 0<at<10 else ref
        base = self.base.command
        def original(x,q,r,*args):
            return base(x,q,prior,*args)
        with patch.object(self.base,'command',original):
            u = super().command(x,q,ref,stride,lo,hi)
        if self.active is not None:
            j = self.tick-1-self.active['start']
            if 0<=j<10:
                self.original_ref = np.clip(prior+stride*u,lo,hi)
                u = np.r_[np.clip(u[:5]+self.shift[j],-.8,.8),u[5]]
        return u


def play(pt,key,model,shift):
    a,(wide,rig,stride,lo,hi) = S.M.WORLD[0]
    a.launch(pt['shot'],card=pt['card'])
    a.partner.reset(seed=pt['card']['seed'])
    eye = A.roi.observer(rig,a.control_dt,False,wide)
    player = Player(model,M.Memory('drive'),shift)
    ref = np.array(_read(S.C.NEAR.source.PLAN)['ready'])
    obs,commands = [],[]
    start = None
    for t,sent in enumerate(pt['actions']):
        q = a.joints.copy()
        _,x,_,_,_ = eye.step(t,wide,q)
        obs.append(dict(x=None if x is None else x.tolist(),q=q.tolist(),ref=ref.tolist()))
        u = player.command(x,q,ref,stride,lo,hi)
        if player.windows and start is None:
            start = t
            state = O.save(a)
        if start is None:
            assert u.tolist()==sent
        elif t==start+10:
            break
        else:
            commands.append(u.tolist())
            if not np.any(shift):
                assert u.tolist()==sent
        end,cap,_ = O.advance(a,u)
        assert not end and not cap
        ref = np.clip(ref+stride*u,lo,hi)
    assert start is not None and start>=14 and t==start+10
    w, = player.windows
    assert w['t']==start
    h = obs[-25:]
    case = dict(leg=0,arrival=key)
    out = N.execute(case,O.save(a),h,np.array(w['drive']),model.actor,False)
    assert out['tape'][0]==u.tolist()
    replay = O.branch(case,state,np.array(commands+out['tape']))
    assert (replay['legal'],replay['ticks'],replay['events'])==(out['legal'],10+out['ticks'],out['events'])
    return dict(out,history=h,onset=start,approach=commands,replayed=True,
                prefix=digest_json(pt['actions'][:start]))


def path(i):
    return ROOT/f'opening-{i:03}.json.gz'


def run(part):
    p = check()
    S.C.worker([part])
    with np.load(M.BANK) as z:
        model = M.Model(z)
    for c in p['cases'][part::4]:
        i = c['i']
        f = path(i)
        if f.exists():
            assert _read(f)['protocol']==_hash(PLAN)
            continue
        start = process_time()
        j,pt = J.opening(i)
        assert c['point']==j and c['id']==pt['card']['id']
        results = []
        for shift in (np.zeros((10,5)),np.array(p['shift'])):
            with patch.object(S.M.C.core,'draw',A.DRAW),S.C.NEAR.local.partner.enabled([]):
                results.append(play(pt,c['arrival'],model,shift))
        before,after = results
        assert before['history'][:15]==after['history'][:15] and before['prefix']==after['prefix']
        _write(f,dict(protocol=_hash(PLAN),case=c,stock=rally_outcomes(pt['events'])[0]['legal'],
                      width=pt['card']['exposure'],results=results,cpu=process_time()-start))
        print(i,[r['legal'] for r in results],flush=True)


def stats(rows):
    y = np.array([[v['stock']]+[r['legal'] for r in v['results']] for v in rows],bool)
    stock,base,active = y.T
    return dict(n=len(rows),legal=y.sum(0).tolist(),saves=int(sum(active&~base)),lost=int(sum(base&~active)))


def report():
    p = check()
    rows = [_read(path(i)) for i in COHORT]
    for r,c in zip(rows,p['cases'],strict=True):
        assert r['case']==c and r['protocol']==_hash(PLAN) and all(o['replayed'] for o in r['results'])
    z = stats(rows)
    a,b,d = z['legal']
    advance = d>=b+3 and d>=a and z['lost']<=1
    results = dict(overall=z,widths={w:stats([v for v in rows if v['width']==w]) for w in ('compact','lateral')},
                   advance=advance,cpu=sum(v['cpu'] for v in rows))
    print(results)
    _write(ROOT/'summary.json',dict(results=results,protocol=_hash(PLAN),files=[_hash(path(i)) for i in COHORT]))


if __name__=='__main__':
    cmd = sys.argv[1]
    globals()[cmd]() if cmd in ('design','report') else run(int(cmd))
