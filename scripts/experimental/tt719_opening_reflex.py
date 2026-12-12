"""Historical native opening test of the shared motor policy trained on TT678 alone."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import numpy as np
from . import tt716_shared_reflex as T, tt595_live_course as L
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json
from .tt_rally_credit import rally_outcomes

M,B,V = T.M,T.H.B,T.V
A,S,O,N = B.A,B.S,B.O,B.N
ROOT = Path('artifacts/tt719_opening_reflex')
PLAN = ROOT/'protocol.json'
FIRST = 48


def source(i):
    return L.destination('live',i,'carry')


def opening(i):
    s = _read(source(i))
    assert s['complete'] and s['i']==i and s['protocol']==_hash(L.PLAN)
    j,p = next((j,p) for j,p in enumerate(s['points']) if rally_outcomes(p['events']))
    assert p['opening_count']==0
    return j,p


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    T.check()
    d = L.check()['decks']['learning']
    ids = {c['id'] for c in d['assessment']}|set(d['continuation_ids'])
    prior = _read(M.F.PLAN)
    b = _read(M.F.B.INDEX)['rows']
    old = {g['id'] for g in prior['games']}|{b[i][k] for i in prior['use'] for k in ('parent','id')}
    old.update(r['case'][k] for r in _read(T.P.R.BANK)['rows'] for k in ('parent','id'))
    for root in (M.ROOT,T.H.V.ROOT):
        e = _read(root/'protocol.json')['deck']
        old.update([c['id'] for c in e['assessment']]+e['continuation_ids'])
    assert not ids.intersection(old)
    files = [Path(__file__),Path(T.__file__),Path(N.__file__),Path(O.__file__),Path(M.__file__),
             T.TRAIN,T.PLAN,L.PLAN,M.BANK,M.F.MODEL,M.C.S.MODEL,
             *[source(i) for i in range(L.PRACTICE)]]
    assert L.PRACTICE==168
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='TT595 historical first 48 learning starts in order. First actual received ball only. '
        'TT595 carry uses TT553 until its first paid return. Check exact commands with live optical '
        'observations through the shared TT708 decision at cue +10. Apply ordinary drive or TT716 '
        'prior trained on TT678, on predicted rim only. Prior chosen after retrospective nominal '
        'comparisons. No TT708 adaptation or further tuning. Follow actual encoder feedback for '
        'ten controls and hold to the award. Reissue all changed outcomes and every active baseline '
        'tape. Compare TT553 archived opening and actual income. Never learn on this set during test.',
        gate='Extend to the remaining 120 iff at least two net opening gains vs drive in first 48, '
        'no more than one spoiled win and >=stock. Over all 168 require at least six net gains '
        'vs drive, more gains than losses separately on the remaining starts and >=stock. '
        'Short branches, no fresh streaks or certification.'))


def check():
    p = _read(PLAN)
    assert all(_hash(Path(k))==h for k,h in p['pins'].items())


def shift(model,w,matrix):
    x,q,prev,ref = [np.array(w[k]) for k in ('x','q','prev','ref')]
    s = M.F.B.body(q,prev,ref)
    d = np.array(w['drive'])
    z = V.projection(model,s[None,:],x[None,:],d.reshape(1,50))
    return float(z[0,4]),T.emit(T.encode(z)[0],matrix[None,:,:],model.actor.gain)[0]


def test_opening(model,matrix,i):
    j,p = opening(i)
    a,(wide,rig,stride,lo,hi) = S.M.WORLD[0]
    a.launch(p['shot'],card=p['card'])
    a.partner.reset(seed=p['card']['seed'])
    eye = A.roi.observer(rig,a.control_dt,False,wide)
    player = M.Player(model,M.Memory('drive'))
    ref = np.array(_read(S.C.NEAR.source.PLAN)['ready'])
    obs = []
    for t,sent in enumerate(p['actions']):
        q = a.joints.copy()
        _,x,_,_,_ = eye.step(t,wide,q)
        obs.append(dict(x=x.tolist() if x is not None else None,q=q.tolist(),ref=ref.tolist()))
        u = player.command(x,q,ref,stride,lo,hi)
        if player.windows and 'drive' in player.windows[-1]:
            break
        assert sent==u.tolist(),(i,j,t)
        done,cap,_ = O.advance(a,u)
        assert not done and not cap
        ref = np.clip(ref+stride*u,lo,hi)
    else:
        raise ValueError('no eligible opening')
    w, = player.windows
    assert t==w['t']+10 and t>=24
    radius,delta = shift(model,w,matrix)
    rim = radius>=.06
    state = O.save(a)
    offer = p['placements']['delivered'][0]
    key = A.receipts.arrival(p['events'],offer)
    case = dict(id=p['card']['id'],parent=i,leg=0,point=j,arrival=key,origin=str(source(i)),
                width=p['card']['exposure'],paid=rally_outcomes(p['events'])[0]['legal'])
    h = obs[-25:]
    drive = np.array(w['drive'])
    base = N.execute(case,state,h,drive,model.actor,rim)
    assert base['tape'][0]==u.tolist()
    proposed = N.execute(case,state,h,drive+delta,model.actor,True) if rim else base
    return dict(case=case,history=h,prefix=digest_json(p['actions'][:t]),onset=w['t'],
                radius=radius,rim=rim,base=base,reflex=proposed)


def path(i):
    return ROOT/f'opening-{i:03}.json.gz'


def run(part,extend):
    check()
    if extend:
        assert _read(ROOT/'pilot.json')['advance']
    S.C.worker([part])
    with np.load(M.BANK) as z:
        model = M.Model(z)
    w = np.array(_read(T.TRAIN)['w'][1])
    for i in range((FIRST if extend else 0)+part,L.PRACTICE if extend else FIRST,4):
        f = path(i)
        if f.exists():
            assert _read(f)['protocol']==_hash(PLAN)
            continue
        start = process_time()
        with patch.object(S.M.C.core,'draw',A.DRAW),S.C.NEAR.local.partner.enabled([]):
            row = test_opening(model,w,i)
        _write(f,dict(row,protocol=_hash(PLAN),cpu=process_time()-start))
        print(i,row['rim'],row['base']['legal'],row['reflex']['legal'],flush=True)


def stats(rows):
    y = np.array([[v['case']['paid'],v['base']['legal'],v['reflex']['legal']] for v in rows])
    a,b,c = y.T
    return dict(n=len(rows),stock=int(sum(a)),drive=int(sum(b)),reflex=int(sum(c)),
                saves=int(sum(c&~b)),losses=int(sum(b&~c)),flagged=sum(v['rim'] for v in rows),
                flagged_legal=y[[v['rim'] for v in rows]].sum(0).tolist(),
                cpu=sum(v['cpu'] for v in rows))


def report(extend):
    check()
    n = L.PRACTICE if extend else FIRST
    rows = [_read(path(i)) for i in range(n)]
    assert len({r['case']['arrival'] for r in rows})==n
    for i,v in enumerate(rows):
        assert v['protocol']==_hash(PLAN) and v['case']['parent']==i
        if v['rim']:
            assert v['base']['replayed'] and v['reflex']['replayed']
        else:
            assert v['reflex']==v['base']
    full = stats(rows)
    later = stats(rows[FIRST:]) if extend else None
    delta = full['saves']-full['losses']
    advance = full['reflex']>=full['stock'] and (delta>=6 and later['saves']>later['losses']
                 if extend else delta>=2 and full['losses']<=1)
    print(full,later,advance)
    _write(ROOT/('summary.json' if extend else 'pilot.json'),dict(protocol=_hash(PLAN),stats=full,
        later=later,advance=advance,files=[_hash(path(i)) for i in range(n)]))


if __name__=='__main__':
    cmd = sys.argv[1]
    if cmd=='design':
        design()
    elif cmd in ('pilot','report'):
        report(cmd=='report')
    else:
        run(int(cmd),len(sys.argv)>2 and sys.argv[2]=='extend')
