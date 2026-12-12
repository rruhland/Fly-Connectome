"""Repair the TT1005 known false negative in TT1080 by issuing at +10 exactly."""
from pathlib import Path
import sys
from time import process_time

import numpy as np

from . import tt1080_shifted_movements as A
from .tt4_transfer_trial import _read, _write, _hash

X = A.X
ROOT = Path('artifacts/tt1081_late_cut')
PLAN = ROOT/'protocol.json'
CASE = ROOT/'replacement.npz'
INDEX = 26


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    with np.load(A.F.FIXTURE) as f, np.load(X.B.T.RECORD) as g:
        assert np.where(f['legal']!=g['legal'])[0].tolist()==[INDEX]
    with np.load(A.DATA) as h:
        assert h['index'][h['paid']!=h['center'][:,0]].tolist()==[INDEX]
    paths = [Path(__file__),A.PLAN,A.DATA,A.ROOT/'summary.json',X.B.T.RECORD,
             Path(X.F.H.A.O.__file__)]
    _write(PLAN,dict(index=INDEX,pins={str(p.resolve().relative_to(Path.cwd())):_hash(p) for p in paths},
        method='The unique TT1080 failed reference is also the pre-existing TT1005 '
        'and TT1035 award disagreement on the unchanged original. Restore the exact '
        'TT969 launch and play the physical archive through +10 for that case only. '
        'Keep the same drive, basis, shifts, sampling procedure and gates. No fitting '
        'before the original reference awards all match. Preserve the earlier failure.'))


def replacement():
    with np.load(CASE) as f:
        cut = X.F._Cut(f['state'],bool(f['received']),
                       tuple(f[k] for k in ('gain','q','prev','ref','stride')))
    return cut


def data():
    with np.load(A.DATA) as f:
        d = dict(f)
    with np.load(CASE) as f:
        i = np.flatnonzero(d['index']==INDEX).item()
        for label in ('screen','center'):
            d[label][i] = f[label]
        d['audit'] = np.vstack([d['audit'][d['audit'][:,0]!=INDEX],f['audit']])
    return d


def late(d):
    return np.pad(d[:,4:14],((0,0),(0,22),(0,0)))


def run():
    for path in (PLAN,A.PLAN):
        assert all(_hash(Path(k))==v for k,v in _read(path)['pins'].items())
    begin = process_time()
    key,_ = A.featuresources()[INDEX]
    f,j,k = key
    p = A.games(A.T)[key]
    pt = _read(Path(f))['points'][j]
    a = X.F._world(0)
    with np.load(A.DATA) as r:
        i = np.flatnonzero(r['index']==INDEX).item()
        coeff,xy = r['coeff'][i],r['xy']
    gain,_,_,_,stride = X.F._tt991_cuts()[INDEX].args
    mid = len(xy)//2
    X.compiled()
    d = late(A.drives(np.zeros((4,5)),p,coeff))
    audit = []
    with X.F.H.U.Y.course(a),X.F.H.S.C.NEAR.local.partner.enabled([]):
        a.launch(pt['shot'],card=pt['card'])
        a.partner.reset(seed=pt['card']['seed'])
        t = pt['windows'][k]['t']+10
        for u in pt['actions'][:t]:
            end,cap,_ = X.F.H.A.O.advance(a,np.asarray(u))
            assert not end and not cap
        q,prev,ref = (np.asarray(p[name]) for name in ('q','prev','ref'))
        np.testing.assert_array_equal(q,a.joints)
        args = gain,q,prev,ref,stride
        env = X.F._env(a)
        cut = X.F._Cut.capture(a,args)
        screen = X.measure(env,args,d,xy)[:,:,0]>0
        center = X.reference(env,args,d,xy[mid])['legal']
        off = np.argwhere(screen & (np.arange(len(xy))!=mid))
        for b,h in np.random.default_rng(8100).permutation(off)[:6]:
            y = X.reference(env,args,d[b:b+1],xy[h])['legal'][0]
            audit.append([INDEX,b,h,int(y)])
    np.savez_compressed(CASE,state=cut.state,received=cut.received,gain=gain,q=q,prev=prev,ref=ref,
                        stride=stride,screen=screen,center=center,audit=np.array(audit).reshape(-1,4))
    full = data()
    actual = full['center']
    y = full['screen']
    pred = y[:,:,mid]
    offwin = int(full['audit'][:,-1].sum())
    checked = actual.size+len(full['audit'])
    agreement = ((pred==actual).sum()+offwin)/checked
    precision = ((pred&actual).sum()+offwin)/(pred.sum()+len(full['audit']))
    same = actual[:,0]==full['paid']
    rescues = ~actual[:,0]&actual.any(1)
    s = dict(protocol=_hash(PLAN),cut=_hash(CASE),roots=len(y),
             launches=len(set(full['launch'])),labels=y.size,checked=checked,
             extra_audit=len(full['audit']),offwin=offwin,agreement=float(agreement),
             precision=float(precision),archive_agreement=int(same.sum()),
             center_wins=int(actual.sum()),shifted_wins=int(y.sum()),paid=int(full['paid'].sum()),
             center_rescues=int(rescues.sum()),shift_only=int((~actual.any(1)&y.any((1,2))).sum()),
             advance=bool(same.all() and agreement>=.95 and precision>=.95 and rescues.sum()>=6),
             cpu=process_time()-begin)
    _write(ROOT/'summary.json',s)
    print(s)


if __name__=='__main__':
    for mode in sys.argv[1:]:
        globals()[mode]()
