"""Can a directed change in paddle pitch rescue fast wide returns?"""
from pathlib import Path
from time import process_time
import sys
import numpy as np

from . import tt754_tolerance_course as P
from .tt4_transfer_trial import _read,_write,_hash

L,U = P.L,P.L.U
ROOT = Path('artifacts/tt757_pitch_authority')
PLAN = ROOT/'protocol.json'
ANGLE = .04


def wide(x):
    time = (-1.53-x[1])/x[4]
    return 0.<60*time<=8.5 and abs(x[0]+time*x[3])>=.26


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    summary = P.ROOT/'summary.json'
    files = [Path(__file__),Path(P.__file__),Path(L.__file__),P.PLAN,summary,P.H.MODEL]
    for i,k in enumerate(_read(summary)['results']['frozen']['files']):
        f = P.ROOT/f'frozen-{i:02}.json.gz'
        assert _hash(f)==k
        files.append(f)
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='All TT754 fixed receipts with projected absolute x at -1.53m >=260mm and '
        '0 to 8.5 ticks remaining there. Exploratory after seeing native faults including '
        'five long. Nominal TT656 rehearsal from actual public packets. Request 40 mrad '
        'downward face rotation holding center at predicted contact +/-1 tick, box-limited '
        'as TT752. Apply after TT754 correction. Opposite sign control. Report all outcomes.',
        gate='For native follow-up require >=3 net saves over original with <=1 lost win '
        'and better than opposite. Report rehearsal sensitivity separately.'))


def tilt(m,t,path,angle):
    mat,_ = L.system(m,t,path)
    target = []
    for i in range(int(np.rint(t))-1,int(np.rint(t))+2):
        if 1<=i<=10:
            n = m.mapper.predict(path[i])[0,3:]
            # Target the normal facing the incoming ball (+y).
            dn = angle*np.array([0.,-n[2],n[1]])
            target.append(np.r_[np.zeros(3),.18*dn])
    u = L.bounded(mat,np.concatenate(target))
    return u.reshape(10,5)


def moves(m,x,q,prev,ref,d):
    _,t,path = m.predict(x,q,prev,ref,d)
    return np.stack([d,d+tilt(m,t,path,-ANGLE),d+tilt(m,t,path,ANGLE)])


def stats(y,actual):
    paid = y[:,:,1].astype(bool)
    gain = (paid&~paid[:,:1]).sum(0)
    lost = (~paid&paid[:,:1]).sum(0)
    wins = paid.sum(0)
    return dict(n=len(y),actual=int(actual.sum()),legal=wins.tolist(),saved=gain.tolist(),
        lost=lost.tolist(),rejects=int((actual&~paid[:,0]).sum()),missed=int((~actual&paid[:,0]).sum()),
        advance=bool(wins[1]>=wins[0]+3 and lost[1]<=1 and wins[1]>wins[2]))


def run():
    assert all(_hash(Path(f))==v for f,v in _read(PLAN)['pins'].items())
    m = P.Motor()
    U.E.F.compiled()
    U.init()
    start = process_time()
    rows = []
    for i in range(24):
        z = _read(P.ROOT/f'frozen-{i:02}.json.gz')
        for j,pt in enumerate(z['points']):
            for k,(w,c) in enumerate(zip(pt['windows'],pt['credit'],strict=True)):
                h = w['pre']+w['ticks'][:11]
                x = h[-1]['x']
                if not wide(x):
                    continue
                q,prev,ref = map(np.asarray,(h[-1]['q'],h[-2]['q'],h[-1]['ref']))
                d = m.policy.read(10,x)[0][10:]
                d,e = m.readout(P.Memory('frozen'),x,q,prev,ref,d)
                assert e==c['eligibility']
                y = moves(m,x,q,prev,ref,d)
                U.E.D.T.fast.load_state(U.T.grader,h,24)
                v = U.E.grade(U.T.grader,y,m.actor.gain,q,prev,ref,m.limits[0])
                rows.append(dict(key=[i,j,k],actual=c['legal'],grades=v.tolist()))
    s = stats(np.array([r['grades'] for r in rows]),np.array([r['actual'] for r in rows]))
    print(s,process_time()-start)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),roles=['fixed','down','up'],
                                   rows=rows,stats=s,cpu=process_time()-start))


if __name__=='__main__':
    {'design':design,'run':run}[sys.argv[1]]()
