"""Can the learner combine its own successful movements and paid coaching?"""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import tt995_coached_field as B
from .tt4_transfer_trial import _read,_write,_hash

T,Y,U = B.T,B.Y,B.U
ROOT = Path('artifacts/tt996_mixed_memory')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = _read(B.PLAN)
    paid = []
    for b in _read(B.A.PLAN)['jobs']:
        for c in b['cases']:
            if c['paid']:
                paid.append([b['f'],b['j'],c['k']])
    assert len(paid)==28
    files = [Path(__file__),B.PLAN,B.ROOT/'summary.json',B.A.PLAN]
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    _write(PLAN,dict(pins=p['pins'],jobs=p['jobs'],lessons=p['lessons'],wins=paid,
        method='TT995 coaching alone improved the control by five, three '
        'above the historical player. Test one new learning source, the '
        '28 unusual paid TT957 movements of the player itself. Keep '
        'native public optical cues, remove body feedback from the '
        'awarded movement to train ten-command drives. Compare prior, '
        'fault-driven coaching only, own wins only and combined. '
        'Use the same archived TT969 camera histories and simulation. '
        'No additional teaching, no parameter selection.',
        gate='Combined needs >=2 additional returns over each source, '
        '>=5 over historical and no lost opening to transfer. Otherwise '
        'leave this memory combination.'))


def wins(m,rows):
    x,y = [],[]
    for f,j,k in rows:
        pt = _read(Path(f))['points'][j]
        assert pt['credit'][k]['legal']
        h = pt['windows'][k]['ticks'][6:]
        d = T.original(m,pt,k)[0]
        for i,r in enumerate(h[:min(15,max(0,len(h)-9))]):
            v = r['x']
            if v is not None and v[4]<-.85:
                x.append(v)
                y.append(d[i:i+10].ravel())
    return U.D.Q.project(np.array(x))/U.D.Q.SCALE,np.array(y)


def run():
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    t = process_time()
    m = Y.motor('early')
    x,y = B.lessons(m,p['lessons'])
    v,z = wins(m,p['wins'])
    fields = [B.insert(m.early,v,z),B.insert(m.early,np.vstack([v,x]),np.vstack([z,y]))]
    old = _read(B.ROOT/'summary.json')
    drives = []
    for b in p['jobs']:
        pt = _read(Path(b['f']))['points'][b['j']]
        for c in b['cases']:
            w = pt['windows'][c['k']]
            drives.append([B.drive(a,w) for a in fields])
    result = np.column_stack([np.array(old['result'])[:,1:3],B.Fast.evaluate('tt991',drives,1)]).astype(int)
    paid,opening = np.array(old['rows'],int).T
    totals = result.sum(0)
    lost = (paid*opening)@(1-result)
    stats = dict(totals=totals.tolist(),gains=((1-paid)@result).tolist(),losses=(paid@(1-result)).tolist(),
        opening=lost.tolist(),samples=[len(x),len(v)],cpu=process_time()-t,
        advance=bool(totals[3]>=max(paid.sum()+5,totals[1]+2,totals[2]+2) and lost[3]==0))
    print(stats)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),rows=old['rows'],result=result.tolist(),stats=stats))


if __name__=='__main__':
    globals()[sys.argv[1]]()
