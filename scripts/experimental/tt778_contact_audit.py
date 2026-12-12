"""Post hoc physical fault census and matched teacher movement diagnostic."""
from pathlib import Path
from time import process_time
import numpy as np
from . import tt778_short_teacher as J, tt395_optical_board as O
from .tt4_transfer_trial import _hash,_read,_write
from .tt19_view_full_game import digest_json


def collect():
    for i in range(24):
        _,g = J.L.resolve('carry',i)
        for j,p in enumerate(g['points']):
            for k,(w,a) in enumerate(zip(p['windows'],p['credit'],strict=True)):
                t = w['t']
                end = p['windows'][k+1]['t'] if k+1<len(p['windows']) else len(p['actions'])+1
                e = [f for f in p['events'] if t<=f['step']<end]
                h = next((f for f in e if f['kind']=='contact' and f['side']==1),None)
                s = next((f for f in e if f['kind']=='separation' and f['collider']=='learner_racket'),None)
                r = dict(game=i,point=j,leg=k,legal=a['legal'],hit=None,low=False,down=False)
                if h:
                    assert s and s['step']>=h['step']
                    dz = h['location'][2]-h['racket'][2]
                    r.update(hit=h['step']-t,height=dz,vz=s['velocity'][2],low=dz<=-.045,down=s['velocity'][2]<=0)
                yield r,w


def run():
    start = process_time()
    root = J.ROOT
    summary = _read(root/'summary.json')
    assert summary['protocol']==_hash(J.PLAN)
    assert all(_hash(Path(f))==v for f,v in _read(J.PLAN)['pins'].items())
    contacts = list(collect())
    poses = O.BodyMap()
    rows = []
    for i,digest in enumerate(summary['files']):
        f = root/f'lesson-{i:02}.json.gz'
        assert _hash(f)==digest
        z = _read(f)
        c = z['case']
        assert z['replay']['commands']==digest_json(z['tape'])
        (r,w), = [(r,w) for r,w in contacts if r['game']==c['parent'] and not r['legal']]
        assert (r['point'],r['leg'])==(c['point'],c['leg'])
        assert z['history'][:15]==w['pre']+w['ticks'][:1]
        hit = z['replay']['hit']
        hit = None if hit is None else hit-z['onset']
        last = min(hit or 34,r['hit'] or 34,len(w['ticks']),len(z['history'])-14)-1
        # Use only common pre-contact instants, never a later contact impulse.
        assert last>=10
        times = [6,10,last]
        def at(ticks):
            return poses.predict(np.array([ticks[v]['q'] for v in times]))
        prior,teacher = at(w['ticks']),at(z['history'][14:])
        change = 1000*(teacher[:,:3]-prior[:,:3])
        angle = np.arccos(np.clip(abs((teacher[:,3:]*prior[:,3:]).sum(1)),0.,1.))
        rows.append(dict(r,lesson=i,score=c['score'],exposure=c['exposure'],slow=c['slow'],
                         won=z['replay']['legal'],coach_hit=hit,times=times,
                         center_mm=change.tolist(),angle_rad=angle.tolist()))
    def counts(rows):
        return dict(n=len(rows),hits=sum(r['hit'] is not None for r in rows),
                    low=sum(r['low'] for r in rows),down=sum(r['down'] for r in rows))
    all_rows = [r for r,w in contacts]
    census = {k:counts([r for r in all_rows if r['legal']==v]) for k,v in [('paid',True),('fault',False)]}
    print(census)
    for r in rows:
        print(r['game'],r['score'],r['hit'],r['coach_hit'],r['down'],r['slow'],r['won'],
              np.rint(np.array(r['center_mm'])[:,2]).astype(int))
    saved = [r for r in rows if r['won']]
    d = np.array([r['center_mm'] for r in saved])
    motion = dict(median_z=np.median(d[:,:,2],axis=0).tolist(),
                  median_motion=np.median(np.linalg.norm(d,axis=2),axis=0).tolist(),
                  median_angle=np.median([r['angle_rad'] for r in saved],axis=0).tolist())
    print(motion)
    _write(root/'contact.json',dict(census=census,rows=rows,saved=motion,all_rows=all_rows,
          pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in
                (Path(__file__),O.MAP,Path(O.__file__),root/'summary.json',J.PLAN)},cpu=process_time()-start))


if __name__=='__main__':
    run()
