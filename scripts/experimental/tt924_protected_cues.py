"""Can a public early cue safely retrieve a paired whole-stroke correction?"""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import tt922_mixed_coach as C,tt914_early_recovery as R,tt875_wide_faults as L,tt911_left_feedback as F
from .tt4_transfer_trial import _read,_write,_hash

W,V = F.Q.E.W,C.G.H
ROOT = Path('artifacts/tt924_protected_cues')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    groups = _read(F.PLAN)['groups']
    groups += [[str(V.path('paired',i)) for i in range(8)],
               [str(C.G.path('combined',i)) for i in C.G.INDICES]]
    files = [Path(__file__),F.PLAN,Path(W.__file__),Path(W.B.__file__),Path(W.B.B.Q.__file__)]
    files.extend(Path(f) for f in sum(groups,[]))
    for m in (C,R,L):
        files.extend([m.PLAN,m.ROOT/'summary.json',Path(m.__file__)])
        for i,h in enumerate(_read(m.ROOT/'summary.json')['files']):
            f = m.path(i)
            assert _hash(f)==h
            files.append(f)
    _write(PLAN,dict(groups=groups,pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='Precondition for constrained whole-stroke correction. '
        'Associate each actual teacher recovery in TT875, TT914 and TT922 '
        'with the public optical projection at onset. Preserve all earlier '
        'legal returns from TT911 source games plus TT910 paired and TT919 '
        'combined. In TT822 key coordinates each teacher sample owns '
        'a ball of radius equal to the distance to the closest protected '
        'success, open at the boundary. Nearest center breaks overlaps. '
        'Leave out whole launch ids across all sources. Assess risk on '
        'omitted successes and transfer to omitted coached saves before '
        'any actuator fitting. Historical sample. No fresh games.',
        gate='Require at least three omitted coached recoveries on distinct '
        'launches in the same group as the retrieved lesson (left or high) '
        'and zero omitted successful strokes in the region of that group. '
        'Stop if neither qualifies. Do not adjust radius or features.'))


def lessons():
    for m in (L,R,C):
        for i in range(len(_read(m.ROOT/'summary.json')['files'])):
            z = _read(m.path(i))
            if not z['replay']['legal']:
                continue
            c = z['case']
            x = z['history'][14]['x']
            f = c['origin']
            g = _read(Path(f))
            pt = g.get('points',[g.get('point')])[c.get('point',0)]
            assert pt['windows'][c['leg']]['ticks'][0]['x']==x and not pt['credit'][c['leg']]['legal']
            family = 'high' if m is R or c.get('high') else 'left' if W.cue(x) else 'other'
            if family!='other':
                yield (f,c.get('point',0),c['leg']),family


def samples(p):
    bank = dict(lessons())
    for n,group in enumerate(p['groups']):
        for f in group:
            g = _read(Path(f))
            for j,pt in enumerate(g.get('points',[g.get('point')])):
                for k,(w,c) in enumerate(zip(pt['windows'],pt['credit'],strict=True)):
                    x = w['ticks'][0]['x']
                    label = 'protected' if c['legal'] else bank.pop((f,j,k),None)
                    if label:
                        yield dict(n=n,id=pt['card']['id'],point=j,leg=k,label=label,key=W.key(x).tolist())
    assert not bank


def test(rows):
    keys = np.array([r['key'] for r in rows])
    ids = np.array([r['id'] for r in rows])
    legal = np.array([r['label']=='protected' for r in rows])
    starters = np.where(~legal)[0]
    d = np.linalg.norm(keys[starters,None]-keys,axis=2)
    for j,r in enumerate(rows):
        eligible = ids!=ids[j]
        radius = d[:,eligible&legal].min(axis=1)
        ok = (d[:,j]<radius)&eligible[starters]
        if np.any(ok):
            i = starters[np.argmin(np.where(ok,d[:,j],np.inf))]
            r['donor'] = int(i)
            r['choice'] = rows[i]['label']
    result = {}
    for family in ('left','high'):
        selected = [r for r in rows if r.get('choice')==family]
        ids = sorted({r['id'] for r in selected if r['label']==family})
        exposed = sum(r['label']=='protected' for r in selected)
        result[family] = dict(lessons=sum(r['label']==family for r in rows),retrieved=ids,
            exposed=exposed,advance=len(ids)>=3 and not exposed)
    return dict(groups=result,protected=int(sum(legal)))


def run():
    p = _read(PLAN)
    assert all(_hash(Path(f))==v for f,v in p['pins'].items())
    t = process_time()
    rows = list(samples(p))
    stats = test(rows)
    print(stats,flush=True)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),rows=rows,stats=stats,cpu=process_time()-t))


if __name__=='__main__':
    globals()[sys.argv[1]]()
