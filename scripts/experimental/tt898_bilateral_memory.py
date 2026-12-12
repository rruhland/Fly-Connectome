"""Sequential insertion across sides with retention of earlier movement evidence."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import tt896_right_insertion as L
from .tt4_transfer_trial import _read,_write,_hash

T,W,D,V,U = L.T,L.W,L.D,L.V,L.U
ROOT = Path('artifacts/tt898_bilateral_memory')
PLAN = ROOT/'protocol.json'
ROLES = ('original','left','right','both','rotate')


def inputs():
    return [sorted(next(ROOT.parent.glob(name+'_*/')).glob(role+'-*.json.gz'))
        for name,role in [('tt859','carry'),('tt864','carry'),('tt877','prior'),('tt894','trio')]]


def lessons():
    return [sorted(next(ROOT.parent.glob(name+'_*/')).glob('example-*.json.gz'))
            for name in ('tt820','tt875')]


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists() and _read(L.ROOT/'summary.json')['both']
    p = _read(L.PLAN)['pins']
    files = [Path(__file__),L.PLAN,Path(L.__file__),L.ROOT/'summary.json']
    groups = inputs()
    assert list(map(len,groups))==[18,12,12,12]
    for group in groups+lessons():
        files.extend(group)
    p.update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    _write(PLAN,dict(pins=p,roles=ROLES,groups=[[str(f) for f in g] for g in groups],
        method='Measure additive memory before any native deployment. '
        'Start with TT848. Add 9 left demos from TT820 and 7 from TT875. '
        'Then append the 14 TT893 real right demos, once apiece, to all '
        'three local regressions. Compare each acquisition alone and '
        'rotated labels within side. Score TT859, TT864 and TT877 prior '
        'ordinary left cues and TT894 ordinary right, excluding historical '
        'specialist and slow use. TT896 known. Fixed optical rehearsal. '
        'Verify all right original and right-only grades exactly. '
        'No later outcomes feed the models or TT892.',
        gate='Require left baseline agreement >=85%. Left lessons need >=4 '
        'net gains with <=2 lost wins on left, gains in at least two '
        'cohorts, better than rotated and right-only. To test bilateral '
        'acquisition, full must also keep each trained side within one '
        'legal of its own single-side memory, beat rotated and original on '
        'both sides, and not lose an opening. Stop failed additions.'))


def left(m):
    for group in lessons():
        for f in group:
            z = _read(f)
            if z['case']['projected']>=-.3 or not z['replay']['legal']:
                continue
            h = z['history']
            d = D.T.P.encode(h[13:34],z['tape'][:20],m.actor.gain)
            yield np.array([v['x'] for v in h[14:25]]),d,z['case']['paid']


def shuffled(l):
    return [(v[0],l[j-1][1],v[2]) for j,v in enumerate(l)]


def models():
    m = L.H.R.T.X.M.Motor()
    a,b = list(left(m)),list(L.lessons(m))
    assert (len(a),len(b))==(16,14)
    return [m,L.extend(m,a),L.extend(m,b),L.extend(m,a+b),L.extend(m,shuffled(a)+shuffled(b))]


def stream(p):
    for n,group in enumerate(p['groups']):
        for i,f in enumerate(group):
            pt = _read(Path(f))['point']
            for k,(w,c) in enumerate(zip(pt['windows'],pt['credit'],strict=True)):
                x = w['ticks'][0]['x']
                selected = L.H.R.right(x) if n==3 else W.cue(x)
                e = c['eligibility']
                if not selected or not e or e.get('slow') or (e.get('route') or {}).get('use'):
                    continue
                yield dict(n=n,i=i,k=k,first=k==0,paid=c['legal'],lateral=True),w['pre']+w['ticks'][:11]


def run():
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    now = process_time()
    bank = models()
    U.E.F.compiled()
    U.init()
    check = {(r['i'],r['k']):r['grades'] for r in _read(L.ROOT/'summary.json')['rows']}
    rows = []
    for r,h in stream(p):
        grades = [V.A.grade(bank[0],h,D.drive(n,h)) for n in bank]
        if r['n']==3:
            old = check.pop((r['i'],r['k']))
            assert (old[0],old[3])==(grades[0],grades[2])
        rows.append(dict(r,grades=grades))
    assert not check
    s = [V.A.R.stats([r for r in rows if r['n']==i]) for i in range(4)]
    a = V.A.R.stats([r for r in rows if r['n']!=3])
    b = s[3]
    y = a['legal']
    first = (a['agree']>=.85*a['n'] and y[1]>=y[0]+4 and a['lost'][1]<=2 and
             sum(v['legal'][1]>v['legal'][0] for v in s[:3])>=2 and y[1]>max(y[2],y[4]))
    def retained(v,j):
        q = v['legal']
        return q[3]>=q[j]-1 and q[3]>max(q[0],q[4]) and not v['opening'][3]
    both = first and retained(a,1) and retained(b,2)
    print(a,b,first,both)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),rows=rows,panels=s,left=a,right=b,
        first=first,advance=both,cpu=process_time()-now))


if __name__=='__main__':
    globals()[sys.argv[1]]()
