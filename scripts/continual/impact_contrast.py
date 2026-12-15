"""CL200. Decompose differences in measured departure, diagnostic only."""
from pathlib import Path
from time import process_time
import numpy as np
from .choice_limits import loader,motor,digest,_read,_write
from . import exit_signal as flight

ROOT = Path('artifacts/cl200_impact_contrast')
GAIN = 1.935


def load():
    d,b,_,files = loader.load(motor)
    src = loader.prior.source.archive.ROOT/'results.json'
    assert all(digest(k)==h for k,h in _read(src)['pins'].items())
    files.update([src,Path(__file__),ROOT/'PROTOCOL.md'])
    merge = {k:np.concatenate([b[k],d[k][:,1:3]],axis=1)
             for k in ('pre','u','outcome','approach','exit')}
    return d,b,merge,files


def dot(a,b):
    return (a*b).sum(-1,keepdims=True)


def norm(a):
    return np.linalg.norm(a,axis=-1)


def measurements(m):
    p,a = m['pre'],m['approach']
    face = a[...,7:10]
    r = p[...,:3]-a[...,4:7]
    face = face*np.sign(dot(face,r))
    height = dot(face,r)
    tangent = r-height*face
    arm = tangent+.006*face
    angular,center = p[...,9:12],p[...,12:15]
    velocity = center+np.cross(angular,arm)
    hit = (a[...,18]==1)&(m['exit'][...,1]==1)
    np.testing.assert_allclose(velocity[hit],p[...,6:9][hit],atol=1.e-10)
    incoming,out = p[...,3:6],m['exit'][...,2:5]
    relative = velocity-incoming
    closing = dot(face,relative)
    prior = incoming+GAIN*closing*face
    phase = 480*(.026-height)/np.maximum(.1,closing)
    error = dot(out-prior,face)
    return dict(face=face,arm=arm,angular=angular,center=center,relative=relative,
                incoming=incoming,out=out,rest=out-prior,radius=norm(tangent),
                phase=phase,closing=closing,error=error,hit=hit)


def pieces(a,b):
    """Exact midpoint product rule. First split projection, then rotation."""
    def avg(k):
        return .5*(a[k]+b[k])
    def gap(k):
        return a[k]-b[k]
    def project(s,v):
        return GAIN*s['face']*dot(s['face'],v)
    def both(v):
        return .5*(project(a,v)+project(b,v))
    terms = dict(face=project(a,avg('relative'))-project(b,avg('relative')),
                 center=both(gap('center')),angular=both(np.cross(gap('angular'),avg('arm'))),
                 point=both(np.cross(avg('angular'),gap('arm'))),
                 incoming=gap('incoming')-both(gap('incoming')),rest=gap('rest'))
    np.testing.assert_allclose(sum(terms.values()),gap('out'),atol=1.e-10)
    return terms


def contrast(s,indices,launch):
    i,j,k = indices
    rows,n = np.unique(i,return_counts=True)
    if not len(i):
        return dict(n=0,pairs=0)
    weight = 1./(len(rows)*n[np.searchsorted(rows,i)])
    a,b = ({key:v[i,l] for key,v in s.items()} for l in (j,k))
    diff = a['out']-b['out']
    energy = weight@norm(diff)**2
    terms = pieces(a,b)
    return dict(n=len(rows),pairs=len(i),launches=len(set(launch[i])),index=rows.tolist(),
                rms=float(np.sqrt(energy)),delta=(weight@diff).tolist(),
                lever_mm=float(1000*weight@norm(a['arm']-b['arm'])),
                radius_mm=[float(1000*weight@v['radius']) for v in (a,b)],
                residual_normal=[float(weight@abs(v['error'][:,0])) for v in (a,b)],
                shares={k:float(weight@dot(v,diff)[:,0]/energy) for k,v in terms.items()},
                means={k:(weight@v).tolist() for k,v in terms.items()})


def phase_test(s,practice,test):
    def inputs(mask):
        c,z = s['closing'][mask],s['phase'][mask]
        return np.c_[np.ones(len(c)),c,z,z*z],s['error'][mask,0]
    x,y = inputs(practice)
    u,v = inputs(test)
    errors = []
    for count in (2,4):
        beta = np.linalg.lstsq(x[:,:count],y,rcond=None)[0]
        errors.append(float(np.median(abs(v-u[:,:count]@beta))))
    return dict(n=len(u),phase=np.percentile(u[:,2],[0,50,100]).tolist(),
                median=errors,pass_phase=bool(errors[1]<=.8*errors[0]))


def report():
    start = process_time()
    d,b,m,files = load()
    coef = Path('artifacts/cl171_pan_authority/results.json')
    drag = _read(coef)['groups'][0]['drag']
    files.update([coef,Path(flight.__file__)])
    s = measurements(m)
    valid = s['hit']
    interior = valid&(s['radius']<.070)
    y = m['outcome'][...,0]
    pred = np.zeros_like(y)
    for i,j in zip(*np.where(valid)):
        e = m['exit'][i,j]
        pred[i,j] = e[3]>0 and flight.kind(flight.project(np.r_[e[5:8],e[2:5]],drag=drag))=='in'
    practice = d['panel']==0
    panels = []
    for select in (practice,~practice&(b['group']==0),~practice&(b['group']==1)):
        mask = select[:,None]&valid
        p = dict(n=int(select.sum()),contacts=int(mask.sum()),legal=int(y[select].sum()),
                 missing_fault=int((~y[select]&~valid[select]).sum()),
                 missing_win=int((y[select]&~valid[select]).sum()),
                 projection_correct=int(((pred==y)&mask).sum()),
                 phase=phase_test(s,practice[:,None]&interior,select[:,None]&interior))
        i,j,k = np.where((mask&y)[:,:,None]&(mask&~y)[:,None,:])
        same = np.max(abs(m['u'][i,j,:14]-m['u'][i,k,:14]),axis=(1,2))<1.e-10
        for name,f in [('all',np.ones_like(j,bool)),('inside',interior[i,j]&interior[i,k]),('same',same)]:
            p[name] = contrast(s,(i[f],j[f],k[f]),b['launch'])
        panels.append(p)
    advance = [key for key in panels[0]['all']['shares'] if key!='rest' and
               all(p['all']['n']>=10 and p['all']['shares'][key]>=.3 for p in panels[1:])]
    return dict(panels=panels,advance=advance,phase=all(p['phase']['pass_phase'] for p in panels[1:]),
                cpu=process_time()-start,pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    r = report()
    _write(ROOT/'results.json',r)
    print(r['advance'],r['phase'],r['cpu'])
    for p in r['panels']:
        print({k:v for k,v in p.items() if k not in ('all','inside','same')})
        for k in ('all','inside','same'):
            t = p[k]
            print(k,t['n'],t['pairs'],t.get('launches'),t.get('shares'),t.get('delta'))
