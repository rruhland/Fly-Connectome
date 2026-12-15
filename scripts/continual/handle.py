"""CL100. Measure the red blade relative to its own visible handle."""
from pathlib import Path
from time import process_time
import numpy as np
from scipy import ndimage
from . import view_offset_score as experiment,table_drop_score as drops
from .view_offset_score import prior,_read,_write,digest

ROOT = Path('artifacts/cl100_handle')
ROLES = ('warm','frozen','cold','wins','faults','reverse','axis','area')


def rays(mask):
    y,x = np.nonzero(mask)
    u = np.column_stack((x+.5-192.,y+.5-144.,np.full(len(x),prior.vision.v.cap.v.FOCAL)))
    inv = 1./np.linalg.norm(u,axis=1)
    return u*inv[:,None],inv**3


def axis(points,weights,center):
    tangent = points-(points@center)[:,None]*center
    return np.linalg.eigh((tangent.T*weights)@tangent)[1][:,-1]


def angle(u,v,n):
    a = np.arctan2(np.cross(u,v)@n,u@v)
    return float((a+np.pi/2)%np.pi-np.pi/2)


def describe(rgb):
    area = prior.key(rgb)
    if area is None:
        return [None]*3
    red = prior.vision.v.cap.red(rgb)
    p,w = rays(red)
    center = w@p
    center /= np.linalg.norm(center)
    long = axis(p,w,center)
    raw = angle(np.array([1.,0.,0.]),long,center)
    r,g,b = rgb.astype(float).transpose(2,0,1)
    brown = (r>36)&(g>=.65*r)&(g<=.9*r)&(b>=.43*r)&(b<=.64*r)
    labels,count = ndimage.label(brown)
    if not count:
        return [None,raw,area]
    selected = np.bincount(labels.ravel())[1:].argmax()+1
    handle = axis(*rays(labels==selected),center)
    return [angle(np.cross(handle,center),long,center),raw,area]


def recall(memory,x,col):
    if x[col] is None or not memory:
        return 'reset'
    matches = [(abs(z[col]-x[col]),y) for z,y in reversed(memory) if z[col] is not None]
    return prior.BY_VALUE[min(matches,key=lambda item:item[0])[1]] if matches else 'reset'


def play(role,xs,initial,traces):
    col = {'axis':1,'area':2}.get(role,0)
    memory = list(initial) if role in ('warm','frozen','axis','area') else []
    history = []
    for (a,i),x in zip(prior.ORDER,xs,strict=True):
        name = recall(memory,x,col)
        g = traces[a,i,name]
        update = None
        if role!='frozen' and x[col] is not None:
            update = prior.evidence(g,role)
            if update:
                memory.append((x,(-1 if role=='reverse' else 1)*update['value']))
        history.append(dict(slot=a,round=i,policy=name,score=g['returns'],opening=bool(g['returns']),write=update))
    return history,memory


def images(files):
    samples = []
    report = _read(prior.s.ROOT/'results.json')
    for a,i in prior.BLOCK:
        path = prior.job.live.folder(a,'carry')
        meta = path/'fixed.json'
        assert digest(meta)==report['pins'][str(meta)]
        src = path/f'fixed-{i:02}.json.gz'
        assert digest(src)==_read(meta)['files'][i]
        files.update([meta,src,path/f'grip-{i:02}.npz'])
        g = _read(src)
        v = prior.evidence(g,'warm')
        if v:
            samples.append((describe(prior.frame(path,i,g)),v['value']))
    traces,photos = {},{}
    for a in range(4):
        path = experiment.ROOT/f'views-{a}.json'
        files.add(path)
        assert all(digest(p)==h for p,h in _read(path)['pins'].items())
        with np.load(path.with_suffix('.npz')) as f:
            for i,frames in enumerate(f['rgb']):
                photos[a,i] = [describe(x) for x in frames]
        for name in ('reset','positive','negative'):
            folder = prior.job.folder(a,name)
            meta = folder/'fixed.json'
            files.add(meta)
            for i,h in enumerate(_read(meta)['files']):
                src = folder/f'fixed-{i:02}.json.gz'
                assert digest(src)==h
                traces[a,i,name] = _read(src)
    return samples,traces,photos


def probe(mem,images,table):
    before = [recall(mem,x,0) for x in table]
    choices = [recall(mem,x,0) for x in images]
    assert before==[recall(mem,x,0) for x in table]
    return choices


def run():
    start = process_time()
    files = {ROOT/'PROTOCOL.md',Path(__file__),prior.ROOT/'results.json',prior.s.ROOT/'results.json',
             experiment.ROOT/'results.json',drops.ROOT/'results.json'}
    files.update(Path(t.__file__) for t in (experiment,prior,prior.vision,prior.vision.v.cap,drops))
    for p in (prior.ROOT,experiment.ROOT):
        assert all(digest(k)==h for k,h in _read(p/'results.json')['pins'].items())
    samples,traces,photos = images(files)
    scenarios = {}
    expected = ['positive' if prior.job.ANGLES[a]>0 else 'negative' for a,i in prior.ORDER]
    reference = [traces[a,i,k]['returns'] for (a,i),k in zip(prior.ORDER,expected)]
    for name,schedule in experiment.SCHEDULES.items():
        stream = [photos[a,i][schedule[i]] for a,i in prior.ORDER]
        group = {}
        for role in ROLES:
            h,mem = play(role,stream,samples,traces)
            stat = experiment.panel(h)
            wrong = [i for i,(r,y) in enumerate(zip(h,expected)) if r['policy']!=y]
            displaced = [i for i,(r,y) in enumerate(zip(h,reference)) if r['score']<y]
            group[role] = dict(**stat,history=h,wrong=wrong,shorter=displaced)
        scenarios[name] = group
    old = drops.report()
    assert old==_read(drops.ROOT/'results.json')
    first = []
    for i in range(4):
        path = drops.ROOT/f'first-{i}.npz'
        files.add(path)
        with np.load(path) as f:
            first.append(describe(f['rgb']))
    actions = probe(samples,first,stream)
    valid = all(prior.job.FIXED.get(p)==row['direction']['amount'] for p,row in zip(actions,old['rows']))
    out = dict(scenarios=scenarios,samples=samples,angles=[photos[k] for k in prior.ORDER],drop=first,
               actions=actions,matched=valid,flights=old['stats']['direction']['flights'] if valid else None,
               cpu=process_time()-start,pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files})
    _write(ROOT/'results.json',out)
    for name,group in scenarios.items():
        print(name,[(k,16-len(v['wrong']),v['total'],v['zeros']) for k,v in group.items()])
    print(actions,valid,out['flights'],out['cpu'])


if __name__=='__main__':
    run()
