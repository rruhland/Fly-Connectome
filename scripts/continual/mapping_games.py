"""CL196. Carry passive visual coordinate and learned gain into full game catalogs."""
from contextlib import nullcontext
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import visual_trial as source, fresh_jaws as fresh, jaw_games_score as games
from .visual_trial import agent,MODES,MOVES,PANELS,digest,_write,_read
from .jaw_games_score import archive,practice,fit

ROOT = Path('artifacts/cl196_mapping_games')
DATA = ROOT/'catalog.npz'
POLICIES = ('zero','one','six','wins','faults','raw','reverse','geometry','cold','continue')
NAMES = tuple(archive.OFFSETS)
OFFSETS = np.array(list(archive.OFFSETS.values()))
GAIN = agent.GAIN


def initial(files):
    d,images,_,models,pins = source.inputs()
    files.update(pins)
    files.update([source.DATA,source.ROOT/'checks.json'])
    assert all(digest(k)==v for k,v in _read(source.ROOT/'checks.json')['pins'].items())
    banks = {k:[] for k in ('one','six','wins','faults')}
    source_ids = set(d['launch'])
    training = source.old.s.load()[0]
    source_ids.update(training['launch'][source.old.g.PRACTICE])
    with np.load(source.DATA) as z:
        for name,ids in PANELS.items():
            actions = z[name+'_action']
            for j,(block,goals,slots,_) in enumerate(source.schedules(d['launch'][ids])):
                if j%2:
                    continue
                for role,mode in [('six','full'),('wins','wins'),('faults','faults')]:
                    prob = np.full((len(models[0]),7),1./7)
                    for t in np.flatnonzero(block==0):
                        i,s,g = ids[t],slots[t],goals[t]
                        p,q = models[0][:,i],models[1][:,i]
                        x = images[s,i]
                        a = agent.decide(mode,prob,p,q,x,g)
                        cmd = MOVES[a]+3
                        np.testing.assert_array_equal(cmd,actions[j,MODES.index(mode),t])
                        y = d['sides'][s,i,0,cmd]
                        prob = agent.update(mode,prob,p,q,x,g,a,y!=0,y==g)
                        if t==0 and role=='six':
                            banks['one'].append(prob)
                    banks[role].append(prob)
    return {k:np.vstack(v) for k,v in banks.items()},source_ids


def fit_angle():
    p = source.vision.rel.p
    area,angles = [],[]
    for i in range(3):
        with np.load(p.v.ROOT/f'images-{i}.npz') as a,np.load(p.ROOT/f'views-{i}.npz') as b:
            for j,masks in enumerate((a['masks'][61:148,0],b['masks'])):
                for mask in np.unpackbits(masks,axis=-1):
                    if not j:
                        area.append(p.describe(mask)[0])
                    rays,weight = fit.ray.rays(mask)
                    center = weight@rays
                    center /= np.linalg.norm(center)
                    angles.append(fit.ray.angle(np.array([1.,0.,0.]),fit.ray.axis(rays,weight,center),center))
    ranks = source.vision.rel.group(np.array(area))-1
    y = np.repeat(ranks.reshape(3,-1),2,axis=0).ravel()
    return np.linalg.lstsq(np.column_stack([np.ones(len(y)),angles]),y,rcond=None)[0]


def image_axis(camera,rgb,coef):
    raw = fit.prior.feature(rgb)
    planes = fit.edges(fit.previous.mask(rgb))
    if raw is None:
        raise ValueError('incomplete blade or gripper view')
    angle = raw if planes is None else fit.realigned(rgb,planes,camera.reference)
    return [coef[0]+coef[1]*angle,coef[0]+coef[1]*raw,camera.model.predict(angle)]


def catalog(second,files,coef):
    camera = practice.reader(files)
    if second:
        fresh.verify()
    with fresh.study() if second else nullcontext():
        _,anchor,records,_,commands = archive.catalog(files)
        np.testing.assert_array_equal(camera.mask,anchor)
        images,labels,launch = [],[],[]
        for s,i in games.old.schedule():
            if second:
                path = fresh.ROOT/f'case-{s}/zero/direct/views-{i:02}.npz'
                with np.load(path) as f:
                    rgb = f['rgb']
            else:
                path = games.ROOT/f'views-{s}.npz'
                meta = path.with_suffix('.json')
                files.update([path,meta])
                r = _read(meta)
                assert all(digest(k)==v for k,v in r['pins'].items())
                assert games.old.schedule()[r['indices'][i]]==(s,i)
                with np.load(path) as f:
                    rgb = f['rgb'][i]
            images.append([image_axis(camera,v,coef) for v in rgb])
            row = [records[(s,i),k] for k in NAMES]
            assert len({r['launch'] for r in row})==1
            launch.append(row[0]['launch'])
            labels.append([[r['legal'],r['total'],r['misses'],r['reading']] for r in row])
    out = dict(images=np.array(images),table=np.array(labels,float),launch=np.array(launch),commands=commands)
    assert out['images'].shape==(16,3,3)
    assert np.array_equal(out['table'][:,:,0],out['table'][:,:,1]>0)
    print(second,commands,flush=True)
    return out


def run():
    sys.setrecursionlimit(5000)
    start = process_time()
    files = {ROOT/'PROTOCOL.md',Path(__file__)}
    files.update(Path(m.__file__) for m in (source,agent,fresh,games,games.old,archive,practice,fit,fit.ray,
                 fit.previous,fit.prior,archive.audit))
    banks,used = initial(files)
    coef = fit_angle()
    records = []
    for second in (False,True):
        data = catalog(second,files,coef)
        assert used.isdisjoint(data['launch'])
        used.update(data['launch'])
        records.append(data)
    np.savez_compressed(DATA,**banks,coef=coef,**{k:np.stack([r[k] for r in records]) for k in records[0]})
    files.add(DATA)
    _write(ROOT/'checks.json',dict(cpu=process_time()-start,
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run()
