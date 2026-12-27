"""CL1681. Train and evaluate using public recordings and cached movements only."""
from hashlib import sha256
import gzip
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import face_stability as model, intercept_memory as memory, free_intercept
from .face_stability import ROOT

DATA = Path('artifacts')
SOURCES = [DATA/'cl488_fresh_revision/online/live-0.json.gz',
           DATA/'cl523_rolling_mode/rolling/live-0.json.gz',
           *(DATA/f'cl905_visual_prediction/play-3-{b}.json.gz' for b in range(8))]
BANK = DATA/'cl908_intercept_memory'
TRAIN = DATA/'cl651_fresh_motion/carry/live-3.json.gz'
HELD = DATA/'cl486_live_revision/online/live-0.json.gz'
LIMITS = DATA/'cl242_recall_games/motor.npz'
SHIFT = DATA/'cl159_signed_gap/observations.npz'
ROLES = ('original','steady','reversed')


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def read(path,files):
    files.add(path)
    with gzip.open(path,'rt') as f:
        data = json.load(f)
    assert all(digest(k)==v for k,v in data['pins'].items())
    return data


def ids(games):
    return {p['card']['id'] for g in games for p in g['points']}


def practice(files):
    """Reconstruct CL908 source groups and verify the key of every sibling."""
    refs, seen = [], set()
    for path in SOURCES:
        games = read(path,files)['games']
        seen |= ids(games)
        for game in games:
            public = [o for p in game['points'] for o in p['obs']]
            for request in game['requests']:
                refs.append((request['choice']['f'],public[request['tick']][3][:5]))
    assert len(refs)==277
    initial, keys, codes = [],[],[]
    for slot in range(4):
        src = BANK/f'train-{slot}.npz'
        meta = src.with_suffix('.json')
        files.update((src,meta))
        header = json.loads(meta.read_text())
        assert set(header['ids'])==seen and all(digest(k)==v for k,v in header['pins'].items())
        with np.load(src) as data:
            keys.append(data['keys'])
            codes.append(data['coordinates'])
        generated = []
        for i in range(slot,len(refs),4):
            f,ref = refs[i]
            rng = np.random.default_rng([908,i])
            generated.append(f)
            for _ in range(7):
                x = np.array(f)+rng.normal(size=6)*[.048,.033,.024,.18,.18,.22]
                x[2] = np.clip(x[2],.25,.665)
                generated.append(x)
            initial.extend([ref]*8)
        assert np.array_equal(generated,keys[-1])
    return np.vstack(keys), np.vstack(codes), np.array(initial), seen


def held(files):
    games = read(HELD,files)['games']
    queries,refs,identities,stamps = [],[],[],[]
    for slot in range(4):
        cards = read(BANK/f'case-{slot}.json.gz',files)['rows']
        for case in cards:
            j,k = case['game'],case['leg']
            game = games[j]
            point, = game['points']
            f = game['requests'][k]
            assert point['card']['id']==case['id'] and j%4==slot
            identities.append(dict(launch=case['id'],leg=k))
            queries.append(f['choice']['f'])
            refs.append(point['obs'][f['tick']][3][:5])
            stamps.append(case['integrated']['stamp'])
    assert len({(i['launch'],i['leg']) for i in identities})==93
    assert len(ids(games))==24 and sum(len(g['requests']) for g in games)==93
    return np.array(queries),np.array(refs),identities,stamps,ids(games)


def measures(m,base):
    d = model.difference(base,m)
    dv = abs(m['drive'][:,::2]-m['drive'][:,1:2])
    du = np.diff(m['rate'],axis=1)
    d.update(turn=model.turn_degrees(m),speed_span=dv.max(1),center_speed=m['drive'][:,1],
             clipped=m['excursion']>1.e-12, ceiling=np.max(abs(m['rate']),axis=(1,2))>=.8-1.e-12,
             variation=np.sum(abs(du),axis=(1,2)), protected=(d['position']<=.001)&(d['drive']<=.03),
             changed=d['edit']>1.e-10)
    return d


def summary(d):
    stats = {}
    for k,v in d.items():
        if v.dtype==bool:
            stats[k] = int(v.sum())
        else:
            stats[k] = dict(median=float(np.median(v)),p90=float(np.quantile(v,.9)),max=float(v.max()))
    return stats


def score(codes,f,refs,limits,kernel,arm,shift):
    movement = [model.movement(c,f,refs,limits,kernel,arm,shift) for c in codes]
    rows = {k:measures(m,movement[0]) for k,m in zip(ROLES,movement,strict=True)}
    old,edit,reverse = [rows[k]['turn'] for k in ROLES]
    stats = {k:summary(d) for k,d in rows.items()}
    stats.update(fraction_reduced=float(1.-np.median(edit)/np.median(old)),
                 smaller_than_old=int(sum(edit<old)), smaller_than_reverse=int(sum(edit<reverse)),
                 lower_than_both=int(sum(edit<np.minimum(old,reverse))),
                 passed=bool(np.median(edit)<=.8*np.median(old) and np.median(edit)<np.median(reverse)
                             and rows['steady']['protected'].mean()>=.90))
    return rows,stats


def fit(old,keys,refs,limits,h,arm,shift):
    edits, step = [],[]
    for a in range(0,len(keys),64):
        part = slice(a,a+64)
        change, weight = model.relabel(old[part],keys[part],refs[part],limits,h,arm,shift)
        edits.append(change)
        step.append(weight)
    delta = np.vstack(edits)
    codes = old,old+delta,old-delta
    rows,metrics = score(codes,keys,refs,limits,h,arm,shift)
    for k in ROLES:
        assert np.all(model.admissible(rows[k]))
    levels,counts = np.unique(np.concatenate(step),return_counts=True)
    metrics['scales'] = dict(zip(map(str,levels),counts.tolist(),strict=True))
    return codes,metrics


def retrieve(keys,banks,f,refs,limits,stamps):
    output = []
    for query in f:
        idx,w = memory.address(keys,query)
        output.append([w@book[idx] for book in banks])
    codes = np.array(output).transpose(1,0,2)
    for book in codes:
        t,rate,_ = model.decode(book,60*f[:,2],refs,limits)
        assert np.min(t)>=7.
        for k,(c,x,r) in enumerate(zip(book,f,refs,strict=True)):
            nominal = memory.decode(c,60*x[2],r,limits)
            assert np.array_equal(rate[k],nominal)
            if np.shares_memory(book,codes[0]):
                assert sha256(nominal.tobytes()).hexdigest()==stamps[k]
    assert np.array_equal(codes[1,:,10],codes[0,:,10])
    np.testing.assert_allclose(codes[1]+codes[2],2*codes[0],atol=1.e-13,rtol=0.)
    return codes


def run():
    from scripts.experimental import tt1065_rotary_transfer as body
    plan = ROOT/'PROTOCOL.md'
    assert digest(plan)==model.LOCK
    out, bank_out = ROOT/'results.json',ROOT/'edits.npz'
    if out.exists() or bank_out.exists():
        raise FileExistsError(ROOT)
    files = {plan,Path(__file__),body.MODEL,LIMITS,SHIFT}
    files.update(Path(m.__file__) for m in (body,model,memory,free_intercept))
    files.update(DATA.parent/f'scripts/continual/{name}.py' for name in
                 ('intercept_practice','velocity_window','intercept_memory_trials','rolling_cuts'))
    with np.load(LIMITS) as d:
        limits = d['limits'][:,:5]
    with np.load(SHIFT) as d:
        shift = d['shift']
    arm = body.Arm()
    keys,old,initial,seen = practice(files)
    train = read(TRAIN,files)['games']
    h,n = model.fit_response(train)
    f,refs,identities,stamps,test_ids = held(files)
    assert test_ids.isdisjoint(seen|ids(train))
    banks,metrics = fit(old,keys,initial,limits,h,arm,shift)
    codes = retrieve(keys,banks,f,refs,limits,stamps)
    panels = {}
    for name,kernel in [('filtered',h),('rigid',np.ones((5,1)))]:
        rows,stats = score(codes,f,refs,limits,kernel,arm,shift)
        panels[name] = stats
        for i,r in enumerate(identities):
            r[name] = {k:{field:v[i].item() for field,v in d.items()} for k,d in rows.items()}
        print(name,stats['fraction_reduced'],stats['steady']['protected'],stats['passed'])
    np.savez_compressed(bank_out,delta=banks[1]-old,filters=h)
    files.add(bank_out)
    pins = {str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files}
    data = dict(teaching_rows=len(keys),training_launches=len(seen),body_launches=len(ids(train)),
                body_windows=n,held_launches=len(test_ids),training=metrics,panels=panels,
                rows=identities,pins=pins,cpu=process_time())
    out.write_text(json.dumps(data,separators=(',',':'),allow_nan=False)+'\n')


if __name__=='__main__':
    run()
