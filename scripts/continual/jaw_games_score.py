"""CL182. Distinct launch and tool sets with action-dependent opening feedback."""
from pathlib import Path
import sys
from time import process_time
import numpy as np
from . import jaw_games as job, jaw_score as practice
from .jaw_games import ROOT,old,archive,_read,_write,digest
from .jaw_score import fit

ROLES = ('carry','locked','cold','reset','geometry','frozen','last','local','wins','faults','zero','shuffle')


def select(memory,cue):
    v = 0. if memory.role=='zero' else memory.predict(cue)
    offsets = archive.OFFSETS
    return min(offsets,key=lambda k:(abs(v-offsets[k]),abs(offsets[k]))),v


def play(role,anchor,examples,inputs,nominal,records):
    def fresh():
        return fit.Memory(role,anchor,seed=182000)
    mem = fresh()
    if role not in ('cold','reset','zero'):
        for cue,reading,legal in examples:
            mem.observe(cue,reading,legal)
    def act(key,cue):
        name,v = select(mem,cue)
        return dict(**records[key,name],move=name,estimate=v)
    events,probes = [],[]
    seq = old.schedule()
    for i,key in enumerate(seq):
        if role=='reset' and i%4==0:
            mem = fresh()
        event = act(key,inputs[key])
        events.append(event)
        if i<15:
            nxt = seq[i+1]
            assert key[0]!=nxt[0]
            before = select(mem,inputs[nxt])[0]
        if role not in ('locked','zero'):
            mem.observe(inputs[key],event['reading'],event['legal'])
        if i<15 and role=='carry':
            after = select(mem,inputs[nxt])[0]
            probes.append(dict(before=before,after=after))
    # Counterfactual outcomes are accessed only after memory and decisions are fixed.
    for i,p in enumerate(probes):
        future = events[i+1]
        assert future['move']==p['after']
        p['net'] = int(future['legal'])-int(records[seq[i+1],p['before']]['legal'])
    retention = [act(key,nominal[key]) for key in seq]
    errors = [v['estimate']-archive.job.TOOLS[s] for v,(s,_) in zip(events,seq,strict=True)]
    return dict(**archive.summarize(events,None),probes=probes,mae=fit.previous.mae(errors),
                retention=archive.summarize(retention,None))


def scenes(root,camera,files):
    cpu,bank = 0.,{}
    for slot in range(4):
        meta = root/f'views-{slot}.json'
        src = meta.with_suffix('.npz')
        files.update((meta,src))
        m = _read(meta)
        assert all(digest(k)==v for k,v in m['pins'].items())
        cpu += m['cpu']
        with np.load(src) as f:
            for i,group in enumerate(f['rgb']):
                assert old.schedule()[m['indices'][i]]==(slot,i)
                bank[slot,i] = [camera.decode(v) for v in group]
    return cpu,bank


def panel(example,views,nominal,records,anchor):
    scores = {r:play(r,anchor,example,views,nominal,records) for r in ROLES}
    c = scores['carry']
    def gate(role):
        a = scores[role]
        f = scores['frozen']
        return (a['openings']>=f['openings']+2 and a['openings']>max(scores[k]['openings'] for k in ('local','last'))
                and a['total']>=f['total'] and archive.contrast(a['retention'],f['retention'])['lost']==0)
    return dict(scores=scores,passed=gate('carry'),locked=gate('locked'),
                acceleration=c['blocks'][0]>scores['cold']['blocks'][0],
                continued=c['openings']>scores['locked']['openings'],
                paired={r:archive.contrast(c,v) for r,v in scores.items()})


def report():
    sys.setrecursionlimit(5000)
    files = {Path(o.__file__) for o in (archive,archive.job,old,job,fit,practice,fit.previous,fit.drop)}
    pre,source = old.ROOT/'results.json',fit.drop.ROOT/'results.json'
    files.update((ROOT/'PROTOCOL.md',Path(__file__),pre,source,archive.ROOT/'results.json'))
    assert _read(pre)['passed'] and all(digest(k)==v for k,v in _read(pre)['pins'].items())
    past = _read(source)['rows']
    _,anchor,records,_,commands = archive.catalog(files)
    assert not {r['launch'] for r in past}&{r['launch'] for r in records.values()}
    start = process_time()
    camera = practice.reader(files)
    np.testing.assert_array_equal(camera.mask,anchor)
    _,initial = scenes(old.ROOT,camera,files)
    cpu,bank = scenes(ROOT,camera,files)
    panels = []
    for j in (1,2):
        examples = []
        for s,i in old.schedule():
            r = past[4*s+i]
            examples.append((initial[s,i][j],r['angles'][1],r['legal']))
        panels.append(panel(examples,{k:v[j] for k,v in bank.items()},{k:v[0] for k,v in bank.items()},records,anchor))
    return dict(panels=panels,passed=all(p['passed'] for p in panels),commands=commands,cpu=cpu+process_time()-start,
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    r = report()
    _write(ROOT/'results.json',r)
    print(r['passed'],r['cpu'],r['commands'])
    for p in r['panels']:
        print(p['passed'],p['locked'],p['continued'],p['acceleration'])
        for k,v in p['scores'].items():
            print(k,v['blocks'],v['openings'],v['total'],v['retention']['openings'],round(v['mae'],4),p['paired'][k])
