"""CL1430. Counterbalanced interleaving with motion recognition from public samples."""
import gzip
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from time import process_time
import numpy as np

from . import transfer_likelihood as law, response_group as previous, servo_switch_score as table

ROOT = Path('artifacts/cl1430_motor_evidence')
BOUNCE = ROOT.parent/'cl1420_as_placed/vision/local'
METHODS = ('response','command','pool','reset','known')


def stream(blocks):
    memory = law.Archive()
    known,labels = {},[]
    result = {}
    for block,motions in blocks:
        kind = block.split('_')[0]
        expert = known.setdefault(kind,law.empty())
        records = []
        for name,tape in motions:
            memory.begin()
            guesses,weights = [],[]
            same = np.array([k==kind for k in labels],bool)
            for _,u,q in tape:
                p = memory.tick(u,q)
                current = memory.trace
                p['known'] = (law.solve(expert+current.stats)*current.pending).sum(axis=1)
                guesses.append([p[k] for k in METHODS])
                weights.append([[float(v[same].sum()),float(v[~same].sum())]
                                for v in [memory.mass,memory.movement]])
            actual = np.diff([q for _,u,q in tape],axis=0)
            p = np.array(guesses[:-1])
            errors = abs(p-actual[:,None,:])
            assert np.isfinite(errors).all()
            reversals = actual[1:]*actual[:-1]<0
            sharp = reversals & (np.minimum(abs(actual[1:]),abs(actual[:-1]))>=law.COUNT)
            calls = (actual[:-1,None,:]*p[1:]<0)&(abs(p[1:])>=law.COUNT)&(abs(actual[:-1,None,:])>=law.COUNT)
            records.append(dict(key=name,n=len(actual),all=errors.mean(axis=(0,2)).tolist(),
                                early=errors[:5].mean(axis=(0,2)).tolist(),
                                mass=weights[-1],prefix=weights[min(5,len(actual))],same=int(same.sum()),
                                others=len(same)-int(same.sum()),turns=int(sharp.sum()),
                                found=(calls&sharp[:,None,:]).sum(axis=(0,2)).tolist(),
                                false=(calls&~sharp[:,None,:]).sum(axis=(0,2)).tolist()))
            labels.append(kind)
            expert += memory.trace.stats
            memory.finish()
            assert len(memory.past)==len(labels)
        result[block] = records
    return result


def summarize(runs):
    stats = {}
    for block in runs[0]:
        data = [s[block] for s in runs]
        out = {}
        for key in ('early','all','first'):
            per = []
            for group in data:
                if key=='first':
                    per.append(group[0]['all'])
                else:
                    per.append(np.average([r[key] for r in group],axis=0,
                                          weights=[r['n'] for r in group] if key=='all' else None))
            out[key] = np.mean(per,axis=0).tolist()
            if key=='all':
                out['wins'] = int(sum(v[0]<v[2] for v in per))
        rows = sum(data,[])
        out['turns'] = sum(r['turns'] for r in rows)
        for field in ('found','false'):
            out[field] = np.sum([r[field] for r in rows],0).tolist()
        for field in ('mass','prefix'):
            total = np.sum([r[field] for r in rows],0)
            out[field] = (total/np.maximum(1,[sum(r[k] for r in rows) for k in ('same','others')])).tolist()
        stats[block] = out
    return stats


def inputs(files):
    src = previous.ROOT/'results.json'
    files.update({src,table.SOURCE,Path(previous.__file__),Path(table.__file__),Path(table.profile.__file__),
                  Path(table.profile.logs.__file__),Path(table.records.__file__),Path(table.table.__file__),
                  Path(table.records.source.__file__)})
    with gzip.open(table.SOURCE) as f:
        games = json.load(f)['games']
    raw = table.profile.logs.recorded()
    evidence = {table.profile.logs.SOURCE:sha256(raw.encode()).hexdigest()}
    assert evidence==json.loads(src.read_text())['recordings']
    desk = list(table.profile.logs.read(StringIO(raw)))
    groups = []
    for g in range(4):
        p = BOUNCE/f'part-{g}.json.gz'
        files.add(p)
        with gzip.open(p) as f:
            sim = [(r['seed'],table.profile.native(table.records.convert(r))) for r in json.load(f)[:8]]
        points = [(i,table.opening(games[i])) for i in range(6*g,6*g+6)]
        groups.append((points,sim,desk))
    return groups,evidence


def main():
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',Path(law.__file__)}
    groups,evidence = inputs(files)
    stats,runs = {},{}
    for step,reverse in ((1,False),(2,False),(1,True),(2,True)):
        k = f"table{60//step}_"+('desk' if reverse else 'sim')
        data = [stream(previous.blocks(*g,step,reverse)) for g in groups]
        stats[k],runs[k] = summarize(data),data
        print(k,{b:np.round(v['all'],5).tolist() for b,v in stats[k].items() if b.endswith('return')},flush=True)
    gate = all(v['all'][0]<v['all'][2] for k,v in stats['table60_sim'].items() if k.endswith('return'))
    d = dict(stats=stats,methods=METHODS,recordings=evidence,runs=runs,gate=gate,cpu=process_time()-start,
             pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')
    print(gate,d['cpu'])


if __name__=='__main__':
    main()
