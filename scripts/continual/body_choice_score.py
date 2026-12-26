"""CL1315. Switching questions using the same previously observed movements."""
from concurrent.futures import ProcessPoolExecutor
import gzip
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from time import process_time
from zipfile import ZipFile,ZipInfo,ZIP_DEFLATED
import numpy as np
from . import body_choice as tool,servo_profile_score as source

ROOT = Path('artifacts/cl1315_body_choice')


def measure(block,profiles,pooled,index):
    picker = tool.Choice(profiles)
    rows = []
    for key,tape in block:
        y,actual = pooled.replay(tape)
        p = picker.replay(tape)
        estimates = dict(adaptive=p[:,0],uniform=p[:,1],fresh=p[:,-1],known=p[:,-1] if index is None else p[:,index+2],pooled=y,
                         old=p[:,2])
        rows.append(dict(key=key,n=len(actual),weight=picker.weight().tolist(),
                         errors={k:np.abs(v-actual) for k,v in estimates.items()}))
    out = {k:{f:float(np.mean(np.vstack([r['errors'][k][:length] for r in subset])))
              for f,subset,length in [('first',rows[:1],None),('early',rows,5),('all',rows,None)]}
           for k in estimates}
    out['rows'] = [dict(key=r['key'],n=r['n'],weight=r['weight'],
                        mae={k:float(v.mean()) for k,v in r['errors'].items()}) for r in rows]
    return out,picker.models[-1].save()


def run(g):
    start = process_time()
    with ZipFile(source.ROOT/'motion-profile.zip') as z:
        a = json.loads(z.read('motion-profile/desk-early.json'))
        real = list(source.tool.logs.read(StringIO(z.read('motion-profile/later.csv').decode())))
    sim = []
    with gzip.open(ROOT.parent/f'cl1310_soft_turn/part-{g}.json.gz') as f:
        for r in json.load(f)[:8]:
            tape = source.tool.native(source.records.convert(r))
            if tape:
                sim.append((r['seed'],tape))
    result = {}
    def model():
        return tool.Profile(a)
    if g==0:
        result['real'] = measure(real,[a],model(),0)[0]
    result['sim'] = measure(sim,[a],model(),None)[0]
    split = len(sim)-4
    shared = model()
    _,b = measure(sim[:split],[a],shared,None)
    result['return_a'],next_a = measure(real,[a,b],shared,0)
    result['return_b'],_ = measure(sim[split:],[a,b,next_a],shared,1)
    return result,process_time()-start


def main():
    with ProcessPoolExecutor(4) as pool:
        runs,cpu = zip(*pool.map(run,range(4)))
    stats = {}
    for key in runs[0]:
        rows = [r[key] for r in runs if key in r]
        stats[key] = {k:{f:float(np.mean([r[k][f] for r in rows])) for f in scores}
                      for k,scores in rows[0].items() if k!='rows'}
        for f in ('first','all'):
            print(key,f,{k:round(s[f],5) for k,s in stats[key].items()})
    target = ROOT/'body-choice.zip'
    with ZipFile(source.ROOT/'motion-profile.zip') as base,ZipFile(target,'w') as out:
        for item in base.infolist():
            path = item.filename.replace('motion-profile/','body-choice/').replace('START.md','SINGLE.md')
            entry = ZipInfo(path)
            entry.external_attr = 0o100644 << 16
            out.writestr(entry,base.read(item),compress_type=ZIP_DEFLATED)
        for name,p in [('START.md',ROOT/'START.md'),('motion/body_choice.py',Path(tool.__file__))]:
            entry = ZipInfo('body-choice/'+name)
            entry.external_attr = 0o100644 << 16
            out.writestr(entry,p.read_bytes(),compress_type=ZIP_DEFLATED)
    src = source.ROOT/'results.json'
    files = {target,ROOT/'START.md',Path(__file__),Path(tool.__file__),ROOT/'PROTOCOL.md',src,*map(Path,json.loads(src.read_text())['pins'])}
    d = dict(runs=runs,stats=stats,cpu=sum(cpu),pins={
        str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')
    print(d['cpu'])


if __name__=='__main__':
    main()
