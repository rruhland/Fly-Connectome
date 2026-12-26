"""CL1317. Prepare verified simulated starts and the player's public forecasts."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from time import process_time
from . import surface_slide as slide

ROOT = Path('artifacts/cl1317_momentum')
DATA = ROOT/'starts.json'


def main():
    start = process_time()
    with ProcessPoolExecutor(4) as pool:
        packs,cpu = zip(*pool.map(slide.capture,range(4)))
    rows = sum(packs,[])
    with slide.fork.runtime() as simulate:
        audit = slide.fork.verify(simulate,rows)
    raw = {r['seed']:r for g in range(4) for r in slide.run.play.sim.play.read(slide.run.path(g))[:8]}
    for r in rows:
        if 'cut' not in r:
            continue
        t = raw[r['seed']]['trace'][r['cut']]
        r['h'] = 30*(t['opening']['time']-.5-t['obs']['now'])
        r['ratio'] = t['opening']['ratio']
        r['response'] = [sum(w[:3]) for w in t['readout']['weights']]
    src = slide.ROOT/'results.json'
    files = {src,ROOT/'PROTOCOL.md',Path(__file__),*map(Path,json.loads(src.read_text())['pins'])}
    d = dict(audit=audit,rows=rows,cpu=process_time()-start+sum(cpu),pins={
        str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    DATA.write_text(json.dumps(d,allow_nan=False)+'\n')
    print(audit,d['cpu'])


if __name__=='__main__':
    main()
