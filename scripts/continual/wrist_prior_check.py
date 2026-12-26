"""CL1417. Cross-validation against the public teacher, holding out a study at a time."""
from hashlib import sha256
import json
from pathlib import Path
from time import process_time
import numpy as np
from . import wrist_prior as prior


def check(rows,examples):
    errors,variation = [],[]
    for k in sorted({r['source'] for r in rows}):
        model = prior.fit([r for r in rows if r['source']!=k])
        for r in rows:
            if r['source']==k:
                errors.append(prior.estimate(model,r['x'])-r['y'])
        variation.append([prior.estimate(model,r['x']) for r in examples])
    e = np.array(errors)
    return dict(n=len(e),mae=float(abs(e).mean()),bias=float(e.mean()),std=float(e.std()),
                q90=float(np.quantile(abs(e),.90)),span=np.ptp(variation,0).tolist())


def main():
    start = process_time()
    src = prior.ROOT/'results.json'
    d = json.loads(src.read_text())
    result = check(d['training'],d['samples']['passive'])
    print(result)
    result.update(cpu=process_time()-start,pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest()
                  for p in (src,Path(prior.__file__),Path(__file__))})
    (prior.ROOT/'folds.json').write_text(json.dumps(result,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
