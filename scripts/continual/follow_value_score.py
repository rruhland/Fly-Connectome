"""CL1397. Evaluate the public decision on paired physical branches."""
from hashlib import sha256
import json
from pathlib import Path
from time import process_time
import numpy as np
from . import follow_value as fit
from .follow_value import ROOT, MODEL


def main():
    t = process_time()
    policy = json.loads(MODEL.read_text())
    files = {Path(__file__),MODEL,*map(Path,policy['pins'])}
    raw = {(r['history']+'_'+r['mode'],r['seed']):r for r in json.loads(fit.data.DATA.read_text())['rows']}
    data = json.loads((fit.study.ROOT/'results.json').read_text())
    for key,group in data['sets'].items():
        for row in group['rows']:
            r = raw[key,row['seed']]
            scores = np.zeros(3)
            if row['start']:
                x = fit.context(r,np.array(r['commands'][0]),row['start'])
                scores[1:] = x@np.array(policy['decision'])
            j = int(scores.argmax())
            row.update(pick=j,values=scores.tolist())
            for col in [row['runs'],row['costs'],row['contacts'],*row['levels']]:
                col.append(col[j])
        s = group['stats'] = fit.study.statistics(group['rows'])
        s['picks'] = np.bincount([r['pick'] for r in group['rows']],minlength=3).tolist()
        s['extra'] = s['costs'][3][0]/s['costs'][0][0]-1
        print(key,{k:v for k,v in s.items() if k not in ('costs','rises','threshold')})
    data['order'].append('selected')
    data.update(cpu=process_time()-t,pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(data,allow_nan=False)+'\n')
    print(data['cpu'])


if __name__=='__main__':
    main()
