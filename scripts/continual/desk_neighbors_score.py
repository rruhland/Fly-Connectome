"""CL1168. Recover archived links exactly and compare outcomes under unchanged membership."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from time import process_time

from . import desk_neighbors as tool

ROOT = Path('artifacts/cl1168_desk_neighbors')


def main():
    start = process_time()
    raw = subprocess.check_output(['git','show',tool.eye.DESK])
    files = {Path(__file__),ROOT/'PROTOCOL.md',*[Path(m.__file__) for m in
             (tool,tool.optical,tool.optical.spot,tool.eye,tool.coverage)]}
    for name in tool.PANELS:
        files.add(tool.ROOT/name/'results.json')
    reference = json.loads((tool.ROOT/'cl1164_short_margin/results.json').read_text())
    assert sha256(raw).hexdigest()==reference['digest']
    result = {}
    for mode in ('standard','strict'):
        d = result[mode] = tool.report(raw.decode(),mode=='strict')
        previous = reference['statistics']['wide']['details']['observations'][mode]
        for key,r in d['rows'].items():
            if 'issue' in r:
                assert key not in previous['links']
                continue
            assert all(r[f]==previous['links'][key][f] for f in ('matches','closest','distance'))
        for k,s in d['scores'].items():
            assert all(s['all'][f]==s['matched'][f]+s['other'][f] for f in s['all'])
        print(mode,len(d['seeds']),[(k,s['matched']['hits']) for k,s in d['scores'].items()])
    result.update(pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files},
                  source=tool.eye.DESK,digest=sha256(raw).hexdigest(),cpu=process_time()-start)
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
