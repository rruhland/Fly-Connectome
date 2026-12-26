"""Check how camera coverage changes after the player's own actions change."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from time import process_time
from . import sliding_drop,sliding_skill,sliding_switch,desk_coverage as cover
from .sliding_drop_score import sim


def main():
    start = process_time()
    raw = subprocess.check_output(['git','show',cover.lens.DESK])
    real = cover.physical(raw)
    files = {Path(__file__),Path(cover.__file__),Path(cover.lens.__file__)}
    data = {}
    for module in (sliding_drop,sliding_skill,sliding_switch):
        panel = data[module.ROOT.name] = {}
        files.update(module.path(g) for g in range(4))
        rows = [r for g in range(4) for r in sim.play.read(module.path(g)) if r['level'] is not None]
        for name in module.ROLES:
            result = cover.examine(real,[r for r in rows if r['role']==name])
            panel[name] = {k:result[k] for k in ('standard','strict')}
            print(module.ROOT.name,name,*[result[k]['coverage']['matches'] for k in ('standard','strict')])
    d = dict(data=data,source=cover.lens.DESK,desk_hash=sha256(raw).hexdigest(),cpu=process_time()-start,
             pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (sliding_switch.ROOT/'coverage.json').write_text(json.dumps(d,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
