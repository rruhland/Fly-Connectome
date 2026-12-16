"""Use the CL310 native paired trials with disjoint training and evaluation panels."""
from pathlib import Path
from unittest.mock import patch
import sys
from . import continual_arrival_trials as runner, reward_coordination as actor
from .continual_arrival_trials import base,motor,digest,_read,_write

ROOT = Path('artifacts/cl321_reward_coordination')


def prepare(practice,slot,files):
    if practice:
        assert slot in (2,3)
        return None
    path = ROOT/'practice'/f'case-{3-slot%2}.json.gz'
    files.add(path)
    d = _read(path)
    assert d['mode']=='muted' and d['sign']!=(1 if slot%2 else -1)
    assert len(d['rows'])==15 and all(r['panel']==0 for r in d['rows'])
    return actor.train([[s!=0 for s in r['sides']] for r in d['rows']])


def run(practice,slot):
    dest = ROOT/('practice' if practice else 'test')
    dest.mkdir(exist_ok=True)
    files = {Path(runner.__file__),Path(__file__),Path(actor.prior.__file__)}
    model = prepare(practice,slot,files)
    original = base.source.inputs

    def subset(pins):
        for r in original(pins):
            if (r[0]==0)==practice:
                yield r

    def save(path,data):
        data['pins'].update({str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})
        _write(dest/path.name,data)

    def decisions(*args):
        return actor.commands(*args,model)

    with (patch.object(runner,'ROOT',ROOT),patch.object(runner,'actor',actor),
          patch.object(actor,'ROLES',('passive',)*10 if practice else actor.ROLES),
          patch.object(base.source,'inputs',subset),patch.object(actor,'decisions',decisions,create=True),
          patch.object(runner,'_write',save)):
        runner.run(slot)


if __name__=='__main__':
    assert sys.argv[1] in ('practice','test')
    run(sys.argv[1]=='practice',int(sys.argv[2]))
