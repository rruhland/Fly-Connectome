"""CL1195. Check the personal and table contributions to signed reversals."""
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import profile_turns as trial, phase_transfer as table
from .profile_turns import tool

ROOT = Path('artifacts/cl1195_profile_turns')


def main():
    start = process_time()
    src = ROOT.parent/'cl1194_arm_profile/results.json'
    archive = json.loads(src.read_text())
    recording = tool.logs.recorded()
    assert archive['digest']==sha256(recording.encode()).hexdigest()
    data = list(tool.logs.read(StringIO(recording)))
    flat = dict(tool.Profile().save(),mean=table.PRIOR[:8].tolist()*3,P=(4*np.eye(24)).tolist())
    profiles = dict(carried=tool.Profile(),frozen=tool.Profile(),fresh=tool.Profile(),
                    reset=tool.Profile(),generic=tool.Profile(flat),practiced_generic=tool.Profile(flat))
    scores = {}
    for k,profile in profiles.items():
        if k in ('carried','frozen','practiced_generic'):
            for _,tape in data[:10]:
                profile.follow(tape)
            profile = tool.Profile(json.loads(json.dumps(profile.save())))
        rows = []
        for (name,tape),ref in zip(data[10:],archive['rows'],strict=True):
            if k=='reset':
                profile = tool.Profile()
            trace = profile.follow(tape,k!='frozen')
            if k in ref['all']:
                assert ref['id']==name and tool.grade(trace)==ref['all'][k]
            rows.extend(trial.events(name,trace))
        s = trial.summary(rows)
        assert s['all']['n']==591 and s['held']['n']==216 and s['all']['eligible']==181
        assert [(int(e['id']),e['interval'],e['axis']) for e in s['events'] if e['actual']]==[
            (i,j,'shoulder') for i,j in [(51,8),(52,8),(53,23),(56,7),(56,23),(57,16)]]
        scores[k] = s
        print(k,[round(s[a]['mae'],5) for a in ('all','held','early','turns')],
              [s['all'][f] for f in ('same_sign','correct','false')],s['held']['correct'],s['held']['false'])
    def better(k,b):
        x,y = scores[k]['turns'],scores[b]['turns']
        return x['mae']<y['mae'] and x['correct']>y['correct'] and scores[k]['all']['false']<=scores[b]['all']['false']
    checks = dict(practice=better('carried','fresh'),updates=better('carried','frozen'),
                  table=better('carried','practiced_generic'),table_first=better('fresh','generic'))
    files = {Path(__file__),Path(trial.__file__),Path(table.__file__),src,ROOT/'PROTOCOL.md',*map(Path,archive['pins'])}
    result = dict(scores=scores,checks=checks,cpu=process_time()-start,
                  pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(checks,result['cpu'])


if __name__=='__main__':
    main()
