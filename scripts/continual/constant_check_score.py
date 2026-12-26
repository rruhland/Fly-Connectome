"""CL1378. Verify the constant panel and compare to CL1368 on identical starts."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

from . import constant_check as run, rebound_play_score as verify, surface_feedback as previous
from .constant_check import ROOT


def compare():
    verify.summarize(run.MODES)
    start = process_time()
    path = ROOT/'results.json'
    data = json.loads(path.read_text())
    baseline = previous.ROOT/'results.json'
    original = json.loads(baseline.read_text())
    files = {Path(__file__),Path(run.__file__),Path(verify.__file__),baseline,ROOT/'PROTOCOL.md'}
    data['pins'].update(original['pins'])
    data['pins'].update({str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    for k in ('groups','statistics','waits'):
        data[k]['previous'] = original[k]['online']
    data['groups']['previous'] = [dict(r,role='previous') for r in data['groups']['previous']]
    traces = {}
    for name,folder in [('previous',previous.ROOT/'online'),*((k,ROOT/k) for k in run.MODES)]:
        traces.update({(name,r['seed']):r for g in range(4)
                       for r in verify.sim.play.read(folder/f'part-{g}.json.gz')})
    for g in range(4):
        seed = previous.FIRST+9*g
        a,b = (traces[k,seed] for k in ('carry','previous'))
        for k in ('prefix','warm','idle','cue','x'):
            assert a[k]==b[k]
        for t,u in zip(a['trace'],b['trace'],strict=True):
            assert t['obs']==u['obs'] and t['encoder']==u['encoder']
            if t['issued']!=u['issued']:
                break
    for name in run.MODES:
        data['contrasts'][name+'_previous'] = verify.report.earlier.study.prior.audit.matched.contrast(
            name,'previous',data['groups'],traces,data['waits'])
    data['cpu'] += process_time()-start
    path.write_text(json.dumps(data,allow_nan=False)+'\n')
    print(data['cpu'])


if __name__=='__main__':
    with run.original(),patch.object(verify,'ROOT',ROOT):
        if len(sys.argv)>1:
            verify.audit(sys.argv[1])
        else:
            compare()
