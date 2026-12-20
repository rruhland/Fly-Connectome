"""CL644. Reapply CL638 replay checks and compare first view loss."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
from . import early_pair as job, survey_steering_score as audit
from .early_pair import ROOT,ROLES,SCREEN,worker,digest


def matched(a,b):
    assert all(a[k]==b[k] for k in ('profile_sha256','case','survey','release_index',
                                    'role','rig','twist','release','condition'))
    u,v = a['record'],b['record']
    assert u['views'][1]=='outside' and v['views'][1]=='missing'
    assert v['views'][2]=='outside'
    assert b['range_trace'][0]['mode']=='missing'
    assert u['history'][0][1]==v['history'][0][1]
    n = min(len(u['captures']),len(v['captures']))
    assert u['captures'][:n]==v['captures'][:n]
    if a['role']=='aligned':
        assert u['tape']['events']==v['tape']['events']
        assert u['capture_sha256']==v['capture_sha256']


def report():
    screen = worker._read(SCREEN)
    assert screen['passed'] and all(digest(k)==v for k,v in screen['pins'].items())
    files = {Path(__file__),Path(job.__file__),Path(audit.__file__),ROOT/'PROTOCOL.md',SCREEN}
    results = []
    for folder in ('normal','missing'):
        path = ROOT/folder
        files.add(path/'results.json')
        with patch.object(audit,'ROOT',path),patch.object(audit.job,'condition',job.condition):
            audit.report()
        results.append(worker._read(path/'results.json'))
    begin = process_time()
    for i in range(4):
        for k in ROLES:
            a,b = [ROOT/f/f'{k}-{i}.json.gz' for f in ('normal','missing')]
            files.update((a,b))
            matched(worker._read(a),worker._read(b))
    comparisons = {}
    for label in ROLES:
        comparisons[label] = [b[label]['flights']-a[label]['flights']
                               for a,b in zip(*(r['rows'] for r in results),strict=True)]
    cpu = screen['cpu']+sum(z['cpu'] for z in results)+process_time()-begin
    print(comparisons,cpu)
    worker._write(ROOT/'results.json',dict(contrasts=comparisons,passed=[r['passed'] for r in results],
        cpu=cpu,pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    report()
