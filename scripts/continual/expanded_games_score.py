"""CL674. Verify public reissue and compare acquired and adaptive gains separately."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
from . import expanded_games as job,follow_games_score as proof
from .expanded_games import ROOT,ROLES,live
from .follow_games_score import _read,_write,digest,compare


def report():
    def finish(path,result):
        begin = process_time()
        files = {Path(job.__file__),Path(__file__),Path(proof.__file__),live.ROOT/'results.json'}
        earlier = _read(live.ROOT/'results.json')
        assert all(digest(k)==v for k,v in earlier['pins'].items())
        learned = {}
        for i,k in enumerate(ROLES):
            old,new = [root/k/f'live-{i}.json.gz' for root in (live.ROOT,ROOT)]
            files.add(old)
            a,b = _read(new)['games'],_read(old)['games']
            assert [g['returns'] for g in b]==earlier['summary'][k]['scores']
            assert all(g['points'][0]['card']==h['points'][0]['card'] for g,h in zip(a,b,strict=True))
            learned[k] = compare(a,b)
        passed = all(learned[k]['passed'] for k in ('frozen','carry'))
        result.update(learned=learned,acquired=passed)
        result['pins'].update({str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files})
        result['cpu'] += process_time()-begin
        print('acquisition',passed,{k:(v['delta'],v['halves'],v['without_best']) for k,v in learned.items()})
        _write(path,result)
    with patch.multiple(proof,ROOT=ROOT,_write=finish):
        proof.report()


if __name__=='__main__':
    report()
