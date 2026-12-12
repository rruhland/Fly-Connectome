from scripts.experimental import tt935_mixed_transfer as U,tt957_mixed_practice as F,tt958_live_edits as E
from pathlib import Path
from unittest.mock import patch
import sys
import os
prefix=Path('/tmp/pre960')
prefix.mkdir(exist_ok=True)
role,n=sys.argv[1],int(sys.argv[2])
src=F.ROOT if role=='early' else E.ROOT
s=U._read(src/f'{role}.json')
A,S,P,G=U.A,U.S,U.P,U.G
os.sched_setaffinity(0,{n})
ready=U._read(S.C.NEAR.source.PLAN)['ready']
with (S.C.speed.fast_court(),A.witness.court(ready) as (court,cad),
      S.C.NEAR.local.partner.enabled([]),P.broadened(court),
      patch.object(S.M.C.core,'draw',P.draw)):
    court.max_steps=1000000
    for i,h in enumerate(s['files']):
        f=src/f'{role}-{i:02}.json.gz'
        assert U._hash(f)==h
        g=U._read(f)
        G.check_families(g)
        count=0
        for j,pt in enumerate(g['points']):
            path=prefix/f'{role}-{i:02}-{j:02}.json.gz'
            if not path.exists():
                z=A.replay(court,cad,pt)
                U._write(path,dict(source=h,runner=U._hash(Path(__file__)),**z))
            r=U._read(path)
            assert r['source']==h and r['runner']==U._hash(Path(__file__))
            count=A.witness.validate_record(r['native'],pt,count)['closing']
        assert count==g['returns']
        print(role,i,count,flush=True)
