"""Raw signed proof of frozen whole-policy gains, opening loss and old loss."""
from pathlib import Path
from time import process_time,perf_counter
from unittest.mock import patch
import os

from . import tt573_whole_games as T,tt462_streak_witness as W
from .tt4_transfer_trial import _read,_write,_hash


def main():
    T.check();p=T.C.check();S=T.C.A.S;os.sched_setaffinity(0,{1})
    ready=_read(S.C.NEAR.source.PLAN)['ready'];cpu,wall=process_time(),perf_counter();proof=[]
    selected=(('fresh',2),('fresh',22),('fresh',16),('fresh',14),('old',0))
    with (S.C.speed.fast_court(),W.court(ready)as(a,cad),S.C.NEAR.local.partner.enabled([]),
          patch.object(S.M.C.core,'draw',T.C.A.DRAW)):
        for section,i in selected:
            path=T.dest(section,i,'outcome');z=_read(path);d,k,ident=T.context(p,section,i)
            S.match.verify_stream(z,d,k);count=0;pts=[]
            for point in z['points']:
                q=W.replay_point(a,cad,point,'tt573-outcome');count=W.validate_record(q,point,count)['closing']
                if not q['clearance']['clear']:raise ValueError('Whole signed physical clearance fails')
                pts.append(q)
            if count!=z['returns']:raise ValueError('Independent whole-streak score differs')
            proof.append(dict(id=ident,section=section,index=i,source=str(path),source_sha256=_hash(path),
                actual_score=count,controls=sum(q['controls']for q in pts),points=pts))
            print('TT573 whole independent signed',section,ident,count,flush=True)
    _write(T.ROOT/'whole-signed-witness.json',dict(protocol=_hash(T.PLAN),endpoint=_hash(T.ENDPOINTS),
        source_sha256=_hash(Path(__file__)),proofs=proof,cpu_s=process_time()-cpu,wall_s=perf_counter()-wall,
        near_policy_used=False,camera_used=False,forced_contacts=False))


if __name__=='__main__':main()
