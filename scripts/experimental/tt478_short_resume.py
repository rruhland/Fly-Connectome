"""Resume TT478's immutable qualification with independent single-CPU workers."""
from argparse import ArgumentParser
from multiprocessing import get_context
from pathlib import Path

from . import tt478_short_qualification as q
from .tt4_transfer_trial import _hash, _read, _write


def job(pair):
    card,shot=pair
    row=q.one(card,shot)
    return card["index"],card["id"],row["legal"],row["answered"]


def resume(cores):
    plan=q.enroll()
    q.RUNDIR.mkdir(exist_ok=True)
    rows=[]
    offset=0
    with get_context("spawn").Pool(len(cores),initializer=q.match.motor.worker,initargs=(tuple(cores),)) as pool:
        for block_no,size in enumerate(plan["blocks"],1):
            cards=plan["assessment"][offset:offset+size]
            done=[c for c in cards if (q.RUNDIR/f"{c['index']:03d}.json.gz").exists()]
            for card in done:
                q.get(card)  # Check every saved point's exact registered card.
            have={c["id"] for c in done}
            todo=[(c,plan["shots"][str(c["id"])]) for c in cards if c["id"] not in have]
            print("TT478 resume block",block_no,"saved",len(done),"missing",len(todo),flush=True)
            for j,(_,ident,legal,answered) in enumerate(pool.imap_unordered(job,todo,chunksize=1),len(done)+1):
                if j%12==0 or j==size:
                    print("TT478 physical",offset+j,"latest",ident,answered,legal,flush=True)
            rows.extend(q.get(c) for c in cards)
            offset+=size
            if sum(r["legal"] for r in rows)>=q.MINIMUM:
                break
    _write(q.TAPE,dict(plan_sha256=_hash(q.PLAN),completed_blocks=block_no,rows=rows))
    report=q.performance(plan,rows,block_no)
    print("TT478 independent final",report["candidate"],report["variation_span_fraction"],flush=True)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--cores",type=int,nargs="+",default=[1,3])
    args=cli.parse_args()
    if len(set(args.cores))!=len(args.cores):
        cli.error("assign a distinct CPU to each worker")
    resume(args.cores)
