"""CL692. Transfer joint learning across two physical encounters."""
from copy import copy
from pathlib import Path
from unittest.mock import patch
import sys
from . import donor_precision as exchange,held_transfer_score as evidence
from .donor_precision import old,ARCHIVE,digest,worker
from .held_transfer_score import audit,proof

ROOT = Path('artifacts/cl692_second_encounter')
ROLES = ('reset','carry','swap','motor','precision','frozen','cold')
ORIGINAL = old.condition
SOURCE = 'first_pooled'


def condition(i):
    tag,angle,(_,params) = ORIGINAL(i)
    j,k = divmod(i,2)
    side = 2*k-1
    start = ((side*.004,(-.004,.003)[j],(.269,.282,.274,.254)[i]),
             (side*(.047,.039)[j],(.021,-.018)[k],(-.009,.016)[j]))
    return tag,angle,(start,params)


def build(bank,view,role,make,*args):
    if role=='cold':
        return old.right.build(bank,view,'novice',make,*args)
    step = old.prior.build(bank,view,'online',make,*args)
    if role=='frozen':
        p = step.__self__.player
        p.model.role = 'frozen'
        p.learn = False
    return step


def warm(files):
    files.update((Path(__file__),ROOT/'PROTOCOL.md',Path(exchange.__file__),ARCHIVE/'PROTOCOL.md',
                  ARCHIVE/'results.json',exchange.ROOT/'results.json',Path(evidence.__file__),Path(proof.__file__),
                  Path(proof.proof.__file__),Path(exchange.body.__file__)))
    banks,_ = exchange.ORIGINAL(files)
    table = banks[SOURCE]
    learned = []
    for i in range(4):
        with patch.object(audit,'ROOT',ARCHIVE),patch.object(audit.job,'build',build),patch.object(
                audit.check,'inspect',proof.inspect):
            joint,stats,_ = audit.replay(i,SOURCE,table,files)
        assert stats['flights']==worker._read(ARCHIVE/'results.json')['scores'][SOURCE][i]
        bank = copy(table)
        bank.prior = joint.full(),joint.gram,joint.rhs
        learned.append(bank)
    return table,learned


def memories(table,learned,i):
    return dict(reset=table,carry=learned[i],swap=learned[i^1],
                motor=exchange.transplant(learned[i],table),precision=exchange.transplant(table,learned[i]),
                frozen=table,cold=table)


def run(i):
    def checkpoints(files):
        return memories(*warm(files),i),None
    def make(banks,view,k,fn,*args):
        return build(banks[k],view,k,fn,*args)
    with patch.multiple(old,ROOT=ROOT,ROLES=ROLES,checkpoints=checkpoints,condition=condition,build=make):
        old.run(i)


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    run(int(sys.argv[1]))
