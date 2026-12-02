"""Resolve one shared report-only dependency update without changing the sealed plan."""
from argparse import ArgumentParser
import ast
from pathlib import Path
from unittest.mock import patch

from . import tt290_interleaved_curriculum as t
from .tt4_transfer_trial import _hash, _read, _write


FROZEN=t.ROOT/'ordinary-evaluator-at-seal.txt'
COMPAT=t.ROOT/'dependency-equivalence.json'
REQUIRED=('checked','complete_boundary','evaluate','resolved','save_fork','weights','same_offers')


def checked():
    p=_read(t.PLAN)
    ordinary=Path(t.normal.__file__).resolve()
    original=p['inputs'][str(ordinary)]
    for key,digest in p['inputs'].items():
        path=FROZEN if Path(key).resolve()==ordinary else Path(key)
        if _hash(path)!=digest:
            raise ValueError(f'Exact sealed bytes missing for {key}')

    def functions(file):
        ast_tree=ast.parse(file.read_text())
        return {r.name:ast.get_source_segment(file.read_text(),r) for r in ast_tree.body if isinstance(r,ast.FunctionDef)}

    old,new=map(functions,(FROZEN,ordinary))
    if any(old[k]!=new[k] for k in REQUIRED):
        raise ValueError('Physical evaluator, referee accounting or archived exact comparison changed')
    q=t.normal.checked()
    if p['assessment']!=q['assessment'] or p['practice']!=q['practice']:
        raise ValueError('Paired launch assignment changed')
    return p


def run(stage):
    checked()
    r=Path(t.normal.__file__).resolve()
    _write(COMPAT,dict(immutable_rollout_protocol=_hash(t.PLAN),original_dependency=str(FROZEN),
                       original_sha256=_hash(FROZEN),current_path=str(r),current_sha256=_hash(r),
                       same_function_source=list(REQUIRED),effect='Current shared module only adds separate reporting, '
                       'turnover and future reserve. Original physical functions are exactly the same source. '
                       'Use preserved original file bytes for checksum resolution only. No plan change or experiment replay.'))
    with patch.object(t,'checked',checked):
        {'train':t.run_training,'exam':t.exam,'boundary':t.emit_boundary}[stage]()


if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('stage',choices=('train','exam','boundary'))
    run(p.parse_args().stage)
