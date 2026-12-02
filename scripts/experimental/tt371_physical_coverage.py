"""Independently reissue signed new terminal tracks using TT373's physical reach assay."""
from argparse import ArgumentParser
from collections import Counter
from contextlib import closing
from pathlib import Path

from . import tt371_long_ordinary as t, tt371_long_report as assessed
from . import tt373_practiced_coverage as review
from .tt4_transfer_trial import _hash, _read, _write

ROOT=t.ROOT/'physical'


def replay(role):
    p=t.seal(); refs={'six':(t.ROOT/'fresh-six.json.gz',t.SIX,'fresh'),
                     'final':(t.ROOT/'fresh-final.json.gz',t.LIVE,'fresh'),
                     'reuse-final':(t.ROOT/'reuse-final.json.gz',t.LIVE,'reuse')}
    tape,source,key=refs[role];doc=assessed.frozen(tape,source,p['decks'][key],t.subplan(key));source_sha=_hash(tape)
    coverage=review.coverage; games=[]; hashes={};ROOT.mkdir(parents=True,exist_ok=True)
    with (coverage.active.old.base.native.driver.enabled(),coverage.proof.audit.centered(doc['ready']),
          closing(coverage.active.OP.arena()) as arena):
        for card,row in zip(doc['cards'],doc['rows'],strict=True):
            out=ROOT/f'{role}-{card["id"]}.json.gz'
            if not out.exists():
                got=coverage.proof.proof_replay(arena,card,row)
                _write(out,dict(source=source_sha,protocol=_hash(t.PLAN),game=got))
            receipt=_read(out); game=receipt['game']
            if (receipt['source']!=source_sha or receipt['protocol']!=_hash(t.PLAN) or
                game['score']!=[row['score']['learner'],row['score']['opponent']]):
                raise ValueError('Independent physical replay failed to reproduce the enacted score')
            games.append(game);hashes[str(out)]=_hash(out)
    stats=review.describe(games)
    _write(ROOT/f'{role}-results.json',dict(protocol=_hash(t.PLAN),source_tape=str(tape),source_sha256=source_sha,
                                           observer=str(Path(review.__file__)),observer_sha256=_hash(Path(review.__file__)),
                                           publication='Same reached-cell, location, time, and legal-far grading as TT373, '
                                                       'strictly separate from the acting learner and conditioned by past real strokes.',
                                           coverage=stats,native_proof_hashes=hashes))
    print('TT371 exact physical coverage',role,stats['scores'],stats['paid'],stats['scored_offers'],flush=True)
    return stats


def compare():
    result={}
    for role in ('six','final'):
        f=ROOT/f'{role}-results.json';d=_read(f); groups={}
        if d['protocol']!=_hash(t.PLAN):raise ValueError('Cohort or reach grading changed')
        for path,sha in d['native_proof_hashes'].items():
            tape=Path(path)
            if _hash(tape)!=sha:raise ValueError('An independently witnessed game changed')
            for r in _read(tape)['game']['requests']:
                if not r['delivery']:continue
                for label in review.coverage.proof.regions(r):
                    groups.setdefault(label,Counter())[r['outcome']]+=1
        result[role]=dict(source=_hash(f),stats=d['coverage'],primary_location={k:dict(v) for k,v in groups.items()})
    _write(ROOT/'comparison.json',dict(roles=result,phase='Unconditioned fresh full points; actual locations and later path '
           'frequencies depend on earlier legal departures. A low primary trajectory and a contact below 1 m are distinct.'))
    print('TT371 physical comparison',[(r,v['primary_location']) for r,v in result.items()],flush=True)
    return result


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__);cli.add_argument('role',choices=('six','final','reuse-final','compare'))
    role=cli.parse_args().role
    compare() if role=='compare' else replay(role)
