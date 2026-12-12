"""Compare preparations on equal physical inputs and actual direct finishes."""
from pathlib import Path
from . import tt634_preparation as T
from .tt4_transfer_trial import _read, _write, _hash
from .tt19_view_full_game import digest_json


def advantage(stock,guide):
    assert len(stock)==len(guide)==3
    return sum(guide)-sum(stock)


def rows(p):
    examples = {c["arrival"]:c for c in T.earlier.check()["cases"]}
    for i,c in enumerate(p["cases"]):
        f = T.ROOT/f"trial-{i:02}.json.gz"
        z = _read(f)
        assert z["protocol"]==_hash(T.PLAN) and z["i"]==i
        old = T.A.grade_record(c["origin"],c["point"])
        t = z["cut"]["t"]
        assert z["cut"]["prefix"]==digest_json(old["actions"][:t])
        outcomes = {}
        cpu = 0.
        for prep in T.PREP:
            rates = old["actions"][t:t+10] if prep=="stock" else z["commands"]
            observed = []
            outcomes[prep] = []
            for finish in T.FINISH:
                a = z["results"][prep][finish]
                assert a["commands"][:10]==rates and a["legal"] in (0,1)
                observed.append(digest_json(a["observed"][:11]))
                outcomes[prep].append(int(a["legal"]))
                cpu += a["cpu"]
            assert len(set(observed))==1
        assert outcomes["stock"][0]==int(c["paid"])
        if c["arrival"] in examples:
            e = examples[c["arrival"]]
            assert z["commands"]==_read(T.earlier.demo(e,"whole"))["actual_suffix"][:10]
            prior = _read(T.earlier.ROOT/f'{e["id"]}-prep.json.gz')
            assert prior["target"]["legal"]==bool(outcomes["guide"][0])
        yield dict(i=i,paid=c["paid"],sha256=_hash(f),cpu=z["cpu"],branch_cpu=cpu,
                   advantage=advantage(**outcomes),**outcomes)


def report():
    p = T.check()
    results = list(rows(p))
    n = len(results)
    better = [r for r in results if r["advantage"]>0]
    worse = [r for r in results if r["advantage"]<0]
    faults = sum(not r["paid"] for r in better)
    stats = {k:[sum(r[k][j] for r in results) for j in range(3)] for k in T.PREP}
    counts = dict(wins=len(better),losses=len(worse),ties=n-len(better)-len(worse),wins_on_faults=faults,
                  base_only_wins=sum(r["guide"][0]>r["stock"][0] for r in results),
                  base_only_losses=sum(r["guide"][0]<r["stock"][0] for r in results),
                  wins_losing_base=sum(r["guide"][0]<r["stock"][0] for r in better))
    advance = len(better)>=8 and faults>=6 and n==59
    print(stats,counts,advance,flush=True)
    _write(T.ROOT/"summary.json",dict(protocol=_hash(T.PLAN),audit=_hash(Path(__file__)),rows=results,stats=stats,
          counts=counts,advance=advance,cpu=sum(r["cpu"] for r in results),branch_cpu=sum(r["branch_cpu"] for r in results)))


if __name__=="__main__":
    report()
