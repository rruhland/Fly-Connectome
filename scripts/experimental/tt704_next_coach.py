"""Coach the difficult return itself after leaving the preceding TT553 shot intact."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import numpy as np

from . import tt703_teacher_setup as T, tt703_signed as V
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json
from .tt_rally_credit import rally_outcomes

A,S,N = T.A,T.S,T.N
ROOT = Path("artifacts/tt704_next_coach")
PLAN = ROOT/"protocol.json"


def select(paid):
    failures = [j for j,z in enumerate(paid) if not z]
    controls = [j for j,z in enumerate(paid) if z]
    return sorted(failures+controls[:1]) if failures else []


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    cases = T.check()["cases"]
    rows = []
    for c in cases:
        stock = [_read(N.file(c,"stock",j)) for j in range(4)]
        paid = [r["target"]["next_legal"] for r in stock]
        assert None not in paid
        for j in select(paid):
            v = stock[j]
            d = v["placements"]["delivered"][c["leg"]+1]
            rows.append(dict(i=c["index"],j=j,stock=paid[j],early=d["far_contact"]["step"],
                             arrival=A.receipts.arrival(v["events"],d)))
    assert len(rows)==37 and sum(r["stock"] for r in rows)==15
    files = [Path(__file__),Path(T.__file__),Path(V.__file__),T.PLAN]
    _write(PLAN,dict(rows=rows,pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method="All 22 TT582 stock failures among 128 next offers, plus the lowest index paid draw "
        "per affected parent. Preserve the first TT553 movement, preassigned physical reply, and "
        "every actual command until the following public cue. Intervene there with the identical "
        "up to 20-control TT703 teacher. Reproduce the archived camera observation, encoders, "
        "reference, pupil proposal and exact incoming fingerprint before counting. Reissue all "
        "changed outcomes with native physics and CAD checks. Selected exercise, no natural rate, "
        "no qualification. Compare with coaching the preceding stroke on these same seeds.",
        gate="If coaching this stroke saves >=18/22 with <=1 loss among 15 controls, treat the "
        "teacher as a credible training source on difficult pupil-induced arrivals. Otherwise "
        "diagnose the shared failures before trying to distill them."))


def check():
    p = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p["pins"].items())
    return p,T.check()["cases"]


def dest(r):
    return ROOT/f'next-{r["i"]:02}-{r["j"]}.json.gz'


def composite(src,base):
    head = src["actions"][:base["cut"]["t"]]
    assert digest_json(head)==base["cut"]["prefix"]
    return dict(src,actions=head+base["actual_suffix"])


def play(r,c):
    start = process_time()
    j = r["j"]
    seed = c["futures"][j]
    base = _read(N.file(c,"stock",j))
    src = composite(A.grade_record(c["origin"],c["point"]),base)
    second = dict(c,leg=c["leg"]+1,early=r["early"],late=len(src["actions"]),arrival=r["arrival"])
    def draw(card,k):
        return A.DRAW(card if k<=c["leg"] else dict(card,reply_seed=seed),k)
    with patch.object(S.M.C.core,"draw",draw), S.C.NEAR.local.partner.enabled([]), patch.object(N,"HORIZON",0):
        s,commands,elapsed = T.teach(second,src)
        cut = s["cut"]
        at = cut["t"]-base["cut"]["t"]
        assert at>0 and all(cut[k]==base["public_suffix"][at][k] for k in ("x","q","ref","t"))
        assert cut["u"]==base["actual_suffix"][at]
        # N.branch installs its own rule. Use the same draw at the second leg as in the prefix.
        with patch.object(N.T,"Motor",lambda *args:T.Tape(commands)),patch.object(A,"DRAW",
                lambda card,k,original=A.DRAW: original(card if k<=c["leg"] else dict(card,reply_seed=seed),k)):
            v = N.branch(second,"coach",seed,s)
        assert not v["cap"] and not v["unresolved"]
        assert v["actual_suffix"][:len(commands)]==commands
        assert v["target"]["incoming"]==r["arrival"]
        result = dict(v,second_cut=cut,cut=base["cut"],actual_suffix=base["actual_suffix"][:at]+v["actual_suffix"],
                      outcomes=rally_outcomes(v["events"])[c["leg"]:],window=commands,protocol=_hash(PLAN),
                      i=c["index"],j=j,stock=r["stock"],prefix_cpu=elapsed,cpu=process_time()-start)
        assert result["outcomes"][0]["legal"] and len(result["outcomes"])==2
        return result


def run(part):
    p,cases = check()
    with S.C.speed.fast_court():
        T.mentor.worker([part],"teacher")
        for r in p["rows"][part::4]:
            f = dest(r)
            if not f.exists():
                _write(f,play(r,cases[r["i"]]))
            v = _read(f)
            assert v["protocol"]==_hash(PLAN)
            print(r["i"],r["j"],r["stock"],v["target"]["legal"],round(v["cpu"],1),flush=True)


if __name__=="__main__":
    design() if sys.argv[1]=="design" else run(int(sys.argv[1]))
