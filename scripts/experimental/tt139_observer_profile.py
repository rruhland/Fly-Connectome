"""Offline attribution and reuse opportunity in fixed forward-only source receipts."""

from pathlib import Path

from .tt4_transfer_trial import _hash,_read,_write

ROOT=Path("artifacts/tt139_observer_budget")
SOURCE=Path("artifacts/tt75/forward-only/fresh-dense-screen8.json.gz")
STOCK=Path("artifacts/tt75/forward-only/fresh-stock-screen8.json.gz")


def run():
    source=_read(SOURCE); stock=_read(STOCK); rows=[]
    for c,r in zip(source["cards"],source["rows"]):
        f=r["forward_observer"]; p=f["public_points"]; decisions=f["decisions"]
        nominal_requests=matches=0
        last=-10.; forced=True
        for s in p:
            t=s["time"]
            if forced or t-last>=1/30-1e-7:
                nominal_requests+=1;last=t
                matches+=abs(t*30-round(t*30))<1e-6
            forced=s["point"] is None
        rows.append(dict(id=c["id"],controls=len(r["actions"]),near_returns=r["score"]["learner"],
             delivered=len(r["placements"]["delivered"]),cpu_s=r["runtime_cpu_s"],
             captures=f["camera_calls"],valid=f["valid_stereo"],wide_calls=f["wide_calls"],
             camera_cpu_s=f["camera_cpu_seconds"],fit_cpu_s=f["fit_cpu_seconds"],
             dense_choices=f["counts"]["dense"],search_calls=len(r["searches"]),
             reconstructible_wide_calls=nominal_requests,wide_at_controller_30hz=matches))
    c={k:sum(r[k] for r in rows) for k in rows[0] if k!='id'}
    c.update(raw_stock_returns=sum(r["score"]["learner"] for r in stock["rows"]),
             camera_ms_per_control=1000*c["camera_cpu_s"]/c["controls"],
             fit_ms_per_control=1000*c["fit_cpu_s"]/c["controls"],
             whole_ms_per_control=1000*c["cpu_s"]/c["controls"],
             camera_and_fit_cpu_s_per_delivered=(c["camera_cpu_s"]+c["fit_cpu_s"])/c["delivered"])
    ROOT.mkdir(parents=True,exist_ok=True)
    _write(ROOT/"archive-profile.json",dict(source=_hash(SOURCE),ordinary=_hash(STOCK),rows=rows,totals=c,
           caveat="Scheduled extra-wide overlap is reconstructed from successful RGB centers and missed exposures. Rescue events lacking aim can keep prior force-wide state; validate actual capture overlap physically. All CPU and observation totals are read from independent recorded runs, not estimates."))
    print(c,flush=True)


if __name__=="__main__":run()
