"""Full continuous replay of the previously untouched 7333 opening with the mean effect."""
from . import tt327_effect_attribution as ablation, tt328_continuous_feedback as whole
from .tt4_transfer_trial import _hash, _read, _write


def run():
    plan=ablation.ROOT/"7333-plan.json"
    out=ablation.ROOT/"7333"
    whole.draft_development(7333,out=plan)
    average=ablation.controller("average",ablation.seal())
    def player(*args):
        return whole.EpisodeParticipant(*args,controller=average)
    whole.run("stock",plan=plan,folder=out)
    finish=whole.run("feedback",plan=plan,folder=out,participant=player)["rows"][0]
    whole.development_report(plan=plan,folder=out,compare_short=False)
    short_file=ablation.ROOT/"average.json.gz"
    short=next(r for r in _read(short_file)["rows"] if r["shot"]["id"]==7333)
    first=finish["placements"]["delivered"][0]
    stop=next(e["time"] for e in finish["events"] if e["kind"]=="legal_return" and e["side"]==1
              and e["time"]>first["near_contact"]["time"])
    ticks=int(whole.np.ceil(stop/whole.partial.DT-1e-9))
    def events(r):
        return [e for e in r["events"] if e["time"]<=stop+1e-9]
    if short["actions"][:ticks]!=finish["actions"][:ticks] or events(short)!=events(finish):
        raise ValueError("Full actor changed the earned opening before its first reward")
    _write(out/"opening-parity.json",dict(cap_source=_hash(short_file),ticks=ticks,paid_s=stop,
           event_sha256=whole.digest_json(events(short)),actual_answer=any(
               x["leg"]==1 for x in finish["placements"]["delivered"])))
    for role,label in (("stock","Stock"),("feedback","Mean of learned effects")):
        whole.coverage.movie(out/(role+".json.gz"),out/role,label+"  |  Complete ordinary point",shot=7333)


if __name__=="__main__":
    run()
