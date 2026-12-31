"""Compact cross-condition appendix for the onset and movement comparison."""
from pathlib import Path
import json

from .clock_power132_tables import table, format_seq, quant, movement

ROOT = Path("artifacts/cl2142_first_rise")
LABELS = {"ordinary":"Ordinary", "higher":"Higher", "slow":"Older images", "slowhigh":"Older, high",
          "delayed":"Later writes", "latehigh":"Later, high", "novel":"New setups"}
NAMES = {"carry":"Learned linked", "reset":"Reset linked","frozen":"Fixed linked",
         "no_hidden":"No recurrence", "old":"Prior linked", "old_carry":"Prior carrying",
         "direct":"Direct linked", "direct_reset":"Direct reset", "descent":"Learned paired",
         "turn":"Learned upturn", "old_turn":"Prior upturn", "direct_turn":"Direct upturn",
         "at":"At release", "after50":"+50 ms", "after100":"+100 ms",
         "after150":"+150 ms","after200":"+200 ms","direct150":"Direct +150","direct200":"Direct +200"}


def get(tag):
    return json.loads((ROOT/f"{tag}.json").read_bytes())


def counts(q):
    return format_seq(q["count"][:4])


def appendix():
    setups = {k:get(k) for k in LABELS}
    lines = ["# Timing, measured movement and paired changes at 8/4",
             "All figures count simulated attempts. Older images add 33.3 ms to both exposure ages. Later writes add 9 ms to each write. Each historical panel uses 64 offers. New setups use 128. Permission times below affect only the first possible activation. Fixed players keep their nine optical weights frozen. Reset players learn within each attempt.",
             "## Powered returns",
             "The first column of counts uses the 45 mm rule at lengths one, two, three, four, five and eight. The next three show triples at 25 mm, 50 mm and 45 mm cut at the last receipt on interruption. Cold, second and later count pairs on the first, second and remaining offers. The hindsight row takes the best observed streak per offer among the learned and prior linked, learned and prior upturn, and direct linked players. No player saw this selection."]
    for k,d in setups.items():
        rows = []
        for who,label in NAMES.items():
            if who not in d["stats"]:
                continue
            s = d["stats"][who]
            order = [s[tag]["count"][1] for tag in ("first","second","later")]
            order[-1] -= order[1]
            rows.append([label,format_seq(s["all"]["count"]),format_seq(s[tag]["count"][2] for tag in ("low","high","cut")),
                         format_seq(order),s["all"]["best"],s["active"],s["updated"]])
        rows.append(["Hindsight",format_seq(d["union"]["count"]),"—","—",d["union"]["best"],"—","—"])
        lines.append(f'### [{LABELS[k]}]({k}.json)')
        lines.append(table(["Player","Streaks","Sensitivity","Cold / second / later","Best","Active","Updates retained"],rows))
    rows,paired,timing = [],[],[]
    for k,d in setups.items():
        for who in ("carry","old","turn","old_turn","descent","direct","reset"):
            s = d["stats"][who]
            label = LABELS[k]+" · "+NAMES[who]
            m = s["motion"]
            rows.append([label,*movement(s)[:4],format_seq(m["requested"]),
                         f'{m["peak_over"]} / {m["over_50"]}',quant(m["hold"]["face_mm"]),quant(m["later"]["face_mm"])])
            f = d["first"][who]
            timing.append([label,f["measured"],format_seq(f[x]["before"] for x in ("onset","issue","encoder")),
                           quant(f["speed_mm_s"]),quant(f["height_mm"]),f["powered"]])
        for who in ("old","reset","direct","old_turn","turn","descent"):
            out = d["main_vs"][who]
            effect = out["power"]
            evidence = d["exact"].get(who)
            matched = format_seq(evidence[x] for x in ("issued","measured")) if evidence else "—"
            paired.append([LABELS[k]+" vs "+NAMES[who],out["onset"],matched,*[
                format_seq(effect[str(n)][x]for x in ("gain","loss","omit")) for n in (1,2,3)]])
    lines.extend(["## Comparison with learned linked",
                  "The onset column counts identical starting times including joint waits. Changed targets and subsequent differing measurements compare only players using the same optical onset. The last columns give wins, losses and the net change after leaving out the single most favorable installation. Each installation has eight offers.",
                  table(["Comparison","Onset","Issued / measured","Opening","Pair","Triple"],paired),
                  "## First contact alone",
                  "The first column counts attempts with a measured first contact. The next three count a first optical activation, acknowledgment of a changed target, or observed encoder displacement strictly before that contact. Speed and simultaneous rise and clearance use p10, median and p90. Early powered strokes are excluded from the return score.",
                  table(["Panel and skill","Observed","Cue / ack / encoder","Local mm/s","Rise mm","Powered first"],timing),
                  "## Motion through expiry and commanded holds",
                  "Speed and jerk give issued then simulated joint motion at 30 Hz through two seconds. Turns use opposite consecutive updates at least two counts in each direction, shoulder, elbow then wrist. The excursion columns count physical-model excursions beyond 34 and 50 counts. Blade path within each half second of holding the last target uses median, p90 and maximum in mm over activated offers.",
                  table(["Panel and skill","rad/s","rad/s³","Ratio","Measured turns","Issued turns","Over","0–500 ms","500–1000 ms"],rows)])
    return "\n\n".join(lines)+"\n"


if __name__=="__main__":
    (ROOT/"DETAILS.md").write_text(appendix())
