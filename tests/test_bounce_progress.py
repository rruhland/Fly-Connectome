import json

import pytest

from scripts.bouncing import progress


def drop(folder,index,heights,*,demo=False):
    path = folder/f"{index}.json"
    path.write_text(json.dumps(dict(
        summary=dict(demo=demo,role="pan",starting_updates=index*10,updates=index*10+10),
        optical=None if heights is None else dict(rise_mm=heights))))
    return path


def test_history_reload_missing_and_zero(tmp_path):
    path = tmp_path/"profile"/"progress.json"
    assert not progress.recent(path)
    for i,values in enumerate(([1],[200,120,119,201],None,[],[150],[140,160])):
        log = drop(tmp_path,i,values)
        progress.append(path,log)
    rows = progress.recent(path)
    assert [r["band"] for r in rows]==[2,None,0,1,2]
    assert progress.describe(rows,False).endswith("4   /   ?   /   0   /   1   /   2")
    assert rows[-1]["end"]==60 and rows[-1]["start"]==50
    assert progress.append(path,log)==rows
    with pytest.raises(ValueError,match="Out of order"):
        progress.append(path,tmp_path/"1.json")
    with pytest.raises(ValueError,match="physical"):
        progress.append(path,drop(tmp_path,6,[],demo=True))
    assert progress.recent(path)==rows


def test_ui_keeps_comparisons_separate_and_history_optional(tmp_path):
    pytest.importorskip("tkinter")
    from scripts.bouncing.console import Operator
    owner = Operator(tmp_path)
    owner.impact = tmp_path/"impact.json"
    owner.comparison = False
    owner.history(drop(tmp_path,1,[145,155]))
    assert owner.events.get_nowait()[1].endswith("    2")
    owner.comparison = True
    owner.history(drop(tmp_path,2,[]))
    text = owner.events.get_nowait()[1]
    assert text.startswith("Fresh") and text.endswith("    0") and "/" not in text
    owner.comparison = False
    owner.history()
    assert owner.events.get_nowait()[1].endswith("    2")
    (tmp_path/"progress.json").write_text("damaged")
    owner.history()
    assert "unavailable" in owner.events.get_nowait()[1]
    assert owner.jobs.empty() and owner.follower is None


def test_local_arcs_stay_separate_from_stereo_rises(tmp_path):
    path = tmp_path/"progress.json"
    for i,local in enumerate((None,dict(rise_mm=[141,102]))):
        log = drop(tmp_path,i,None)
        record = json.loads(log.read_bytes())
        record["desk_arcs"] = local
        log.write_text(json.dumps(record))
        rows = progress.append(path,log)
        assert rows[-1]["rises"] is None and rows[-1]["band"] is None
        text = progress.describe(rows,False)
        if local is None:
            assert "unknown" in text
        else:
            assert "14.1   /   10.2" in text and "unverified" in text
