"""CL1058. Test intervention and scoring without a renderer or physical plant."""
import json
import subprocess

import numpy as np

from scripts.continual import desk_crossover as study


def test_input_assignment_and_limits():
    data, ids = study.inputs(set())
    assert len(set(ids["targets"] + ids["table"])) == 19
    assert len(ids["silent"]) == 7
    assert len(ids["bounce"]) == len(ids["table"]) == 8
    for u in data["targets"] + data["sources"]["bounce"] + data["sources"]["table"]:
        x = np.asarray(u) / study.COUNT
        assert x.shape == (24, 3) and x[0].any()
        assert np.max(abs(np.diff(x, axis=0, prepend=np.zeros((1,3))))) <= 8
        assert np.max(abs(x)) <= 34 and (x[16:] == x[15]).all()


def test_silence_origin_and_reversal():
    assert study.window([[3,2,1]] * 30, [3,2,1]) is None
    u = np.zeros((24,3))
    u[0,1] = 1
    u[1:5,0] = -1
    u[2:,1] = 1
    u[5:,0] = 1
    m = study.masks(u)
    assert np.argwhere(m["reversal"]).tolist() == [[1,1],[5,0]]
    assert m["early"].tolist() == list(range(6))


def test_loss_before_averaging_across_donors():
    u = np.ones((24,3))
    row = {"q":np.zeros((25,3)), "predictions":{"a":[u,-u]}}
    stats = study.score(u,row)
    assert stats["a"]["early"] == 1 and "reversal" not in stats["a"]


def test_source_order_and_prediction_timing():
    data, _ = study.inputs(set())
    u = data["targets"][0]
    data["targets"] = [u, u[:8] + [u[7]]*16]
    out = json.loads(subprocess.check_output(["node",study.SCRIPT],input=json.dumps(data),text=True))
    first, second = out["results"]
    assert first[0]["q"] != first[1]["q"]
    for order, alt in zip(first,second,strict=True):
        for role, pred in order["predictions"].items():
            np.testing.assert_array_equal(np.asarray(pred)[:,:8],np.asarray(alt["predictions"][role])[:,:8])
        for role in ("table","bounce"):
            p = order["predictions"]
            np.testing.assert_array_equal(np.asarray(p[role])[:,:,2],np.asarray(p[role+"_other"])[:,:,2])
        # The reset prior has no immediate response to a new command.
        assert order["predictions"]["reset"][0][0] == [0,0,0]


def test_omit_both_orders_for_largest_target_gain():
    def pair(gains):
        return [{role:{"early":x} for role,x in [("reset",g),("bounce",0)]} for g in gains]
    rows = [pair([1,9]),pair([2,2]),pair([1,1])]
    d = study.summarize(rows)["early"]["versus_bounce"]["reset"]
    assert d["omit_best"] == 1.5 and d["wins"] == 3


def test_direct_convolution_and_batch_ridge():
    """Reconstruct JS forecasts independently with NumPy for both orders."""
    data, _ = study.inputs(set())
    data["targets"] = data["targets"][:1]
    result = json.loads(subprocess.check_output(["node",study.SCRIPT],input=json.dumps(data),text=True))
    gain = np.asarray(json.loads((study.ROOT.parent/"cl696_desk_response/results.json").read_text())["gain"])
    prior = np.array([0.,.25,.5,.25,0.,0.,0.,0.])

    def history(u, exchange, axis):
        g = gain[(1,0,2)[axis] if exchange else axis]
        s = np.interp(np.arange(len(u))+.04, np.arange(len(g)+1), np.r_[0.,g/g[-1]])
        du = np.diff(np.asarray(u)[:,axis], prepend=0.)
        q = np.convolve(du,s)[:len(u)]
        q = np.floor(q/study.COUNT+.5)*study.COUNT
        x = np.lib.stride_tricks.sliding_window_view(np.pad(du,(7,0)),8)[:,::-1]
        return x, np.diff(q,prepend=0.)

    for order, row in enumerate(result["results"][0]):
        for axis in range(3):
            x, y = history(data["targets"][0],order,axis)
            np.testing.assert_array_equal(y,np.diff(np.asarray(row["q"])[:,axis]))
            for role in ("bounce","table_other","fixed"):
                source = "table" if role == "table_other" else "bounce"
                swapped = 1-order if role == "table_other" else order
                for i,u in enumerate(data["sources"][source]):
                    a,b = history(u,swapped,axis)
                    p = np.asarray(row["predictions"][role][i])[:,axis]
                    for j in range(len(p)):
                        stop = 0 if role == "fixed" else j
                        design = np.vstack((a,x[:stop]))
                        labels = np.r_[b,y[:stop]]
                        w = np.linalg.solve(design.T@design+.25*np.eye(8),design.T@labels+.25*prior)
                        assert abs(x[j]@w-p[j]) < 1.e-12
