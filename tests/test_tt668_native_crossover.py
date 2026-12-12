from scripts.experimental import tt668_report as N


def test_retention_and_identical_drive_comparison_both_required():
    rows = []
    for i in range(59):
        rows.append(dict(i=i,arrival=str(i),results={
            d:{k:dict(legal=(i<3 or 5<=i<54) if d=="guide" else i==0,landing=[.5])
               for k in N.N.VALUES} for d in N.N.ROLES}))
    assert N.summarize(rows,list(range(5)))["advance"]
    rows[1]["results"]["stock"]["target"]["legal"] = True
    assert not N.summarize(rows,list(range(5)))["advance"]
    rows[1]["results"]["stock"]["target"]["legal"] = False
    rows[5]["results"]["guide"]["target"]["legal"] = False
    assert not N.summarize(rows,list(range(5)))["advance"]
