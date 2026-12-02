# Which parts of the stock arm’s sampled workspace received a ball?

Across twelve held games on the physically reactive opponent, the entry learner returned a ball in **27 of 67** sampled lateral/height cells. It was offered a ball in 28. After twelve more inner practice games the arm returned at least one in 28 cells and received a ball in 30. These are 10 cm wide by 5 cm high cells. An observed return demonstrates capability on that shot. Only two cells before and one after received deliveries on at least five distinct launches. These panels cannot establish widespread consistency. [Plot](coverage.png) · [Cell-by-cell results and source hashes](results.json)

| Resolution | Calibration cells | Entry offered / scored in | After inner practice offered / scored in |
| --- | ---: | ---: | ---: |
| 10 × 5 cm | 67 | 28 / 27 | 30 / 28 |
| Same grid shifted half a cell | 64 | 28 / 28 | 29 / 27 |
| 15 × 10 cm | 31 | 18 / 17 | 18 / 17 |

The denominator consists of cells with physically attained face-center ball positions from at least two different fixed-time calibration launches or independent joint programs. All poses face the approaching side and have at least 8 mm CAD clearance. The direct joint sweeps additionally passed an ingress-direction check. The game results use one physical location per legal delivery. The first choice is the independent replay’s timed stock patch crossing. A ball that hits the real arm sooner contributes its actual native contact position. All 69 entry and 65 carried deliveries had one of those witnesses. A shot can occupy a new cell while still belonging to a previously named sector. [Calibration from actual stock poses](../tt256_stock_reachable/README.md) · [Direct joint sweep](../tt259_stock_sweep/README.md) · [Native replay](../tt264_reactive_games/README.md)

This workspace projection merges depth, paddle orientation and recovery state. A given pose in the calibration does not establish that a legal far flight can enter the cell, or that the arm can reach it in time from any preceding stroke. Cell counts also depend on grid resolution. The spatial evidence motivates physically commissioning far shots into previously unoffered cells at a specific depth before making a coverage claim. [Runnable analysis](../../scripts/experimental/tt272_reachable_coverage.py)
