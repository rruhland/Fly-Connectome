# Earlier successful movements were useful for practice

After each of the 20 historical wing faults, retry the same physical approach with public target sequences from earlier launches. Use a different source launch for each retry. Compare 486 successes, 95 failures and controls. Each count gives the number of original faults with a legal solution within that many attempts. No attempt after the first win contributes. The last column measures the cost of replacing the original action on all 11 wins.

| Retrieval | One attempt | Three | Eight | Original wins kept on first attempt |
|---|---:|---:|---:|---:|
| Nearby successes | 6 | 7 | 9 | 6 |
| Nearby regardless of outcome | 4 | 6 | 8 | 6 |
| Nearby failures | 2 | 3 | 5 | 5 |
| Nearby after shuffling outcomes | 4 | 5 | 6 | 6 |
| Random earlier successes | 1 | 1 | 2 | 0 |

Nearby movements clearly beat the single random draw in this sample. Filtering for success recovered only one extra fault over unfiltered retrieval within three retries. The gate required two. The nearest success was already inspected in TT1453. The shuffle and random controls use one fixed seed each. Do not require successful demonstrations for practice on this evidence. Replaying an unchanged arrival is a training convenience. These counts cannot establish a live advantage across different shots or an online streak.

[Protocol](protocol.json) · [Results](summary.json) · [Runner](../../scripts/experimental/tt1454_practice_value.py) · [Tests](../../tests/test_tt1450_practice.py)
