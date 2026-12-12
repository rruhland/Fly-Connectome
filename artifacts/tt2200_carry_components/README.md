# Which experience survives a change in physics?

**Carrying both rebound and gravity reached ten flights on two of four fresh wrist-only drops. Starting each drop from table-tennis estimates reached ten on three.** All four hybrid table revisits matched the earlier games. The result argues against assuming the last environment's parameters remain valid on a new release.

## Fresh paired drops

[TT2200](protocol.json) assigned four new combinations AE through AH with hidden gravity from 0.87 to 1.13 of nominal, ball mass from 0.83 to 1.16, varying airflow, contact and actuator settings. The five simulated players used the same surveyed rig, wrist registration, table-derived encoder response, designed oscillator and tilt, height and gravity updates within each release. None started with bounce examples. The table rebound estimate was 0.92914. Assumed used 0.8 initially and made the same updates after play.

[TT2201](../tt2201_component_audit/summary.json) reissued every bounce command from wrist and body measurements. It checked continuity, native motor digests, clearance and verified awards, and reissued first flights to measure physical rise even on unawarded contacts. Counts are consecutive verified flights from contact one. An unawarded flight ends the streak even if control continues.

| State carried into new drops | AE | AF | AG | AH | Ten flights | Reached 270 commands | Mean absolute first-rise error |
|---|---:|---:|---:|---:|---:|---:|---:|
| Both with table revisits | 14 | 7 drop | 6 drop | 12 | 2 | 2 | 21.99 mm |
| Reset to table | 14 | 13 | 15 | 4 drop | 3 | 3 | 24.33 mm |
| Rebound only | 14 | 3 drop | 7 drop | 12 | 2 | 2 | 20.82 mm |
| Gravity only | 14 | 5 drop | 3 drop | 8 drop | 1 | 1 | 28.29 mm |
| Reset with assumed 0.8 | 14 | 13 | 14 | 6 drop | 3 | 3 | 23.22 mm |

On AG, gravity-only earned six awards with the first break after three. Every unmarked entry was censored at 270 commands. All first rises earned awards. The four table-initialized players shared an identical first release, including images, and first rise of 128.05 mm against a target of 120 mm. Assumed rose 139.51 mm. There are only three changes of environment. A better average first height accompanied earlier drops on the rebound-only branch. The stronger 0.8 control tied table initialization on reaching ten and at cutoff. No benefit met the preregistered criteria.

Carry used the same assembly for a wrist plus external camera table revisit after each drop. All 1,081 table commands, game records, image digests and memory transitions matched TT1296, earning 1, 1, 1 and 3 returns. The task memories are separate. No physical arm test was performed.

## Measure before the first contact

[TT2202](../tt2202_first_descent/protocol.json) used the same eight already observed releases from TT2182 and TT2200. Public wrist tracks suggested four descending observations might suffice to estimate vertical acceleration. The player fit a quadratic in time and mixed 75% estimated acceleration with 25% nominal once before contact. Both players restarted each release with the same table-tennis estimates and continued the same online updates after contact.

[TT2203](../tt2203_descent_audit/summary.json) checked the prefix up to the first changed command and reconstructed each estimate independently by second differences. Commands changed three to eight ticks before first contact. Mean absolute gravity error fell from 1.116 to 0.576 m/s². First-rise error fell from 28.92 to 27.72 mm. Both reached ten on five releases and reached the command cutoff six times.

| Player | AA | AB | AC | AD | AE | AF | AG | AH |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Reset | 13 | 7 drop | 13 | 0 | 14 | 13 | 15 | 4 drop |
| Early estimate | 13 | 15 | 13 | 0 drop | 4 | 13 | 14 | 5 drop |

AB improved but AE lost its fifth flight despite 13 total awards. AD began with the same unqualified 38.93 mm rise in both roles. The extra measurement did not pass the survival criterion. This was a historical comparison and provides no independent evidence of new transfer.

## Reproduction

Use the same environment as [TT2190](../tt2190_speed_envelope/README.md). Run `.venv/bin/python -m pytest -q tests/test_tt2200_carry_components.py` against the archives. For full regeneration use a separate checkout without these output directories. Run each matching module with `.venv/bin/python -m scripts.experimental.MODULE`.

- TT2200 uses `design` then `run ROLE SLOT` with carry, reset, response and gravity on slots 0–3. Reuse slot 1 for assumed after reset finishes. Then run TT2201 with `run 0`.
- TT2202 uses `design` and `run SLOT` on slots 0–3. Then run TT2203 with `run 0`. Both audits accept `report` for saved replays.
