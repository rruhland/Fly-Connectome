# Turning learning on during a single physical rally

On the first point of a new 24-game course, the same SO-101 and opponent played **31 legal arm returns with learning switched on**, compared with 11 when its point-entrance motor memory was frozen. Every shot in the online game belonged to the same uninterrupted rally. The arm added 149 movement records as it played. The replay spans 54 seconds at simulation speed. The 31 contacts comprised 17 left, two center and 12 right over 75.1 cm, all with the same face of the paddle. Full-CAD replay found zero penetrations in 25,921 sampled states. [Watch the complete rally](media/7428-online.mp4) · [Native referee and geometry receipt](media/7428-online.json)

| Starting model and launch | Frozen within point | Updating within point | Earlier real arm returns before first changed command | Movement records added |
| --- | ---: | ---: | ---: | ---: |
| After six games, 7428 | 11 | 31 | 7 | 149 |
| After eighteen games, 6404 | 10 | 7 | 5 | 35 |

Both comparisons initialize the entire policy from the exact chronological checkpoint entering that point. The first pair replayed identical signed commands and physical events through control 764, then the actions diverged during the eighth incoming ball. Both arms scored on that ball. Their next incoming trajectories differed. The second pair first changed a command at control 573 on the sixth incoming. Both again scored the common ball. The measured effect of within-game writes on complete rally length was +20 and −3. The increase on 7428 is not evidence of twenty separate identical shots newly learned. [First matched point](7428-comparison.json) · [Mid-course matched point](6404-comparison.json)

The first point was selected after its long result was known. The midpoint assignment was chosen in the researcher discussion after the first eight points and before point thirteen finished. Its disk manifest was written after the thirteenth game had finished. These are two causal mechanism tests, with typical performance evaluated separately on all held starts. The reporting correction counts earlier genuine arm returns through the referee, excluding the initial feed that starts the rally. [Enrollment](protocol.json) · [Reporting correction](reporting-correction.json) · [Full chronological course](../tt371_long_ordinary/README.md)
