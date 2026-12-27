# The characters

The names and coloured bands were given for the video. Everything they do on screen comes from the daily logs of story runs (`story.py`, tower seed 1, read with `characters.py`). Days are days of one simulated year.

| Name | AI | Run | What the log says |
|---|---|---|---|
| Milo | #424 | phase A, gen 1499 | Enters on day 91. Month 4: floor 1, 6.00 plates/day, energy 39.0 at the end. Month 5: floor 52, 0 plates; drains cellmate #479 on day 135. Month 6: floor 21, 0 plates; drained by cellmate #684 and dies on day 160. |
| Otto | #384 | phase A, gen 1499 | Milo's cellmate in month 4: floor 1, 6.00 plates/day, energy 39.0. Month 5: floor 11, 0 plates; drains cellmate #563 on day 135. Month 6: floor 35, 0 plates; drained and dies on day 160. |
| Wren | #479 | phase A, gen 1499 | Enters on day 121 on floor 52, never eats, dies on day 135 (the day it is drained). |
| Kai | #684 | phase A, gen 1499 | Enters on day 151 on floor 21, never eats, drains #424 on day 160, starves on day 166. |
| Sage | #1212 | sharers branch | Month 11: floor 2, exactly 1.00 plate/day. Month 12: floor 9, 0.50 plates/day, starves on day 360. |
| Rowan | #1307 | sharers branch | Sage's cellmate on floor 9 for 30 days, dies on day 360. |
| Nell | #0 | rule seed 3, gen 799 | Month 1 (no law yet): floor 1, 3.53 plates/day. Then under a 1-plate law: floor 3 (0.93), floor 5 (0.73), floor 32 (0.13; drains cellmate #287 on day 94), floor 22 (0.76; drained by #392 and dies on day 141). |

"Draining" is the simulation's rule for the scenes where the light goes out: an AI can take at most 1 energy from a cellmate that is already almost out of it (below 1.5), and keeps 0.8 of it, which is less than one day of life.
