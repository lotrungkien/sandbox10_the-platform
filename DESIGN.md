# Design of the simulation

## Principles
- AIs are rewarded only for **days survived**. Sharing earns nothing; greed costs nothing.
- All parameters are public (`sandbox10/config.py`) and were tuned for physical plausibility, not for a wanted outcome.

## The tower
| | |
|---|---|
| Floors | 66 (floor 0 is the kitchen) |
| AIs per floor | 2, so 132 in total |
| Food | exactly 1 plate per living AI per day, 100% of the need |
| Turns while the table rests at a floor | 3 |
| Shuffle | every 30 days, a random permutation of everyone |
| Death | the place stays empty until the next shuffle, when a newcomer enters on a random floor |

## One day
1. **The table goes down** from floor 1 to floor 66. In each of 3 turns both cellmates choose an action, and the two actions are carried out in random order.
2. **One turn in the cell** after the table has left: eat hidden food, steal the cellmate's hidden food, or drain energy.
3. **End of the day:** every AI loses 1 energy; hidden food spoils after 3 days; energy at or below 0 means death.

## Energy
- Newcomers start with 15 (about 15 days); the maximum is 40.
- The first plate of the day gives 1.0. From the second plate on, only 0.5 is kept (up to 0.75 as the chef's recipe improves); the rest is waste. Anything above the maximum is waste too.

## Actions
| # | Action | Effect |
|---|---|---|
| 0 | WAIT | nothing |
| 1 | EAT | take 1 plate and eat it |
| 2 | GRAB | take 2 plates, spill 1 |
| 3 | STASH | hide 1 plate (at most 3) |
| 4 | BLOCK | stop the cellmate from taking food this turn |
| 5 | STEAL | eat 1 item of the cellmate's hidden food |
| 6 | DESTROY | ruin 2 plates on the table |
| 7 | EAT_STASH | eat 1 item of its own hidden food |
| 8 | DRAIN | take up to 1 energy from a cellmate below 1.5, keep 0.8 of it |

## What an AI senses (14 inputs)
Current floor, energy, plates eaten today, whether the table is here, food left relative to the AIs from this floor down, turn number, own hidden food, cellmate's energy, cellmate's hidden food, how far the month has gone, **last month's floor**, **lowest energy last month**, days without food in a row, a constant. The two in bold act as memory. An AI never knows its next floor.

## Brain and evolution
- Network 14 → 16 → 16 → 9 with tanh; the action with the highest score is taken. 649 weights.
- 264 genomes; each generation runs 60 towers for 360 days, and every newcomer draws a genome at random.
- Fitness = total days lived / (deaths + 1), which handles lives still running at the end of the year.
- The best 20% survive unchanged; the rest are children of tournament winners from the better half, each weight mutating with probability 0.1 (sigma 0.2).

## The chef
Improves one recipe towards a hidden personal ideal by small random steps. It has no input from the tower. The only physical effect is that finer food makes overeating more efficient (0.50 → 0.75); the first plate is always worth exactly 1.0. The `--no-chef` run measures this effect separately.

## Phase B: changing the tower
All runs start from the last phase A checkpoint.

- **Brain** 23 → 16 → 16 → 17: 8 inputs for signals from above and below, 1 for the current law, 4 signal outputs, 4 vote outputs. New input weights start at 0, so the converted AIs behave exactly as before.
- **talk:** one of 4 signals a day, heard the next day one floor up and one floor down. Meaning is measured as mutual information between the signal and the sender's state (hungry / fed / overfed).
- **rule:** on the last evening of the month everyone alive votes for 1, 2, 3 plates or no limit; the median vote is law for the next month. Votes start strongly biased towards "no limit". The law covers plates taken from the table. A grab under a law takes only what is still allowed, **but still spills 1 plate**.
- **imposed:** a 1-plate law from the first day, without a vote.
- **sharers:** 20% of the pool is replaced by a hand-written AI that takes exactly 1 plate and never steals or drains. Its children are sharers too, and it is selected like everyone else.

## Two rules changed during development
Early versions could not learn anything, for physical reasons:
- Dead AIs were replaced on the spot. Deaths happen at the bottom, so newcomers also started at the bottom and died whatever their brain did. Now newcomers enter only at the shuffle.
- Reserves were capped at 10 days, so nobody could live through a bad month and saving up was pointless. The cap is now 40 days.
