# Sandbox 10 – The tower with enough food

Code and data behind the @kieen_sandbox video **"I Put AIs in a Platform-Style Prison. There Was Enough Food."**

132 AIs live in a tower of 66 floors, two per floor. Once a day a table goes down from the kitchen, carrying exactly one plate for every living AI. Whatever the floors above leave is all the floors below get. Once a month everyone is shuffled to a random floor. The only thing evolution rewards is the number of days an AI survives.

There is enough for everyone. Floor 66 ends up with nothing. Then the tower gets changed three times (a voice, some kindness, a vote) to see whether a better tower makes better AIs.

This is an independent experiment inspired by the premise of the film *The Platform* (2019). It is not affiliated with the film, and it does not retell its plot.

## Key results

| Version of the tower | Mean lifetime | Food wasted | Plates reaching floor 66 |
|---|---|---|---|
| Hand-written: everyone takes exactly 1 plate | nobody dies | 0% | **2 per day** |
| Hand-written: 1 AI in 20 grabs more | – | 36% | 0 (floor 33 gets 14 of the 68 it needs) |
| Evolved AIs, no change (control) | 21.2 days | 72% | **0** |
| They can send signals (3 seeds) | 21.3 days | 72% | **0** |
| 20% kind AIs added (3 seeds) | 21.1 days | 73% | **0**, and no kind AI is left |
| They vote on a limit (3 seeds) | 22 to 32 days | 48 to 69% | **0** |
| 1-plate law imposed from day one | 31.8 days | 50% | **0** |

Means of the last 50 generations, from [`results/compare_summary.txt`](results/compare_summary.txt).

- **Destroying food disappears, waste does not.** Food ruined on purpose falls from 21% to 0% within a few generations. Total waste goes from 68% to 73%.
- **Overeating is a survival strategy.** Six plates a day on floor 1 fill an AI's reserves to 39 days, enough to live through a whole month without a single plate.
- **Three votes, three histories.** From the same starting AIs, the tower settled on 2 plates, on 1 plate, or on 3 plates and then on no law at all.

![Phase A: waste and plates taken](docs/phaseA.png)
![Three runs of the voting tower](docs/votes.png)

The named characters (Milo, Otto, Wren, Kai, Sage, Rowan, Nell) are real AIs from the logs; see [`results/characters.md`](results/characters.md).

## Check the numbers in the video

```
pip install -r requirements.txt
python verify_video_numbers.py
```

This compares the claims in the narration with the files in `results/`. It takes a few seconds plus a short compile the first time.

## How it works

- **Brains:** each prisoner is a small neural network (649 weights in phase A). They are not chatbots or language models, they cannot plan in words, and nothing here says they feel anything.
- **Evolution:** 264 genomes, 60 towers x 360 days per generation, selection by days survived, Gaussian mutation. No reward for sharing, no penalty for greed.
- **Actions:** wait, eat 1 plate, grab (take 2, spill 1), hide food, block, steal hidden food, destroy, eat hidden food, or take the last energy of a cellmate that has almost none left.
- **The chef** evolves separately towards its own idea of a perfect dish and gets no information from below.

The full rules are in [`DESIGN.md`](DESIGN.md); every parameter is in [`sandbox10/config.py`](sandbox10/config.py).

## Run it yourself

Python 3.10+. The `.bat` files are for Windows; on any system, run the Python commands.

| Step | Command | Output |
|---|---|---|
| 1. Check the arithmetic | `python validate.py` | `results/validate_summary.csv` + charts |
| 2. Phase A: evolve for 1,500 generations | `python evolve.py` (`--resume` to continue) | `runs/phaseA/` |
| 3. Phase B: change the tower, 11 runs of 800 generations | `run_phaseB.bat`, or `python evolve_b.py --mode rule --seed 1` etc. | `runs/phaseB/` |
| 4. Compare the versions | `python compare.py` | `runs/phaseB/compare_*.png` |
| 5. Follow one tower day by day | `python story.py runs/phaseA` | `runs/phaseA/story_gen.../` |
| 6. Read one AI's life | `python characters.py <story folder> --life 424` | text biography |
| Control without the chef | `python evolve.py --no-chef --out runs/phaseA_nochef` | `runs/phaseA_nochef/` |

To try it quickly: `python evolve.py --gens 30 --towers 12 --out runs/quick`, then `python story.py runs/quick`.

The code uses Numba threads (60 at most; set `SANDBOX_THREADS` to change it). One generation of phase A takes about 7 seconds on 2 CPU cores, so the full experiment is meant for a many-core machine.

**About reproducing it exactly:** on one machine, the same seed gives the same result. Between different CPUs, floating-point rounding slowly pulls runs apart: a re-run on another machine matched `results/phaseA_metrics.csv` digit for digit for the first 8 generations and then drifted. Expect the same overall pattern but different individual AIs, so your AI #424 will not be Milo.

## Files

- `sandbox10/`: engine, evolution, chef, parameters, charts
- `results/`: the numbers used in the video. `rule_s2`, `rule_s3` and `rule_s1` are runs 1, 2 and 3 in the video.
- `plot_results.py`: redraws the charts in `docs/`

Checkpoints and daily logs are not included. The per-generation files of the signal, kindness, imposed-law and no-chef runs are not included either; the first three are summarised in `compare_summary.txt`.

## Honest limits

- A median vote became law, and which law won looks like drift: with 132 voters no single ballot matters. Three seeds show that different histories are possible, not how likely each one is.
- The AIs vote before the shuffle, but they do know which floor they are on.
- A law limits taking, not carelessness: grabbing still knocks a plate to the floor, which is why a 1-plate law still wastes about half the food.
- The energy rules are simplified (one plate = one day, up to 40 days of reserves). This is a model of a dilemma, not of people or of any real society.

## Licence

MIT, see [`LICENSE`](LICENSE).
