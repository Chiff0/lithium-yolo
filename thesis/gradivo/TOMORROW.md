# What is left on the machine (Jetson)

## Done
* **Ladder, 10 repeats** (`bench/results/ladder-20261215-224506/`): `stats.md`, `thesis/tabele/lestvica_statistika.tex`,
  `thesis/tabele/primerjava.tex`, figure `thesis/slike/ladder.pdf`.
* **Accuracy, 4 800 COCO images** (`bench/results/accuracy-full-20261215-210853/summary.txt`).

## Also done: 15W power-mode benchmark (`bench/results/modes-final/15W/`)
180 cases, no errors, 5 repeats; fetched, with `stats.md` and figures. It replicates the ladder run (fps within 0.7 %).
**The Jetson is idle now.**

## Needs YOU (sudo password / reboot), in this order
1. **MAXN** (no reboot needed). Switch, answer `no` if it asks to reboot, then measure and fetch:
   ```bash
   ssh -t chiff0@192.168.55.1 'echo no | sudo nvpmodel -m 2'
   STAMP=modes-final bench/mode_now.sh
   STAMP=modes-final bench/mode_now.sh fetch
   ```
2. **Idle-floor experiment** (needs the 15W mode again, so switch back first; asks sudo, ≈ 30 min, restores everything):
   ```bash
   ssh -t chiff0@192.168.55.1 'echo no | sudo nvpmodel -m 0'
   bench/floor/run.sh
   ```
3. **7W** (needs a reboot):
   ```bash
   ssh -t chiff0@192.168.55.1 'sudo nvpmodel -m 1'     # answer YES, the Jetson reboots (~1 min)
   STAMP=modes-final bench/mode_now.sh
   STAMP=modes-final bench/mode_now.sh fetch
   ssh -t chiff0@192.168.55.1 'sudo nvpmodel -m 0'     # answer YES, back to 15W
   ```
4. **Cross-mode figures** once all three folders exist:
   ```bash
   bench/.venv/bin/python bench/plot_modes.py bench/results/modes-final
   ```

Or open the session and say "go": I run all of it and only stop at the password prompts.

## Writing (your part)
* **Chapter 3**: `thesis/gradivo/03_pogon_dejstva.md` (all facts, final numbers) + `thesis/poglavja/03_pogon.tex` (skeleton).
  Figures 2.1, 2.2, 3.1, 3.2 are in.
* Chapter 5 already has the generated tables and the corrected claims in its notes (read them: TensorRT with graphs is 2 %
  faster, lithium has 6 % lower energy per frame).
* Fill the placeholders in `diploma.tex` (name, mentor, VIS title and topic text, acknowledgements).
