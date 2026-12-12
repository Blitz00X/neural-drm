# Reproduce the Neural DRM revisit study

Run the commands from this folder. The archived measurements and their code are self-contained. No external datasets, network calls, accounts or model downloads are needed after installing packages.

## Environment

The original CPU runs used Python 3.12.3, NumPy 1.26.4, pandas 2.1.4, SciPy 1.11.4, PyTorch 2.14.1+cpu and g++ 13.3 with C++17 on Linux. Matplotlib 3.6.3 rendered the figures. PyTorch and a compiler are optional for working with the measurements. A different numerical environment can change learned labels and tie decisions. The stored grids preserve the realized worlds.

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B verify_exact.py
python -B check_paths.py
```

The first command after setup checks the finite model with integer weights, using translation symmetry to fix the first observation. The second uses an independent Python queue and connected components on deterministic subsets. It checks the original solver's necessary path conditions separately from the later solver's exact decisions.

## Rebuild the experiments

Use a disposable copy of the study to avoid replacing the shipped measurements. The scripts write raw intermediate files to the indicated working directory and put final tables in `results/`. Install a CPU build of PyTorch for the neural scripts. A Linux C++17 compiler named `g++` is used only by the feedback simulations, where a small shared library is compiled in a temporary directory. Full training may take tens of minutes or more. Default seed ranges match the study.

```bash
work=$(mktemp -d)
python -B exact.py
python -B bounds.py
python -B terrain.py --out "$work/terrain"
python -B navigation.py --out "$work/navigation"
python -B summarize.py --terrain "$work/terrain" --nav "$work/navigation"
python -B route_controls.py --out "$work/feedback"
python -B followups.py --routes "$work/feedback"
python -B matched.py --out "$work/paired"
```

The following preplanned follow-ups use different teacher seeds. They can run independently once the numerical dependencies are installed.

```bash
python -B spatial.py --out "$work/spatial"
python -B followups.py --spatial "$work/spatial"
python -B same_task.py --out "$work/task"
```

The optional switch `--workers 2` can speed up the teacher experiments on a suitable CPU. The per-seed files are finalized atomically. If interrupted, resume from the first incomplete seed with `--first` or, for terrain.py, `--start`. The end seed is exclusive. Always combine the entire prespecified range.

To render the figures, install Matplotlib and run `python -B figures.py`. To check earlier studies, use their own instructions in [decision](../decision/README.md) and the [repository guide](../../README.md).

## How to read the files

* [exact.csv](results/exact.csv) and [sessions.csv](results/sessions.csv) record the whole-label, bitwise, list, entropy and session calculations. Accuracy and fidelity use fractions. Information is in bits. Divide by three for a fraction of the initial target entropy. Retention is the probability of keeping the error before any redraw.
* [terrain.csv.gz](results/terrain.csv.gz) and [change.csv.gz](results/change.csv.gz) contain one record per world and condition. Seen, near and far refer to the 256 sampled locations, 768 remaining locations in their quadrant and 1,024 in the diagonal quadrant. The player columns refer to the observed sample and are repeated across regions. The final-column display scores integrate over unobserved independent errors in this experiment. A short digest links teacher outputs across treatments.
* [grids.csv.gz](results/grids.csv.gz), [world.csv.gz](results/world.csv.gz), [missions.csv.gz](results/missions.csv.gz) and [routes.csv.gz](results/routes.csv.gz) retain the original learned maps and every navigation outcome. Read the 4,096-character label string as text. Each outcome field in routes is a bit set. Bit i corresponds to mission i for that seed and distance. Bits are numbered from the least significant end. The four outcomes are mutually exclusive. The oracle field records potential connectivity on the intersection, and detour is the excess path length summed over one-shot successes.
* [boards.csv.gz](results/boards.csv.gz), [trips.csv.gz](results/trips.csv.gz) and [feedback.csv.gz](results/feedback.csv.gz) hold the later grids, missions and feedback trials. A negative first or oracle distance means no path. Hits include every blocked step. Moved counts actual movements, including travel before an abandoned attempt. The length design fixes the clean trip length. The pairs design keeps tree endpoints and allows length to shorten. The tree is shared by both designs.
* [matched.csv.gz](results/matched.csv.gz) has one trip per row. The deterministic layout generator is in [matched.py](matched.py). The five layouts preserve connected open area. The two methods of pairing errors are separate analyses of the same base randomization. Never add them as independent worlds.
* Tables ending in `_effects.csv` report differences of fractions. Multiply by 100 for percentage points. The columns positive and negative count signs across paired units. In summaries of a single rate they count worlds with positive or negative values, not change relative to another arm. The two independent samples in the terrain versus tree contrast are resampled separately.
