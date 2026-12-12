# Reproduce the Neural DRM revisit study

Run the commands from this folder. The archived measurements and their code are self-contained. No external datasets, network calls, accounts or model downloads are needed after installing packages.

## Environment

The original CPU runs used Python 3.12.3, NumPy 1.26.4, pandas 2.1.4, SciPy 1.11.4, PyTorch 2.14.1+cpu and g++ 13.3 with C++17 on Linux. Matplotlib 3.6.3 rendered the figures. PyTorch and a compiler are optional for working with the measurements. A different numerical environment can change learned labels and tie decisions. The stored grids preserve the realized worlds.

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B verify.py --full
```

The check works on the archived measurements in a temporary directory. A fresh environment with the three pinned packages is sufficient for the statistical and mathematical checks. It verifies integer likelihoods, exact four-visit inequalities, finite-horizon certificates, sampled path replays and every derived table. The optional `--full` also solves 28 small labeled linear programs. With PyTorch and g++ installed, add `--train` to refit the first world in each family. Use `--only-training` to repeat just those refits. Keep Python assertions enabled.

## Independently replay all 46,080 central trip outcomes

The separate [standard-library audit](audit_trips.py) uses the saved true and estimated maps. It reconstructs all full and binary routes in the clean and scattered conditions on 96 worlds and all three conditions on 256 new worlds. It does not call the C++ simulation, SciPy or the study’s other path helpers.

```bash
python -I -B audit_trips.py --workers 2
```

It checks the first displayed distance, the true intersection distance, the collision count and the number of movements on every recorded trip, then checks all ten completion totals. This tests the navigation calculation given those estimates. Use the training option above to test the process that generated selected estimates.

## Rebuild the experiments

Use a disposable copy of the study to avoid replacing the shipped measurements. The scripts write raw intermediate files to the indicated working directory and put final tables in `results/`. Install a CPU build of PyTorch for the neural scripts. A Linux C++17 compiler named `g++` is used only by the feedback simulations, where a small shared library is compiled in a temporary directory. Full training may take tens of minutes or more. Default seed ranges match the study.

```bash
work=$(mktemp -d)
python -B exact.py
python -B bounds.py
python -B limits.py
python -B terrain.py --out "$work/terrain"
python -B navigation.py --out "$work/navigation"
python -B summarize.py --terrain "$work/terrain" --nav "$work/navigation"
python -B route_controls.py --out "$work/feedback"
python -B followups.py --routes "$work/feedback"
python -B matched.py --out "$work/paired"
```

Install Matplotlib for the last command, which also renders the sensitivity figure. The following training follow-ups use different teacher seeds. The confirmation audit and pooled summary require the original same-task measurements.

```bash
python -B spatial.py --out "$work/spatial"
python -B followups.py --spatial "$work/spatial"
python -B local_match.py --out "$work/local"
python -B local_summary.py --local "$work/local"
python -B same_task.py --out "$work/task"
python -B same_summary.py --task "$work/task"
python -B confirm.py --audit --out "$work/audit"
python -B confirm.py --out "$work/confirm"
python -B confirm_summary.py --confirm "$work/confirm"
python -B policies.py --out "$work/policies"
python -B sensitivity.py
```

The optional switch `--workers 2` can speed up the teacher experiments on a suitable CPU. The per-seed files are finalized atomically. If interrupted, resume from the first incomplete seed with `--first` or, for terrain.py, `--start`. The end seed is exclusive. Always combine the entire prespecified range.

To render the figures, install Matplotlib and run `python -B figures.py` and `python -B additional_figures.py`. Build the offline example with `python -B demo.py`. For a Turkish starting view use `python -B demo.py --lang tr --out demo-tr.html`. To check earlier studies, use their own instructions in [decision](../decision/README.md) and the [repository guide](../../README.md).

## How to read the files

* [exact.csv](results/exact.csv) and [sessions.csv](results/sessions.csv) record the whole-label, bitwise, list, entropy and session calculations. Accuracy and fidelity use fractions. Information is in bits. Divide by three for a fraction of the initial target entropy. Retention is the probability of keeping the error before any redraw.
* [terrain.csv.gz](results/terrain.csv.gz) and [change.csv.gz](results/change.csv.gz) contain one record per world and condition. Seen, near and far refer to the 256 sampled locations, 768 remaining locations in their quadrant and 1,024 in the diagonal quadrant. The player columns refer to the observed sample and are repeated across regions. The final-column display scores integrate over unobserved independent errors in this experiment. A short digest links teacher outputs across treatments.
* [grids.csv.gz](results/grids.csv.gz), [world.csv.gz](results/world.csv.gz), [missions.csv.gz](results/missions.csv.gz) and [routes.csv.gz](results/routes.csv.gz) retain the original learned maps and every navigation outcome. Read the 4,096-character label string as text. Each outcome field in routes is a bit set. Bit i corresponds to mission i for that seed and distance. Bits are numbered from the least significant end. The four outcomes are mutually exclusive. The oracle field records potential connectivity on the intersection, and detour is the excess path length summed over one-shot successes.
* [boards.csv.gz](results/boards.csv.gz), [trips.csv.gz](results/trips.csv.gz) and [feedback.csv.gz](results/feedback.csv.gz) hold the later grids, missions and feedback trials. A negative first or oracle distance means no path. Hits include every blocked step. Moved counts actual movements, including travel before an abandoned attempt. The length design fixes the clean trip length. The pairs design keeps tree endpoints and allows length to shorten. The tree is shared by both designs.
* [matched.csv.gz](results/matched.csv.gz) has one trip per row. The deterministic layout generator is in [matched.py](matched.py). The five layouts preserve connected open area. The two methods of pairing errors are separate analyses of the same base randomization. Never add them as independent worlds.
* Tables ending in `_effects.csv` report differences of fractions. Multiply by 100 for percentage points. The columns positive and negative count signs across paired units. In summaries of a single rate they count worlds with positive or negative values, not change relative to another arm. The two independent samples in the terrain versus tree contrast are resampled separately.
* The finite optimization uses integer primal and dual witnesses in [certificates.json.gz](results/certificates.json.gz). The checks recalculate scores from the masses. [LIMITS.md](LIMITS.md) describes the reduction and the separate entropy calculation.
* [spatial.csv.gz](results/spatial.csv.gz) contains the globally matched counts. Local matching stores masks and the actual predictions per cell as digit strings. Read them as text. In [local_summary.csv](results/local_summary.csv), columns for wrong display, clean label and third label are conditional on an altered location. They are undefined on clean displays.
* The same-task world records contain the 4,096 teacher categories. Observed and predicted passability arrays are 512 bytes encoded as hexadecimal strings, most significant bit first. Unpack with `check_paths.unpack`. The labels in the underlying grid and the binary passability maps are distinct. Each trip row stores the two path distances, collisions and successful moves before termination. A feedback or travel limit is applied to that trace. Failure categories first assign unreachable trips, then excess collisions and finally excess total actions.
* The independent replication records have the same packed format. Its comparison table separates the independent sample from the combined sample. The budget grid uses −1 for an unlimited budget. The orientation study stores a bit set of 24 outcomes per field. Orientation 0 is the original ordering. Rotations and reflections are alternative tie choices on the same worlds.


## Verification coverage

The saved study has 20 raw tables, 27 rebuilt summary and bound tables, and five specialized probability, entropy and certificate files. The default check also compares the generated HTML against the committed version. Independent Python traversal checks 2,880 initial route conditions, 180 feedback trials, 56 mandatory counts, 180 matched-layout trials, 330 initial same-task outcomes and 288 replication outcomes. The complete replication and policy programs check their own invariants on every trip. Running the training replay checks selected seeds separately from recomputing all summaries. The study files were generated on CPU. Timing and equivalence across other PyTorch builds have not been evaluated.
