# Secondary sensitivity to the simulated player's budget

Defined after the first 96 worlds and before reading the aggregated 256-world replication. The replication is already running. This is an exploratory analysis of the **same** stored traces. The primary endpoint remains 60 actions and at most three collisions.

Evaluate the full and partial binary policies on every pair of collision limits (0, 1, 2, 3, 5, unlimited) and total action limits (48, 54, 60, 72, unlimited). A collision costs one action. The recorded policies do not know the chosen limits, so truncating a recorded trace is valid for them. A different policy optimized for a particular budget could perform differently. Compare each noisy gap to the corresponding clean gap within each world. Use the same world-level bootstrap draws at every setting. Compute the planned 3 / 60 cell again from the raw traces. Report all cells, including losses and flat results.

The zero-collision unlimited-action case measures first-try reachability. The unlimited/unlimited case measures intersection connectivity. In the initial 96 worlds a change in the assumed budget changed absolute scores. Check whether the effect on the lead is stable across those choices and report its decomposition by policy. These cells share observations and cannot be counted as independent confirmations.
