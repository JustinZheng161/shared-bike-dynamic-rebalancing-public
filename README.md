# Shared-Bike Rebalancing — Public Code Utilities

This public repository contains only generic, non-sensitive utilities for event-level mixed-integer dispatch experiments and vectorized panel-feature construction. It does **not** contain the study’s raw or cleaned data, forecasts, numerical results, figures, manuscript files, reviewer responses, or internal audit logs.

The complete research archive is maintained separately in a private repository. Public files are reusable software components and do not reproduce the manuscript’s numerical claims without the private data and configuration.

## Included utilities

`src/optimization_patches.py` provides a reusable cached HiGHS MILP structure and a vectorized lag/rolling-feature constructor. `src/subnetwork-selection.py` provides data-free utilities for ranking station incidence and reporting a caller-chosen threshold. These functions accept caller-supplied station geometry and data objects; they do not download or embed project data.

## Validate the public utilities

Install the dependencies in `requirements.txt`, then run:

```sh
python -m unittest discover -s tests -v
```

These tests exercise small in-memory examples only. In the panel utility, `time_block`
must parse on one common time basis and be unique per station and source month. Lag
numbers count prior rows in sorted time order by default. For a feed expected to
have one row per hour, call `build_vectorized_features(flow, expected_interval="1h")`.
The optional check rejects unequal spacing between consecutive observations in the
same station/month panel. It does not insert observations, require clock-hour
alignment, or validate the panels' start/end coverage. Intervals are elapsed
durations, so use timezone-aware timestamps when a local clock changes.
The station ranking breaks incidence ties by increasing station ID; pass large IDs as integers or
integer strings, not floating point. The dispatch utility takes nonnegative integer
need and supply counts, and nonnegative distances and carbon parameters. `capacities`
is retained in its existing constructor for callers; the model uses the supplied
need, supply, vehicle capacity and optional carbon budget as constraints.

## Privacy boundary

Do not add CSV, ZIP, JSON station feeds, PNG/SVG figures, DOCX/PDF manuscripts, reviewer files, experiment outputs, or private configuration to this repository. Use the private research archive for those materials.

## License

The included code is released under the MIT License. The manuscript, research data, derived outputs, figures, reviewer materials, and private configurations are not covered by this public release.
