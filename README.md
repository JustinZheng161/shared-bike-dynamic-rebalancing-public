# Shared-Bike Rebalancing — Public Code Utilities

This public repository contains only generic, non-sensitive utilities for event-level mixed-integer dispatch experiments and vectorized panel-feature construction. It does **not** contain the study’s raw or cleaned data, forecasts, numerical results, figures, manuscript files, reviewer responses, or internal audit logs.

The complete research archive is maintained separately in a private repository. Public files are reusable software components and do not reproduce the manuscript’s numerical claims without the private data and configuration.

## Included utilities

`src/optimization_patches.py` provides a reusable cached HiGHS MILP structure and a vectorized lag/rolling-feature constructor. `src/subnetwork-selection.py` provides data-free utilities for ranking station incidence and reporting a caller-chosen threshold. These functions accept caller-supplied station geometry and data objects; they do not download or embed project data.

## Privacy boundary

Do not add CSV, ZIP, JSON station feeds, PNG/SVG figures, DOCX/PDF manuscripts, reviewer files, experiment outputs, or private configuration to this repository. Use the private research archive for those materials.

## License

The included code is released under the MIT License. The manuscript, research data, derived outputs, figures, reviewer materials, and private configurations are not covered by this public release.
