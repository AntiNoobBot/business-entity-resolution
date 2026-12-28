# Project roadmap

The repository contains a historical ML competition archive and a reusable,
dependency-free evaluation toolkit. The archive is preserved for provenance;
new development should focus on the toolkit.

## Near-term proposals

- Validate the distribution in a clean environment and document building a wheel.
- Add more synthetic edge cases for entity identifier handling and ambiguous ownership.
- Explore faster threshold sweeps that avoid repeated sorting while preserving exactly the same metrics.
- Document independent, held-out evaluation examples contributed without proprietary or personal data.

## Potential later work

- Evaluate memory-efficient streaming for larger scored candidate files.
- Add additional evaluation measures only when their definitions, singleton
  conventions and tests are clear.

This is a proposed development roadmap, not a schedule or evidence of downstream
users. Contributions and feedback are welcome through GitHub issues.
