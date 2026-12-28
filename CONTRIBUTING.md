# Contributing

Keep changes focused and attach the evidence needed to evaluate them. Run the standard-library tests and repository audit from the README before submitting a change.

For a new ML result, record the exact data/split identity, candidate recipe, feature schema, dependency versions, random seeds, thresholds, singleton convention, runtime, and measured score. Clearly label development, untouched validation, and leaderboard measurements. Candidate recall and oracle scores must remain separate from model metrics.

Use synthetic fixtures in tests. Do not add challenge data, trained weights, real entity examples, credentials, or generated submission outputs to Git. Treat the historical scripts as an archive: put new experiments in a new folder and explain their relationship to the original work.


## Development workflow

1. Fork and clone the repository, then create a branch for one focused change.
2. Use Python 3.12 or newer. The reusable toolkit has no runtime dependencies.
3. Run the full suite from the repository root:

   ```bash
   PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python -m unittest discover -s tests -v
   python scripts/check_repository.py
   ```

4. Add a synthetic test for a new behavior or regression and update the relevant documentation.
5. Open a pull request with the rationale and test results. Do not change historical reports to reflect new results.

For feature ideas and bug reports, use minimal synthetic examples. Describe the
expected behavior, actual behavior and Python version. The [roadmap](docs/roadmap.md)
lists possible directions, not commitments or release dates.
