# Contributing

Geospatial methods, documentation, translations, reproducible bug reports, and
code contributions are welcome. Open an issue before substantial changes and
include enough context to reproduce the problem, such as the dataset, date,
configuration, and expected and actual behavior. Do not share credentials or
data you cannot publish.

## Local checks

Use Python 3.12, [uv](https://docs.astral.sh/uv/), and Node.js. Install the
locked Python dependencies including test tools, run the tests, and build the web
application:

```bash
uv sync --frozen --extra dev
uv run --frozen pytest -q
cd web
npm ci
npm run build
```

Some data-dependent tests skip when the corresponding processed rasters are not
available. Report skipped checks and data provenance with your pull request.
Keep the observation window, reference assumptions, coverage and uncertainty
explicit; InSAR estimates are not independently validated ground truth.

Fork the repository, make a focused change on a branch, and open a pull request
describing the change and checks performed. Never commit credentials or data
you do not have permission to publish.
