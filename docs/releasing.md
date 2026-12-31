# Releasing

Nothing is published automatically until a maintainer sets this up.

## First: check the name

`thinkairson` was free on PyPI on 30 December 2026. PyPI names are first come, first served, and only
publishing reserves one. That says nothing about trademarks: search for "ThinkAirson" and "Airson" in
the Indian, WIPO, EUIPO and USPTO registers before the first release.

## Once

1. Turn on private vulnerability reporting, which SECURITY.md refers to.
2. On PyPI, add a trusted publisher for the project: this repository, workflow `release.yml`,
   environment `pypi`. No token is needed.
3. In the repository settings, create the environment `pypi` and require a reviewer. Do
   this before the first release: without it, the workflow publishes with no approval.

## Each time

1. Set `__version__` in `src/thinkairson/__init__.py`, and date the entry in CHANGELOG.md.
2. Wait for CI to pass on `main`. It covers Linux and Windows.
3. Run the opt-in tests against real services; CONTRIBUTING.md says how.
4. Create a GitHub release with the tag `v` plus the version. The workflow checks that they match,
   tests, builds, and publishes after a reviewer approves.
