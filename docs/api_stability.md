# API Stability & Versioning Policy

**Status:** in force as of v1.0.0, updated for v2.0.0. This document is the authoritative statement of
what "stable" means for verimetrics and supersedes looser wording in earlier
roadmap entries.

## What is the public API

The public API is **exactly** the names exported from `verimetrics` via
`__all__` in `verimetrics/__init__.py` (`print(verimetrics.__all__)` lists
them): the estimators, `etable`, `boottest`, `PanelContext`,
`TimeSeriesContext`, the result classes and the error and warning classes.

Plus the package version string `verimetrics.__version__`.

Everything else is **not** public and may change without notice:

- Anything prefixed with a leading underscore (`_internal`, `_gmm_core`,
  `_capture_call`, `_version`, private helpers, module-internal classes).
- Positional / keyword argument *ordering* of functions not in `__all__`.
- The exact text of `summary()` / error messages (treat them as human-readable,
  not machine-parseable). The error and warning *classes* are public: code
  may catch `vm.CollinearityError` and rely on it.
- `tests/` and `docs/` (except this policy and the tutorials, which are
  documentation, not API).

## Semantic versioning commitment

verimetrics follows [SemVer](https://semver.org):

- **MAJOR** (`x.0.0`): a breaking change to the public API.
- **MINOR** (`x.y.0`): new functionality in a backwards-compatible way.
- **PATCH** (`x.y.z`): backwards-compatible bug fixes.

A change is **breaking** if it alters the behavior or signature of anything in
`__all__` in a way that could break correct calling code, including:

- removing a public function/class or renaming it;
- removing or renaming a public keyword argument;
- changing the *meaning* of an existing argument (e.g. a different default that
  changes results);
- changing the type/structure of a returned result object's documented public
  attributes, including the `tidy()` column names.

A bug fix that moves a number toward the Stata or R reference is a fix, not a
break, and ships in a PATCH or MINOR release with a CHANGELOG entry.

## Deprecation policy

No breaking change to the public API may be made **without a deprecation
cycle**:

1. The old behavior is kept and emits a `DeprecationWarning` (or, for removal of
   an alias, a `FutureWarning`) describing the replacement and the version in
   which it will be removed.
2. The deprecation is documented in the release notes and in this file's
   "Deprecations" table below.
3. The removal happens only in the next **MAJOR** version (or later).
4. Emergency security fixes are the only exception and are called out
   explicitly.

2.0.0 was the one planned exception: it made all the breaking changes at once,
without a deprecation release, so that the 2.x line can stay stable. The
[migration page](migrating_to_2.0.md) lists every change.

Stable result objects are frozen (`_freeze()`) and expose immutable, named
`pd.Series` / `pd.DataFrame` outputs. Adding *new* public attributes to a
result object is non-breaking; removing or renaming one is breaking.

## Optional dependencies

Several estimators depend on optional extras (`[nls]`, `[rd]`, `[plot]`).
Importing / calling such an estimator without the extra installed raises a clear
`ImportError` naming the extra to `pip install` — this is expected behavior, not
a breaking change. `sympy` (NLS) and `rdrobust`/`rddensity` (RDD) are optional;
the relevant estimators degrade to documented fallbacks where one exists.

## Deprecations

| Version | Item | Replacement | Removal planned |
|---------|------|-------------|-----------------|
| —       | —    | —           | —               |

No deprecations are active. 2.0.0 removed everything deprecated in 1.x in one
release; [migrating_to_2.0.md](migrating_to_2.0.md) lists each change.

## Known limitations

- `did_cs(..., vcov="HAC")` is a **project convention**, not an externally
  validated variance estimator, and warns with `ConventionWarning`. Use the
  default clustered standard errors for publication.
- `PanelContext.re` keeps classical (`"iid"`) standard errors by default
  until its robust default is checked against Stata.
- `nlogit()` is not implemented (see `docs/nlogit-recon.md`).
- `synth.predict()` and `synth.plot()` raise `NotImplementedError` by design.
