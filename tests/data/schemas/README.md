# Schema fixtures

Committed reference fixtures for the serialization data models, one per schema version.
Each fixture is the instance-level twin of the frozen schema document of the same version under `schemas/` at the repository root.

The layout is `{name}/{name}-{version}[-{variant}].json`, where `{version}` is `X.Y.Z` for a frozen schema or `X.Y.Z.dev` for one still in development.
A filename carries only the release part of the version; the exact development counter lives in the `schema_version` stamp inside the file.

Every fixture here is read through its live model on every test run, so a model change that alters what a file looks like shows up as fixture drift.
Run `tadpl-admin fixtures refresh` after changing a development schema, and `tadpl-admin fixtures freeze` when finalizing one.

## Variants

A `-{variant}` suffix marks a further fixture of the same schema at the same version, so a composite model can cover more than one branch of its optional and union fields, and a fixture derived from a real file can sit beside a synthetic one.
No schema in this package has a variant yet.
Each variant is checked, refreshed, frozen, and version-paired independently.

Adding one means writing the file, listing its `(name, variant)` pair in `tests/test_serialization_io.py`, and canonicalizing it with `fixtures refresh` while the version is still in development.
Generate the file by serializing a model rather than hand-authoring it: a hand-edited payload value round-trips cleanly, so nothing but review would catch it.

## Reserved variant names

`as_shipped` preserves bytes exactly as a real shipped file produced them, and is never rewritten by the tooling.
`canonical` is its canonicalized twin; comparing the two pins how a shipped file is normalized on read.
`fixtures refresh` regenerates the twin only while its version is in development.
Once finalized, the twin is immutable and a mismatch requires a schema-version bump.

The pair exists for a schema that shipped in real files whose spelling the current code no longer writes: both spellings must keep reading, and the `as_shipped` fixture is what records that.

## Retired fixtures

A fixture under a schema's `retired/` subdirectory is expected to be *rejected* by current code with an `ArchiveReadError`.
A fixture is retired when the current model genuinely can no longer validate that shape and no migration covers the gap; retiring it is how a read contract ends, asserting the new behavior rather than merely no longer testing the old one.
`MIN_READ_VERSION` does not drive this on its own: it gates old readers refusing new files, and says nothing about new code refusing old ones.

## Coverage

Run `tadpl-admin fixtures coverage` to see what these fixtures exercise, which is the question to ask when finalizing a version, because a frozen fixture cannot be widened without a `SCHEMA_VERSION` bump.
A schema embedded in another schema's tree is exercised by the container's fixture as well, since every embedded tree carries its own version stamp, so a sub-model's coverage is the union over the whole tree rather than just its own fixtures.
Gaps in the report are information, not failures: nothing obliges a composite model to hold every sub-schema its own schema admits.

A schema that cannot have a fixture is recorded, with the reason, in `NO_FIXTURE` in `tests/test_schema_fixtures.py`.

## Fixtures derived from real files

`tadpl.tests._minify_for_fixtures.minify` reads a real archive, takes a small representative subset, and writes it back as JSON:

    python -c "
    from tadpl.tests._minify_for_fixtures import minify
    minify('real_file.fits', 'tests/data/schemas/{name}/{name}-{version}-{variant}.json')
    "

How to subset an object depends on its type, so the package that defines a schema supplies the function that does it, as an entry point in the `tadpl.minifiers` group named after the schema.
The entry point loads a callable that takes the object read from the archive and returns a smaller object of the same type.
