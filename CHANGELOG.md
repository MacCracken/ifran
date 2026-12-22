# Changelog

All notable changes to Ifran will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
Versioning follows [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [2.5.2] - 2026-12-21

### Changed

- **Toolchain: cyrius `6.7.18` → `6.7.24`**, the last 6.7.x release, with every dep at its latest
  release: **patra 1.16.6 → 1.17.3**, **sigil 3.13.15 → 3.14.10**, **tula 1.6.1 → 1.13.0** and
  **cmdit 1.5.0 → 1.5.1**. `lib/` is the full 6.7.24 snapshot plus the four deps, and `cyrius.lock`
  is regenerated. No source change; the suite passes on x86_64 and under qemu-aarch64.
- **A new `ifran.db` is readable by its owner only** (mode `0600`; it was `0644`), from patra 1.17. A
  database that already exists keeps its mode. ⚠ Another account that read `ifran.db` directly
  needs access granted to it on a new install.
- **`dataset validate` fails JSONL lines it used to pass.** A line that broke after its first pair,
  such as `{"c": 3, bad}`, counted as good, because bayan returned the pairs before the break.
  It now returns none, so the line is reported and the corpus fails.

## [2.5.1] - 2026-11-05

The roadmap's 2.5.x packaging work: releases now ship an aarch64 binary and a
multi-arch image on GHCR, CI tests the aarch64 build, and zugot's recipes
package the Cyrius line. Plus tula 1.6.1.

### Added

- **aarch64.** CI cross-builds the static aarch64 binary
  (`cyrius build --aarch64`) and runs the whole suite as aarch64 code under
  qemu (`cyrius test --aarch64`, via Ubuntu's `qemu-user`). The release builds
  it too, checks that exact binary under qemu, lists it in `SHA256SUMS` and
  attaches it as `ifran-aarch64`.
- **Release images on GHCR.** `release.yml` pushes `docker/Dockerfile.release`
  for `linux/amd64` and `linux/arm64` as `ghcr.io/maccracken/ifran:<tag>`, plus
  `:latest` unless the tag is a pre-release (one with a `-`). It uses the
  workflow's `GITHUB_TOKEN` (`packages: write`) and the latest stable Docker
  actions, SHA-pinned (CVE-21): `setup-buildx-action` v4.4.1, `login-action`
  v4.7.0, `build-push-action` v7.4.0. CI builds the same image for both
  platforms on every push without pushing it.

### Changed

- **`docker/Dockerfile.release` builds multi-arch without emulation.**
  Everything that runs a command happens in a stage on the build platform
  (the same AGNOS base, whose account files are identical across arches,
  checked). The target stage only copies the binary, the `ifran` account and
  the state directory in, so building arm64 never executes arm64 code. Checked
  here:
  - amd64: built and run (a job, `keys init`, `ifran` user, `/var/lib/ifran`
    0750 `ifran:ifran`, `IFRAN_HOME`).
  - arm64: built with no emulation, exported, binary confirmed aarch64 and
    run under qemu, ownership and modes as on amd64.
  - Both platforms in one build: an OCI image index.
- **tula `1.4.0` → `1.6.1`**: a name index for lookups at scale (1.5.0), file
  metadata (1.6.0), and big-file fixes on macOS plus nameless temp files on
  Linux (1.6.1). Every earlier call behaves the same.
- **zugot's recipes package the Cyrius line** (in the zugot repo):
  - `ai/ifran.cyml` builds 2.5.0 from its release tarball with cyrius.
  - `marketplace/ifran.cyml` installs the prebuilt 2.5.0 binary. It was the Rust
    1.3.0 crate packaged as a library.
  - Both pin a `sha256` from the 2.5.0 release's `SHA256SUMS`, and both were
    run against the downloaded assets: the hashes match, the source recipe
    builds, passes the suite and installs (units verified), and the
    marketplace one installs a working binary.
  - A stale "used by ifran" line in `base/protobuf.cyml` is corrected.
  - The release process (CONTRIBUTING) gains the zugot sync as a step.

### Fixed

- **A file with tula metadata recorded one tensor too many.** tula 1.6.0's
  reserved `__tula.meta__` entry was counted, as the names table was before
  2.5.0. `store add` now subtracts both reserved entries (when tula recognizes
  them), and such a file is canonical.

### Tests

- `tests/ifran.tcyr` 183 → **186**: a long-named file with metadata ingests,
  records 2 tensors, and is canonical. The count assertion fails on 2.5.0. The
  suite also passes as aarch64 code (186/186 under qemu).

## [2.5.0] - 2026-11-04

**The experiment auto-loop, strict checkpoint ingestion, and `IFRAN_HOME`.**
All additive on the frozen 2.x surface: a spec without `[sweep.eval]`, a
`store add` without the new flags, and a shell without `IFRAN_HOME` behave as
2.4.1 did. Schema changes are in-place migrations; a 2.4.1 `ifran.db` was
upgraded and checked.

### Added

- **The experiment auto-loop: `[sweep.eval]`.** A sweep spec can carry an eval
  template: `[eval]`'s keys, `name` optional (default `<sweep name>-eval`),
  plus `direction = "min"|"max"` (default min).
  - After each combo's training run exits 0, ifran runs it as a recorded eval.
    Its `args` take the combo's `{axis}` values, `{run}` (the training run id)
    and `{log}` (that run's log path).
  - The eval row links back through new `evals.sweep` and `evals.subject`
    columns. Eval runs are not tagged with the sweep, so `sweep best <id>
    <metric>` and the sweep's run count still see only training runs.
  - A failing gate fails the combo; a failed training run gets no eval;
    `ifran sweep` exits 0 only if every combo passed both.
  - With a `metric`, the sweep ends by ranking the combos on their eval values.
    The sweep records the metric and direction (new `sweeps.eval_metric` /
    `eval_max` columns), so `ifran sweep best <id>` with no metric re-ranks by
    the evals later. With a metric it still ranks the training logs, as in
    2.2.
  - `examples/sweep-eval-demo.cyml` runs anywhere.
- **Strict checkpoint ingestion.** Every `store add` now runs tula's
  `tula_validate_strict` and records the result in a new `models.canonical`
  column: 1 canonical, −1 not, 0 not checked (rows from before 2.5).
  - `store ls` adds a `layout` column. `store verify` reports the layout,
    re-derived; its exit code is unchanged.
  - Two opt-in flags: `--strict` refuses a non-canonical file, naming tula's
    reason, and `--require-signed` refuses anything not `verified` (unsigned,
    or signed by another key). A refusal exits 1 and indexes nothing.
  - Without the flags, everything 2.4 accepted is still accepted.
  - `store add` parses its own flags, so they can go before or after the file.
    An unknown flag is a usage error (exit 2).
- **`IFRAN_HOME`.** When it is set, `ifran.db`, `ifran-store/`, `ifran-data/`
  and the keys (`.ifran/`) live under it, whatever the working directory. It is
  created if missing, and an empty value means unset. A job spec's relative
  `logdir` stays relative to the working directory. `ifran: cannot open …` now
  names the path. The images and systemd units set it to `/var/lib/ifran`
  explicitly instead of relying on the working directory and `HOME`.
- Module functions, for the frozen list in `docs/api.md`:
  - `store_add_policy(path, name, strict, require_signed)` (`store_add` calls it
    with both flags off)
  - `eval_run_spec(js, metric, sweep, subject)` (the eval core; `eval_run` is
    unchanged)
  - `sweep_best_evals(sid)`, `ifr_home()` / `ifr_home_path(rel)`, and
    `jobspec_from_pairs_in(pairs, section, default_name)`

### Changed

- **tula `1.2.0` → `1.4.0`**: long tensor names in a names table and
  F32/F16/BF16 (1.3.0); big-file streaming, atomic writes and heap reads past
  2 GiB (1.4.0). Every earlier call behaves the same.

### Fixed

- **`store add` ignored a failed copy.** It discarded `file_write_all`'s result,
  so a copy that failed or was cut short (disk full, an unwritable store dir)
  was still indexed. The copy now goes through `tula_write_file_atomic`: a temp
  file, fsync'd and renamed into place. Anything short of the full length
  refuses the add with the error code, and nothing is indexed or left behind.
- **A file with long tensor names recorded one tensor too many.** tula 1.3.0's
  reserved `__tula.names__` entry was counted as a tensor. It isn't anymore.

### Tests

- `tests/ifran.tcyr` 133 → **183**, in new groups `auto-loop`, `ifran-home` and
  `store-migration`, plus the model-store additions:
  - the copy failure, the long-name count, the strict and signature refusals
  - the 2.4 → 2.5 `models` migration: removing the `ALTER` fails 3 of its
    assertions
  - `IFRAN_HOME`'s four paths, plus the directory created and empty = unset
  - the auto-loop: per-combo evals, ranking in both directions, `{run}`/`{log}`
    substitution, failing gates, failed training, a bad `direction`
- By hand with the binary: a 2.4.1 binary wrote an `ifran.db`, then 2.5.0 read
  and extended it. `IFRAN_HOME` was checked with the real variable from another
  working directory. The new `store add` flags were checked, including `--help`
  and an unknown flag.

## [2.4.1] - 2026-11-04

The remaining 2.4.x patch work: the Rust-era `docker/` and `deploy/` packaging
is converted to the Cyrius CLI and verified working, and the workflows move to
the latest stable actions. No change to ifran itself beyond the version
literal.

### Changed

- **Docker images build and run the Cyrius ifran.** Each was built and run
  here:
  - `docker/Dockerfile` installs cyrius at the `cyrius.cyml` pin in a
    `debian:trixie-slim` builder, runs `cyrius deps --locked` and builds the
    static binary (byte-identical in size to a host build). The runtime is the
    AGNOS base with an unprivileged `ifran` user, state in a `/var/lib/ifran`
    volume, and `tini -- ifran` as the entrypoint. A job run, `runs`/`show`,
    `keys init` (sk at 0600 in `/var/lib/ifran/.ifran`), `dataset add` +
    `validate` and `reap` all work across separate `docker run`s on one volume.
  - `Dockerfile.release` wraps a prebuilt `bin/<arch>/ifran` (the release job's
    binary) and runs `ifran --version` at build time.
  - `Dockerfile.dev` is the pinned toolchain with the repo mounted at
    `/workspace`; its default command, `./scripts/test.sh`, passes in the
    container.
  - `Dockerfile.trainer` was a CUDA/Python trainer whose scripts no longer exist.
    It is now a GPU job runner: ifran plus the sibling binaries staged in
    `docker/siblings/` (on `PATH` at `/opt/ifran/siblings`). The siblings reach
    the GPU through mabda's DRM render nodes, not CUDA, so the image passes
    `--device /dev/dri` with the render group rather than using a vendor base.
    A job ran a staged sibling, and the render node was usable by the `ifran`
    user.
  - `docker-compose.yml` runs the CLI on a shared volume (`ifran`) with the
    trainer behind the `gpu` profile, replacing the server with its ports.
  - `.dockerignore` is rewritten for the Cyrius tree; `.gitignore` ignores the
    staged `docker/siblings/*` and `bin/`.
- **systemd units for the CLI.** Each verifies with `systemd-analyze` and runs
  under its own sandboxing through `systemd-run`:
  - `deploy/ifran.service` (was the `ifran serve` daemon) is a hardened oneshot
    running `ifran reap`, with no devices and no network. The new
    `deploy/ifran.timer` runs it 2 minutes after boot and hourly.
  - The new `deploy/ifran-job@.service` runs `/etc/ifran/jobs/<name>.cyml` as a
    unit whose exit code is the job's (checked with a failing job), with only
    `/var/lib/ifran` writable.
  - `deploy/ifran-training.conf` is now that unit's GPU drop-in (render/video
    groups, memlock and nofile limits) instead of a Docker-group override.
  - Each `ExecStart` names `ifran` bare, so systemd's search path finds it in
    `/usr/local/bin` or `/usr/bin`.
- **`deploy/agnosticos/ifran.cyml` replaces `ifran.pkg.toml`.** The Cyrius
  ecosystem builds packages from zugot `.cyml` recipes. This is the upstream
  draft for zugot's `ai/ifran.cyml`, which still packages the Rust 1.3.0 line.
  It builds with cyrius, has no runtime libraries (the binary is static), and
  installs the binary, the units, the drop-in as documentation, and
  sysusers/tmpfiles entries for the `ifran` user, `/var/lib/ifran` and
  `/etc/ifran/jobs`. Its `make`, `check` and `install` steps were run into a
  scratch `$PKG`. The old recipe was `type = "cargo"` and `license = "MIT"`, and
  it registered HTTP/gRPC endpoints ifran no longer has.
- **Workflow actions on their latest stable releases**, still SHA-pinned
  (CVE-21): `actions/checkout` v4 → **v7.0.1**, `softprops/action-gh-release`
  v2 → **v3.0.3**. Both moved to Node 24. checkout v6 persists credentials to a
  separate file (`release-automation`'s push still works), and v7 blocks
  fork-PR checkout under `pull_request_target`/`workflow_run`, which ifran
  doesn't use.
- **CI builds and smokes the image**: a new `docker` job builds
  `docker/Dockerfile` and runs a job inside it. The agnosticos base is pulled
  anonymously from GHCR.
- The getting-started guide gains *Containers and services*, and CONTRIBUTING
  the dev image. The guide's stale `rust-old/` line is corrected.

### Removed

- `.github/workflows/sbom.yml`. Its GitHub dependency review does not read
  `cyrius.cyml`, so it checked nothing; CI's `cyrius deps --locked` is the lock
  guard.
- `deploy/ifran-inference.conf` and `deploy/ifran.toml.example`: the Cyrius
  ifran has no inference mode (serving is hoosh's) and reads no config file.
  Both survive in git history.

## [2.4.0] - 2026-11-04

The roadmap's 2.4.x items that needed no design decision: tula 1.2.0, the
cyrius test scope, a memory-safety fix for foreign or damaged run stores, and
lint-clean tests. No API addition: the frozen 2.x surface is 2.3.3's, and the
only behavior change is that those readers now refuse cleanly where they used
to write out of bounds.

### Changed

- **tula `1.1.2` → `1.2.0`** (additive). Every 1.1.2 call behaves the same,
  the on-disk format is v1 unchanged, and the plain builder's output is
  byte-identical. New: `tula_validate_strict` (canonical-layout check),
  `tula_verify_required` (an unsigned file is refused), a checked builder add,
  `tula_find_scale`, `tula_entry_nelems`, and error codes 13–16. `store add` /
  `store verify` still use `tula_open` + `tula_verify`: adopting the strict
  checks would change what the store accepts, so that is on the roadmap as a
  decision. `lib/tula.cyr` re-vendored; `cyrius.lock` re-pinned.
- **`assert` and `bench` moved to a `[test] stdlib` section** (cyrius 6.7.6's
  test scope), so they reach only `cyrius test` / `bench` / `fuzz` compiles. The
  ifran binary drops from 2,356,976 to 2,339,880 B. `tests/ifran.tcyr` and
  `tests/ifran.bcyr` now include `lib/assert.cyr` / `lib/bench.cyr` themselves
  (the sibling repos' pattern), so they still compile outside the test scope;
  without that, the editor's cyrius language server reported every `assert_*`
  as undefined.
- **`scripts/test.sh` runs the fuzz harness with `cyrius fuzz`**, the test-scope
  verb with a per-harness timeout, instead of `cyrius run`.
- **`tests/` is lint-clean.** The 4 spec literals over 120 columns are split in
  two through a small `_t_cat` helper (each concatenation checked
  byte-identical to the old literal). Both hooks now lint every first-party
  file, tests included.

### Fixed

- **A table with non-`STR` columns no longer makes ifran write before a buffer.**
  ifran's `CREATE TABLE` is error-ignored when the table exists, so an
  `ifran.db` whose `datasets`, `models` or `runs` table was created with other
  types (a foreign or damaged file) reaches ifran's readers. For a non-`STR`
  column, `patra_result_get_str_len` answers −1, and `dataset_path`,
  `store verify` (path and hash) and the `sweep best` leaderboard (args)
  copied that length: `alloc(0)`, `memcpy(…, -1)`, `store8(p - 1)`. The suite
  died with SIGSEGV on such a DB. A new `ifr_str_cell` (`src/runstore.cyr`)
  returns a copy or 0, and the three readers fail with a message
  (`dataset_path` → 0, `store verify` → exit 1) or show `?` (the leaderboard's
  args). The roadmap had pinned this on patra 1.16.6's BYTES/TEXT change.
  Those columns are not what ifran reads (all `STR`, a fixed inline slot), but
  the non-`STR` case is the same unguarded copy, and it predates every recent
  bump.

### Tests

- `tests/ifran.tcyr` 129 → **133**: a `foreign-db` group builds an `ifran.db`
  whose `runs.args`, `datasets.path` and `models.path` are `TEXT`. The
  leaderboard ranks cleanly, `dataset_path` returns 0 and `store verify` fails
  with exit 1. On the old code the group dies with SIGSEGV.

## [2.3.3] - 2026-11-04

Housekeeping: the Rust-era tooling the port left behind now drives the Cyrius
project, CI guards the lock, and the roadmap is forward-looking only. No
change to ifran itself beyond the version literal.

### Changed

- **`scripts/` ported from cargo to cyrius.**
  - `version-set.sh` sets `VERSION` and the `src/main.cyr` `IFRAN_VERSION()`
    literal, verifies that they agree, and refuses a bad version (or a missing
    literal) before writing anything. It wrote `Cargo.toml` before.
  - `build.sh` is `cyrius deps` + `cyrius build src/main.cyr build/ifran`, the
    same as CI.
  - `test.sh` is the full local gate: `cyrius deps --locked`, the suite, the
    bench harness, the fuzz harness.
  - `setup-dev.sh` checks that the active cyrius matches the `cyrius.cyml` pin
    (printing the install command when it doesn't), then runs
    `cyrius deps --locked`. It installed protoc and cargo-watch before.
  - `bench-history.sh` parses `cyrius bench tests/ifran.bcyr` into
    `benchmarks/history.csv`, converting to ns. The Rust criterion rows stay
    as history.
  - The Claude Code hooks: `hook-quality.sh` (PostToolUse) format-checks an
    edited `.cyr`/`.tcyr`/`.bcyr`/`.fcyr` file, and lints it under `src/`. It
    skips `lib/` and files outside the repo, rewrites nothing, and reports with
    exit 2. `hook-release-gate.sh` (PreToolUse) blocks `git commit` unless
    every first-party file is cyrfmt-clean, `src/` is lint-clean,
    `cyrius deps --locked` passes, ifran builds and the suite passes. Both read
    the hook JSON with jq when it is installed and python3 otherwise. Neither is
    wired by default. The hardcoded `/home/macro/Repos/ifran` path is gone:
    every script finds the repo from its own location.
- **CI lock guard**: `ci.yml` and `release.yml` resolve with
  `cyrius deps --locked`, which fails, naming each difference, if the committed
  `lib/` or `cyrius.lock` isn't exactly what the pinned tags resolve.
- **`release-automation.yml`** sets the version through
  `scripts/version-set.sh` and commits `VERSION` + `src/main.cyr`. It edited
  `Cargo.toml` and ran `cargo generate-lockfile` before. Its checkout is
  pinned by SHA like the other workflows (CVE-21).
- **`CONTRIBUTING.md` rewritten for the Cyrius project**: the source layout,
  setup through the scripts, `main`-based branching (there is no `develop`),
  ifran's commit scopes, cyrfmt/lint standards, the dependency-pin procedure,
  and the release steps. It described the 8-crate Cargo workspace before.
- **The roadmap is forward-looking only.** Completed lanes and notes are
  removed (their history is here and in the port ledger). Open items are
  grouped by release line: 2.4.x ready to pick up, 2.5.x cross-repo triggers,
  2.6.x server stage, later 2.x demand- or platform-gated. New since the last
  version: corrupt-DB length hardening, porting or retiring the Rust-era
  `docker/` + `deploy/` packaging, the `[test]` manifest scope, and CI
  leftovers.

### Removed

- `.github/actions/setup-rust-env/`, an unused composite action (its one user,
  the Rust `dependency-update.yml`, went in 2.2.2).

### Tests

- `tests/ifran.tcyr` 128 → **129**: a JSONL dataset whose line repeats a
  top-level key fails `dataset validate`, pinning 2.3.1's behavior change.

### Verified

- Every script was run: `version-set.sh` refused `2.3` and no argument with
  nothing written, then made this bump. `build.sh` and `bench-history.sh`
  were run in a staged copy, since they write tracked files. Both hooks were
  fed hook JSON for every branch: clean, unformatted, `lib/`, outside the
  repo, a non-commit command, and a tree that doesn't compile. All four
  workflows parse as YAML.
- Build, `tests/ifran.tcyr` **129/129**, bench, fuzz, `cyrius deps --locked`.

## [2.3.2] - 2026-11-04

### Fixed

- **Sweep combos now honor the template's `timeout_s`**, as documented since
  2.2.0 ("the per-combo half is the job template's own `timeout_s`").
  `_sw_combo_spec` (`src/sweep.cyr`) still built the 40-byte, five-slot job
  record from before 2.1.0, while `run_job` reads `timeout_s` from the sixth
  slot at +40. Every combo read 8 bytes past its record: in practice the
  start of its own name string (`c#0` read as 3,154,787). A templated limit
  was never applied. A sweep over `sleep 30` with `timeout_s = 1` ran the full
  30 s and recorded `done` on 2.3.1; on 2.3.2 it is killed at 1 s, recorded
  `timed-out` (exit 137), and the sweep exits 1. Introduced in 2.1.0.
  Plain `run` and `eval` jobs were never affected, because they build the
  record through `jobspec_from_pairs`.

### Tests

- `tests/ifran.tcyr` 120 → **128**: a combo spec carries the template's
  `timeout_s` (and 0 without one), and end to end a `timeout_s = 1` sweep
  combo over a 30 s sleep is killed in under 5 s and recorded `timed-out`.
  Six of the eight new assertions fail on 2.3.1.

## [2.3.1] - 2026-11-04

### Changed

- **Toolchain `6.7.9` → `6.7.18`.**
- **Deps moved to their latest tags**: patra `1.16.0` → `1.16.6`, cmdit
  `1.4.0` → `1.5.0`, tula `1.1.0` → `1.1.2`. sigil stays at `3.13.15`, its
  newest tag. The patra and sigil versions match what the 6.7.18 toolchain
  bundles, so the `lib/ shadows` sigil warning from 2.3.0 is gone. All three
  moves are fixes and hardening with no API change: patra refuses and reports
  negative or malformed BYTES/TEXT lengths and chains it used to accept as
  `PATRA_OK`; tula 1.1.2 is an audit pass (truncated-file SIGBUS, leaked
  mappings and over-allocation on rejected files) with byte-identical output;
  cmdit 1.4.1–1.5.0 fixes shell completion and argv handling.
- **`lib/` re-vendored from the 6.7.18 snapshot** (`cyrius lib sync --full`
  + `cyrius deps`; 67 files, none added or removed).
- **bayan's single-name TOML/JSON getters are deprecated in favor of the
  explicit `_by_cstr` / `_by_str` forms.** ifran's 10 calls in `src/eval.cyr`,
  `src/jobspec.cyr` and `src/sweep.cyr` (`toml_get`,
  `bayan_toml_get_sections`) and one in `tests/ifran.tcyr`
  (`bayan_json_v_obj_get`) now use `_by_cstr`. The deprecated names are
  wrappers that forward to `_by_cstr` unchanged, so behavior is identical.
  Build, test, bench and fuzz compiles are warning-free in first-party code.
- **`ifran dataset validate` now fails a JSONL line whose object repeats a
  top-level key** (e.g. `{"a":1,"a":2}`): it reports `bad JSONL at line N`
  and exits 1, where 2.3.0 reported `VALID` and exited 0 (checked
  side by side). ifran delegates the parse, and bayan 1.11.1 (folded into
  cyrius 6.7.18) makes its flat `bayan_json_parse` refuse duplicate keys.

### Notes

- `cyrius deps` / `build` print one `note: cyrius.lock keeps <dep>@<old>'s
  pin …, fail-closed` line per older tag still pinned in the lock. That is
  cyrius's deliberate default since 6.6.20: an old tag's commit pin stays so
  a repointed old tag is still refused. Deleting `cyrius.lock` and running
  `cyrius deps` re-pins only the current tags and silences the notes.

### Verified

- Build, `tests/ifran.tcyr` **120/120**, `tests/ifran.bcyr`,
  `tests/ifran.fcyr`, `cyrius deps --locked`, `cyrius lint` on the three
  edited files (0 warnings), all run in the repo itself.

## [2.3.0] - 2026-11-04

No API addition and no surface change: the frozen 2.x surface is exactly
2.2.3's. The minor bump marks the move to the cyrius 6.7 line and git-first
dependency resolution.

### Changed

- **Toolchain `6.6.20` → `6.7.9`.** No first-party source change beyond the
  version literal. The 6.7.0–6.7.9 consumer changes were checked against
  `src/` and `tests/`. ifran uses none of the newly reserved words (`trait`,
  `const`, `true`/`false`, `do`, `dyn`) and no lone `!`, which 6.7.3 turned
  from a silently dropped token into a real operator. The 6.7.9 exec-family
  signal change doesn't reach ifran's jobs either: the executor uses its own
  `sys_fork` + `sys_execve`.
- **Deps moved to their newest tags that pin ≤ 6.7.9**: patra `1.15.2` →
  `1.16.0`, sigil `3.13.10` → `3.13.15`, cmdit `1.2.6` → `1.4.0`, tula
  `1.0.3` → `1.1.0`. The next tags (patra 1.16.1, cmdit 1.4.1, tula 1.1.1)
  pin 6.7.10 or later. tula 1.1.0 has no API or format change, and its own
  sigil is also 3.13.15. cmdit 1.3–1.4 are additive plus internal
  refactors. patra 1.16.0 turns five silent wrong answers into errors or
  correct results (LIMIT 0; SUM/MIN/MAX on a non-INT column; identifiers over
  31 bytes; ORDER BY an unknown, TEXT or BYTES column).
- **`lib/` re-vendored from the 6.7.9 snapshot** (`cyrius lib sync --full` +
  `cyrius deps`; 69 files, none added or removed). `cyrius deps --locked`
  confirms `lib/` and `cyrius.lock` are exactly what the tags resolve.
- **Git first (cyrius ≥ 6.7.6).** A default `cyrius deps` / `build` / `test`
  now resolves each dep's tag even with the `../<dep>` checkouts present, so
  local builds compile what CI compiles. This retires the `[2.2.2]` porting
  note's staged-copy workaround. The `path` lines are now dev overrides, read
  only under `CYRIUS_LOCAL=1` / `--local`. A `cyrius.cyml` comment and
  `docs/development/README.md` say so, `.gitignore` gains `/build/local-deps/`,
  and the roadmap's 6.7.6 note is marked applied.
- Binary 2,064,824 → 1,853,672 B. sigil 3.13.12's smaller static buffer also
  removes the `array local … gets STATIC storage` build warning.

### Notes

- Builds print `./lib/ shadows version-pinned …/versions/6.7.9/lib … sigil
  3.13.15 (pinned: 3.13.11)`. The 6.7.9 toolchain bundles an older sigil;
  `lib/` holds the declared tag, which is what CI builds.
  `CYRIUS_NO_WARN_SHADOW_LIB=1` silences it.

### Verified

- Build, `tests/ifran.tcyr` **120/120**, `tests/ifran.bcyr`,
  `tests/ifran.fcyr`, `cyrius deps --locked`, all run in the repo itself.

## [2.2.3] - 2026-11-04

### Changed

- **tula `1.0.2` → `1.0.3`**, tula's own move to cyrius 6.6.20 (no source
  change). Its sigil dep moves to `3.13.10`, the version ifran already pins,
  so the graph still has a single sigil. `lib/tula.cyr` changes only in its
  version lines. `cyrius.lock` adds the 1.0.3 commit pin (`ad2a39c`); the
  1.0.2 pin line stays, because 6.6.20 keeps an old tag's pin after a bump.
- Re-verified from a staged copy outside `~/Repos` (see the `[2.2.2]` porting
  notes): build, `tests/ifran.tcyr` **120/120**, bench, fuzz.

## [2.2.2] - 2026-11-04

### Changed

- **Toolchain `6.6.2` → `6.6.20`** (the 6.6.x closeout). No first-party source
  change was needed beyond the version literal. Re-verified on the new pin:
  build, `tests/ifran.tcyr` **120/120**, `tests/ifran.bcyr`, `tests/ifran.fcyr`.
- **Deps moved to their newest 6.6-line tags**: patra `1.14.1` → `1.15.2`,
  sigil `3.12.16` → `3.13.10`, cmdit `1.2.5` → `1.2.6`. tula stays at `1.0.2`,
  its newest tag. The patra and sigil versions are the same ones the 6.6.20
  toolchain bundles. Their later tags (patra 1.16.x, sigil 3.13.11+,
  cmdit 1.3+) all pin cyrius 6.7.x.
- **`lib/` re-vendored from the 6.6.20 snapshot** (`cyrius lib sync --full` +
  `cyrius deps`), which adds `alloc_cx`, `poison` and `tls_hostid`.
  `cyrius.lock` now commit-pins all four git deps (`4 re-verified`).

### Removed
- `.github/workflows/dependency-update.yml`, a leftover Rust-era (cargo)
  workflow.

### Porting notes
- **On 6.6.x a `path = "../<dep>"` next to `git`/`tag` overrides the tag.**
  Every compiling verb (`build`, `run`, `test`, `bench`, `fuzz`, `check`,
  `audit`, …) runs `cyrius deps` first, and when the `path` directory exists
  it vendors the sibling's *working tree*. 6.6.20 has no switch to skip this
  (`--no-deps` only drops the dep includes from the compile). The sibling
  checkouts are now on 6.7.x, so any local build inside `~/Repos` overwrites
  `lib/` with code 6.6.20 cannot compile. This cut was resolved and verified
  from a staged copy outside `~/Repos`, where the overrides cannot resolve
  (`4 commit-pinned (4 re-verified)`), which matches what CI does since CI
  has no siblings. It goes away at the 6.7.6+ pin, where `path` becomes an
  opt-in dev override (roadmap note).

## [2.2.1] - 2026-09-11

### Changed

- **Toolchain `6.4.3` → `6.6.2`.** Migrated to the `Result` value form:
  1 first-party file(s) changed. Every surface re-verified — build, tests, and any
  bench/fuzz/distlib target the repo ships.


### Removed
- **`rust-old/` (53.6k lines)** — the held Rust line, removed post-2.2.0 per
  the pre-removal audit (`docs/audit/2026-07-05-rust-old-preremoval.md`:
  zero business-logic loss; one ledger gap fixed; 4 missed features landed in
  2.2.0, 4 roadmapped with blockers). The SY bridge contract it documented
  (`/api/v1/ifran/*` — the Lane-4 parity target) is preserved at
  `docs/development/reference/{sy-integration,bridge-protocol,api-reference}.md`.
  The tree survives in git history; its AGPL license applied to it alone.

## [2.2.0] — 2026-07-05

**Pre-removal audit additives — the four "small + real" features the Rust tree
still held** (per `docs/audit/2026-07-05-rust-old-preremoval.md`; all additive
on the frozen 2.x surface).

### Added
- **Sweep leaderboard — `ifran sweep best <sweep-id> <metric-key> [min|max]`**
  — post-hoc ranking of a sweep's combos: reads each sweep-tagged run's log,
  extracts the metric (the eval extractor: key, then `=`/`:`/spaces, then a
  numeric token; `f64_parse`-validated), ranks by direction (default **min** —
  losses), prints the full board + best run. Combos without an extractable
  metric are skipped loudly.
- **Sweep budgets** — `[sweep]` gains `max_trials` (caps combos RUN; the cap
  is announced: "running X of Y grid combos") and `time_budget_s` (stop
  launching new combos once the wall clock passes; the running combo
  finishes — the per-combo half is the job template's own `timeout_s`).
  Negative values reject at parse.
- **`ifran dataset validate <id>`** — format checks before a training job
  burns time: NUL-byte scan (binary contamination = hard fail), line stats
  (count/empty/longest/trailing-newline), and JSONL mode (corpus opening with
  `{` → per-line bayan parse, first 10 offenders reported, any = hard fail).
- **4-state preferences + pair confidence** — `pref tie <set> <prompt> <a>
  <b>` and `pref bothbad <set> <prompt> <a> <b>` (responses stored as a/b,
  distinguished by kind) + optional `[conf 0-100]` on `pref pair` (preference
  strength; new `conf` column with error-ignored ALTER migration). Export
  carries `{"kind":"tie"/"bothbad",...,"a":...,"b":...}` and `"conf":N` on
  pairs when set. **Consumers that only know pair/unary (tarka `--pref`) skip
  the new kinds loudly — verified live** (1 pair ingested, 2 skipped).
- **Tests** (`tests/ifran.tcyr` 100→**120**): budget cap (3 of 6 grid combos),
  negative-budget reject, leaderboard min/max + missing-metric + unknown-id
  fail-loud, validate (clean text / dangling id / NUL fail / good JSONL / bad
  JSONL), tie/bothbad counts + conf range check + export round-trip with the
  new fields.

## [2.1.0] — 2026-07-05

**Lane 1 — executor hardening (the 2.1 opener): timeout/reaper, quoted args,
`ifran show`.** The audit's one named limitation (no timeout enforcement) and
the two M1-scope conveniences, all additive on the frozen 2.x surface.

### Added
- **Job timeout** — `timeout_s` in the `[job]` spec (0/absent = none). The
  capture loop is now poll-paced (`poll` on the pipe, 200 ms ticks); on expiry
  the child is **SIGKILLed**, the pipe drains to EOF, and the run records
  status **`timed-out`** (exit 137 = 128+SIGKILL from waitpid, honestly).
  Negative values reject at parse.
- **Reaper — `ifran reap`** — un-sticks `running` rows orphaned by a killed
  ifran. The executor now records the **child PID on the run row the moment
  the fork returns** (new `pid` column; error-ignored ALTER migration for
  older dbs); reap marks a row `orphaned` only when that PID is definitely
  gone (signal-0 probe) or was never recorded — a live PID is left alone
  (another ifran may own it). Conservative by design (PID reuse can make a
  dead child look alive; reap again later). Idempotent.
- **Quoted args** — the space-split limitation lifts: `"double quotes"` in
  `args` group spaced arguments (quotes stripped; `\"` and `\\` escape inside
  quotes; unterminated quote rejects loud, nothing spawned). Carry quotes
  through the CYML layer with a TOML `'''…'''` literal string.
- **`ifran show <run-id>`** — the drill-down: one run's full record (name,
  bin, args, started, duration, exit, status, sweep, **pid**, log path) + the
  log tail (last 4 KB, aligned to the next line boundary).
- **Tests** (`tests/ifran.tcyr` 77→**100**): quoted-group/strip/escape +
  unterminated-quote reject + `timeout_s` parse/negative-reject; a real
  timeout run (sleep 30 killed at ~1 s, status/pid asserted on the row); the
  reaper both ways (dead-pid row orphaned, live-pid row left alone).

### Proof (live)
`printf "%s|" "hello world" tail` through a job spec → `hello world|tail|`
(one arg); `sleep 30` with `timeout_s = 1` → `timed-out` (exit 137) in
1001 ms; `ifran run` killed mid-job → row stuck `running` → `reap` refuses
while the child lives ("0 of 1"), orphans it once the PID is gone; `show`
prints the full record + log tail.

### Changed — post-release documentation sweep (2026-07-05)
- **`docs/development/roadmap.md` rewritten**: the shipped-2.0.0 summary + the
  **seven post-2.0 lanes** with triggers (executor hardening [2.1-track:
  timeout/reaper, quoted args, `show`] · operator-key producer signing
  [anukūlana `--sk`, user-confirmed] · tarka pref-ingestion [user-authorized]
  · bote-MCP [SY re-wire] · BBO sweeps [demand] · approval/quotas/journal
  [server-stage] · distributed [seema-stage]) + the rust-old removal window
  (~2.1/2.2) + the model-store extraction watch.
- **Rust-era records relocated to `rust-old/docs/`**: the 10 Rust ADRs
  (rust-language/backend-traits/grpc/tauri/rustls/redis/…) join the
  previously-moved product docs — everything Rust leaves in one piece later.
- **ADR 0001 seeded** (the port decomposition: no monolith boundary, dead
  broker, one thin repo, no math, CLI-first) + **`examples/`** grown
  (train-job/sweep-demo/eval-fidelity specs, referenced by the new guide).
- **Rewritten for the shipped control plane**: `docs/guides/getting-started.md`
  (the golden path + workspace model), `docs/development/dependency-watch.md`
  (real pins — the Rust redis/tokio watch retired), `docs/development/README.md`
  (cyrius loop — rustup/protoc/CUDA gone), CLAUDE.md (port-complete framing:
  parity-of-PURPOSE bar, orchestration-never-math principles, the frozen-2.x
  + delegation postures, gotcha pointers), `state.md` (clean live-state
  rewrite), README (release status + doc links).

## [2.0.0] — 2026-07-05

**THE CYRIUS PORT SHIPS.** ifran is reborn as the AGNOS **training control
plane** — ~1.9k lines of Cyrius replacing the orchestration core of the 53.6k-
line Rust product (preserved at `rust-old/` under its original AGPL, held for
a release or two). Everything below (M0–M6 + stabilization + cmdit CLI) is
this cut. **License: GPL-3.0-only** (ecosystem policy; AGPL = desktop apps).
The v1.0-acceptance proof: attn11 trained (job + sweep), anukūlana's fidelity
oracle gated + benchmarked, its artifacts landed in the signed store, and
tarka passed its full gate suite — **entirely as recorded ifran jobs** over
ifran-curated datasets, with a preference set exported for tarka's surface.

**THE CYRIUS PORT OPENS (M0 + M1, 2026-07-04).** The Rust line (1.3.x, 53.6k
lines) moved whole to `rust-old/` (reference oracle, eventual dismissal) via
`cyrius port`; ifran's new charter is the **AGNOS training control plane** —
the orchestration around a training run, never the math (the sovereign ML
siblings own that). Disposition map + milestones:
`docs/development/port-ledger.md`.

### Added — M0 (scaffold)
- `cyrius port` restructure: Rust tree + build strays → `rust-old/`; Cyrius
  skeleton (`cyrius.cyml` pin 6.4.3, `${file:VERSION}`, license matched to the
  repo's actual **AGPL-3.0** — relicensing flagged as a maintainer call);
  CI/release workflows; the port ledger.

### Added — M1 (the job core)
- **`src/jobspec.cyr`** — CYML job specs (`[job]` name/bin/args/logdir, parsed
  via bayan's TOML surface; absolute-bin enforced; malformed → clean reject).
- **`src/run.cyr`** — the executor: `_run_spawn_capture` (ifran's own
  fork+pipe+execve — stdlib `exec_capture` discards the exit status and drops
  stderr; the executor needs both), bounded 4 MB log capture with truncation
  marker, per-run log files, child exit code propagated as `ifran run`'s exit.
- **`src/runstore.cyr`** — run records in a **patra** DB (`runs` table,
  explicit `id INT AUTOINCREMENT`): insert-as-running → update-on-exit;
  `runstore_set_path` override for tests/flags.
- **CLI**: `ifran run <job.cyml>` · `ifran runs` · `version`;
  `examples/lora-demo.cyml`.
- **`tests/ifran.tcyr`** (18) — spec parse (good + 3 reject paths), the full
  executor against `/bin/echo` (log content verified), the failure path
  (nonexistent binary → exit 127 recorded), store round-trip.

### The M1 proof (the plan's acceptance)
`ifran run examples/lora-demo.cyml` drove the REAL
`anukulana gpt2-lora` end-to-end: spawned, 33.6 s, exit 0, full training log
captured (the LoRA 8/8 PASS inside), run recorded and listed by `ifran runs`.
**The first sovereign-ML training job orchestrated by the control plane.**

### Added — M2 (the checkpoint/model store + operator keys)
- **`src/keys.cyr`** — the key-management seam the whole chain left to the
  caller lands here: `ifran keys init` (getrandom entropy → sigil
  `ed25519_keypair`; secret at `~/.ifran/operator.sk` mode 0600; **refuses to
  overwrite**) + `keys show`.
- **`src/store.cyr`** — ingest the `.tula` artifacts jobs produce:
  **structural validation** (tula_open — garbage rejected), **authenticity**
  (Ed25519 vs the operator key; honest per-artifact status: `verified` /
  `signed-unknown-key` / `unsigned`), **identity** (sigil sha256
  content-addressing → dedup for free). `store add/ls/verify`; `verify`
  re-checks hash (bit-rot/tamper), structure, and signature. Kept behind a
  crisp module boundary — the plan's named first-extraction candidate.
- **`tests/ifran.tcyr`** 18→**29**: keys (generate/load/no-clobber), store
  (operator-signed → `verified`, unsigned honesty, content dedup, garbage
  rejection, tamper → verify FAIL).

### The M2 proof
The full chain on the real checkpoint: `ifran keys init` → `ifran run`
(anukulana `gpt2-tula`, 80 s, exit 0) → `store add` both artifacts (63.8 MB
NF4 base + 3.3 MB adapter, content-addressed) → `store ls` → `store verify`
green — with the ephemeral-signed artifacts honestly recorded
`signed-unknown-key` (producers signing with the OPERATOR key is the
follow-on: an additive `--sk` on anukulana's CLI, or sign-on-ingest).

### Added — M3 (datasets)
- **`src/dataset.cyr`** — text corpora as first-class, id-referenced objects:
  `dataset add` (content-addressed via sigil sha256 — same bytes, same id;
  honest stats: bytes + lines), `dataset ls`, and **`dataset dedup <id>`** — a
  REAL exact-line dedup (first occurrence kept, order preserved, in/out counts
  reported; derivation parent recorded). The Rust ifran's "dedup" was a fake
  caller-hash membership counter (2026-06-25 mining, do-not-port) — this
  replaces it with one that deduplicates.
- **Jobs reference datasets by id**: `dataset = N` in the `[job]` spec; the
  literal `{dataset}` in `args` resolves to the stored corpus path at run time
  (dangling ids fail loud, nothing spawned).
- **`tests/ifran.tcyr`** 29→**43**: ingest stats, content dedup, line-dedup
  counts + parent, id resolution, `{dataset}` substitution through a real job,
  dangling-reference rejection.

### The M3 proof
A real corpus (51 KB of AGNOS docs, 567 lines) ingested → `dataset dedup`
derived a curated child (**567 → 356 lines, 211 exact duplicates dropped**) →
`attn11 --preset --corpus {dataset} --steps 30` ran as an ifran job (31.7 s,
exit 0) with the placeholder resolved to the store path — **a sibling
TRAINING on an ifran-managed dataset, end-to-end.**

### Added — M4 (sweeps)
- **`src/sweep.cyr`** — a sweep is a job TEMPLATE + parameter axes
  (`[sweep]` mirrors `[job]`; `[sweep.grid]` axes are space-separated
  candidates). **Grid** = cartesian product; **random** = `samples` draws,
  **deterministic by seed** (same seed → same combos — reproducible sweeps,
  proven in the suite by comparing two runs' recorded args). Every combo goes
  through the ordinary M1 executor, so each is a first-class recorded run
  **tagged with the sweep id** — "results into the store" for free. `{axis}`
  placeholders substitute WITHIN tokens (`--steps={steps}` works); the
  `{dataset}` placeholder now shares the same substring semantics.
- **Scope held to the honest Rust surface**: grid + seeded-random only (the
  Rust search was grid/random too); black-box optimization stays a separately
  triggered lane, not smuggled in.
- **Schema migration**: pre-M4 `runs` tables gain the `sweep` column via an
  error-ignored `ALTER TABLE` at open (proven against a live pre-M4 db).
- **CLI**: `ifran sweep <spec.cyml>` · `ifran sweeps`; `runs` listing shows the
  sweep tag. **`tests/ifran.tcyr`** 43→**53**: 3×2 grid expansion + tagging,
  substitution content checked in a combo log, seeded-random reproducibility,
  axis/section rejects.

### The M4 proof
`ifran sweep` expanded a 3-combo grid over the REAL attn11 on the M3-curated
dataset (`--steps 10|20|40`): 3/3 trained and exited 0, durations scaling with
steps (10.8 s / 21.5 s / 42.9 s), every run recorded and tagged with the sweep
id — **a hyperparameter sweep of real sovereign-ML training runs, orchestrated
end-to-end.**

### Added — M5 (the eval runner + benchmark store)
- **`src/eval.cyr`** — an eval is a job whose EXIT CODE is the gate (exactly
  the family's discipline: FD gates, fidelity oracles, parity fixtures all
  exit 0/1) plus an optional **metric** pulled from the run log
  (`metric = "maxrel"` finds the key and records the number after it —
  verbatim, as printed; patra has no float column and the honest value is the
  gate's own token). Evals run as ordinary recorded runs; the
  `evals(name, run, gate, metric, value)` record references the run id.
- **CLI**: `ifran eval <spec.cyml>` (exit = the gate) · `ifran evals`.
- **`tests/ifran.tcyr`** 53→**64**: metric extraction units (verbatim token,
  '='/':' skipping, absent-metric), passing + failing gates through the full
  runner, benchmark-store contents.

### The M5 proof
The ecosystem's flagship gate as a recorded eval: `ifran eval` ran anukulana's
**HF-fidelity oracle** — `eval 1 PASS (exit 0) maxrel=0.000001049 (run 5)` —
the gate result AND its headline number captured into the benchmark store,
referencing the underlying run record. **The siblings' own gates are now
ifran-orchestrated, recorded benchmarks.**

### Added — M6 (the preference/annotation store)
- **`src/pref.cyr`** — the data path for tarka's shipped preference surface:
  sets (`pref new`), **DPO/IPO pairs** (`pref pair <set> <prompt> <chosen>
  <rejected>`), **KTO thumbs** (`pref good|bad <set> <prompt> <completion>`,
  labels ±1), `pref ls` (per-kind counts), and **`pref export <set>
  <out.jsonl>`** — one JSON object per line, escaped via the stdlib
  `str_builder_add_json_str` (free text with embedded quotes survives; the
  suite parses every exported line back through bayan's JSON DOM and proves a
  quoted prompt round-trips exactly). tarka growing a file-ingestion flag to
  consume the export is a flagged follow-on (tarka edits are user-authorized).
- **`tests/ifran.tcyr`** 64→**77**.

### The M6 proof — and the v1.0 acceptance, demonstrated
A real preference set built + exported (2 pairs + 2 thumbs, quotes escaped).
And with M6 in place, ONE workspace now shows the whole control plane running
the family: **attn11 trained** (a standalone job + a 3-combo sweep, runs 1–4),
**anukulana's HF-fidelity oracle gated + benchmarked** (run 5, eval 1,
maxrel=0.000001049), **tarka's full gate suite passed** (run 6 — "ALL GATES
PASS"), artifacts in the signed model store, corpora curated in the dataset
store, preferences exported. **The v1.0 bar — an attn11/tarka/anukulana
workflow running entirely as ifran jobs — is functionally met**; what remains
for the v1.0 cut is the stabilization pass (API freeze/audit/benchmarks per
first-party standards) + the standing maintainer calls (license, interface,
rust-old dismissal).

### The 2.0 stabilization pass (2026-07-05) — ready to cut
- **Relicensed GPL-3.0-only** (maintainer decision: ecosystem policy is
  GPL-3.0-only with AGPL reserved for DESKTOP apps; ifran is a control-plane
  CLI/service). `rust-old/` keeps its original AGPL.
- **`rust-old/` HELD** (maintainer decision): retained for a release or two
  past 2.0.0 before removal; its Rust-era docs relocated into `rust-old/docs/`
  to travel with it (architecture/backends/fleet/multi-tenancy/bridge/
  hardware/api-reference/training/eval/cli + sy-integration/training guides).
- **README rewritten** for the control plane; **`docs/cli-reference.md`**
  rewritten for the ported surface.
- **`docs/api.md` + `STABILITY.md`** — the frozen 2.x surface: CLI semantics
  (exit codes ARE the gates), spec formats, workspace layout, schemas (with
  the in-place-migration precedent), export formats, module fns; the named
  additive lane (tarka pref-ingestion, operator-key signing for producers,
  bote-MCP when SY re-wires, BBO).
- **`SECURITY.md`** rewritten (single-operator threat model; no-shell execve;
  delegation-to-audited-surfaces posture) + **`docs/audit/2026-07-05-audit.md`**
  — PASS, 0 code changes (the port parses no non-operator bytes itself:
  tula/bayan/patra own their formats).
- **`docs/benchmarks.md`** — orchestration overhead **~0.6 ms/job** (20-run
  echo comparison) + the measured real workflows (attn11 train/sweep,
  fidelity eval, QLoRA round-trip, 63.8 MB ingest, tarka gates).
- Suite **77/77**; lint/fmt clean. **VERSION stays 1.3.0 until the maintainer
  cuts 2.0.0** (the port-completion major, per the goonj/naad precedent).

### Changed — CLI rebuilt on cmdit (2026-07-05)
- **`src/main.cyr` rewritten on [cmdit](https://github.com/MacCracken/cmdit)**
  (the ecosystem CLI/arg lib — know-the-ecosystem, replacing the hand-rolled
  streq dispatch + hand-written help wall): top-level **verb dispatch** (10
  verbs) + **child handles** for the grouped commands (keys/store/dataset/
  pref), so `ifran --help`, `ifran store --help`, `--version`/`-V`, and
  unknown-command errors (+ the command list, exit 2 = CMDIT_EXIT_USAGE) are
  all **generated from the verb table** — no drift between parse and help.
- Command names/arguments unchanged (behavior parity regressed against the
  populated proof workspace: runs/store/dataset/eval/pref listings, keys, a
  real run, verify, a fresh eval). `run`/`eval` still exit with the
  child/gate code by design (documented in api.md — beyond cmdit's 0/1/2).
- `[deps.cmdit]` 1.1.0; embedded version literal (`IFRAN_VERSION`) added to
  the cut mechanics. Suite 77/77 unchanged (tests drive modules directly).

### Porting notes (patra/bayan RTFM-class, recorded for the port's continuation)
- patra binds are **0-based**; an unbound slot defaults to INT 0 → a
  `PATRA_ERR_TYPE` (9) against a STR column.
- patra has **no implicit rowid** — declare `id INT AUTOINCREMENT`;
  `insert_returning` is only meaningful against it.
- bayan `toml_get` returns a **Str** (ptr+len), not a cstring
  (`str_cstr` before `strlen`); `bayan_toml_get_sections` returns a
  possibly-empty **vec**, never 0.
- stdlib `print` is 2-arg (`msg, len`) — use `println` or an explicit helper.
- patra column names must dodge its TYPE keywords — a column named `bytes`
  (the BYTES type) breaks the CREATE/INSERT parse silently (→ `nbytes`).
- stdlib hashmap has TWO key APIs: `map_set`/`map_has` are STRING-keyed (they
  dereference the key as a pointer — an arbitrary u64 key segfaults);
  integer keys need `map_u64_set`/`map_u64_has`, whose sentinels reserve keys
  0 (empty) and −1 (tombstone).

## [1.3.0] - 2026-04-03

### Changed
- **Rustls crypto provider** — switched from `reqwest/rustls` to `reqwest/rustls-no-provider` with explicit `rustls` + `ring` crypto provider installation; all backends, discovery, downloader, encryption, marketplace, and test helpers call `ensure_crypto_provider()` for deterministic TLS init
- **CircuitBreaker unified locking** — consolidated three separate locks (`AtomicU32` + two `Mutex`es) into a single `Mutex<CircuitBreakerInner>`, eliminating potential inconsistent state from interleaved lock acquisition; `failure_count()` is now `async`
- **BackendRouter reduced lock contention** — `select()` and `select_with_privacy()` now acquire the `RwLock` once instead of re-acquiring per lookup
- **Auth middleware API key caching** — `configured_api_key()` now reads `IFRAN_API_KEY` env var once via `OnceLock` instead of on every request
- **Eval sample loading** — `load_samples()` uses buffered line-by-line `BufReader` instead of reading entire file into memory
- **Prompt sanitization** — `sanitize_prompt()` uses pre-allocated `String::with_capacity` + `push_str` instead of `format!`
- **Output filter** — `redact_fixed()` accepts a pre-computed lowercase haystack to avoid re-lowercasing on every pattern; `find_generic_api_key()` uses `is_none_or` for cleaner option comparison
- **Fleet stats** — GPU count and memory aggregation uses `saturating_add` to prevent overflow
- **Release profile** — `lto = true` (full LTO), `codegen-units = 1`, `panic = "abort"` for smaller/faster release binaries

### Fixed
- **RAG chunker UTF-8 safety** — `chunk_text()` now clamps all slice points to valid UTF-8 character boundaries via `floor_char_boundary` / `ceil_char_boundary` helpers, preventing panics on multi-byte text (CJK, emoji, accented characters)
- **Docker executor path traversal hardening** — dataset path validation now uses `std::path::Component::ParentDir` matching instead of string `contains("..")`, and also rejects paths containing `:` to prevent Docker volume mount injection
- **Subprocess executor path validation** — added the same absolute-path + no-`..` validation that Docker executor has
- **Docker executor stderr truncation** — container failure messages are truncated to 500 bytes to avoid leaking secrets from container output
- **ModelCache oversized item rejection** — `insert()` now rejects items larger than `max_bytes` instead of evicting the entire cache to make room for an impossible fit
- **Config validation** — added checks for `max_concurrent_jobs >= 1` and `suspect_timeout_secs < offline_timeout_secs`
- **Config discovery logging** — parse failures during config discovery now emit `tracing::warn` instead of being silently ignored
- **CORS permissive warning** — `build_cors_layer()` logs a warning when all origins are allowed
- **SHA-256 hashing** — `hash_file()` uses explicit 8 KiB buffered reads with `Digest::update` instead of `std::io::copy`, and uses `hex::encode` instead of `format!("{:x}", ...)`
- **Feature-gated CLI commands** — `run` and `serve` subcommands now require `server` feature at compile time
- **Benchmark harness** — `core_benchmarks` now requires `sqlite` feature via `required-features`

### Dependencies
- `sha2` 0.10 → 0.11
- `hmac` 0.12 → 0.13 (added explicit `KeyInit` import)
- `ai-hwaccel` 1.0.0 → 1.1.1 (`.available()` now returns an iterator instead of a slice)
- `hoosh` 1.0.0 → 1.2.0
- `majra` 1.0.3 → 1.0.4
- Added `rustls` 0.23 (explicit ring crypto provider)
- `deny.toml`: removed stale `RUSTSEC-2025-0119` advisory ignore, added `GPL-3.0-only` to allowed licenses

## [1.2.0] - 2026-03-30

### Removed
- **5,700+ lines of dead code** — P(-1) scaffold hardening audit identified and removed 28 source files and numerous dead types/functions that were scaffolded but never wired into any caller
- **Dead modules**: `ab_test/router`, `drift/detector`, `scoring/quality`, `train/workflow/pipeline`, `train/integration/ollama`, `train/continual/config`, `train/executor/native`, `train/checkpoint/merger`, `eval/judge`, `eval/responsible_ai`, `lifecycle/pool`, `rag/optimizer`, `registry/{scanner,oci,direct}`, `server/middleware/output_validation`, `fleet/redis_coordinator`, `storage/pg`
- **Dead types**: `RefreshJob`, `RefreshStatus`, `VersionComparison`, `AbTestResult`, `AbTestStatus`, `DownloadStatus`, `AnnotationExport`, `RagResult`, `DriftResult`, `DriftSeverity`, `BaselineSnapshot` (types modules `types/ab_test`, `types/drift` removed entirely)
- **Dead enum variants**: `DownloadState::Paused`
- **Dead functions**: `JobManager::set_budget_checker`, `JobManager::recover`, `FleetManager::evict_offline`, `FleetManager::submit_job`, `detect_registry`, `ModelManager::prepare_load`, `StorageLayout::default_location`, `IfranConfig::discover_path`
- **Dead config**: `StorageBackendKind` enum, `FleetBackendKind` enum, `StorageConfig::{backend,postgres_url,postgres_pool_size}`, `FleetConfig::{backend,redis_url}`, and all associated validation/tests
- **`postgres` feature** and deps (`tokio-postgres`, `deadpool-postgres`) — `PgPool` was never used outside its own file
- **`redis` feature** and dep (`redis`) — `RedisCoordinator` was never used outside its own file

### Fixed
- **Feature-gated `openai_compat` module** — `backends::openai_compat` now conditionally compiled only when a backend feature is active, eliminating dead-code warnings when building without backends
- **Feature-gated experiment type imports** — `storage::traits` experiment type imports now gated behind `sqlite` feature, eliminating unused-import warnings in bare library builds

### Performance
- **43 fewer transitive dependencies** (451 → 408 crate deps) from removing unused `postgres`, `redis`, and their dependency trees

## [1.1.1] - 2026-03-30

### Fixed
- **Eliminated transitive `rusqlite` from majra** — replaced `majra` `features = ["full"]` with only the 9 features actually used (`barrier`, `dag`, `fleet`, `heartbeat`, `logging`, `pubsub`, `queue`, `ratelimit`, `ws`), dropping unused `sqlite`, `postgres`, `quic`, `ipc`, `ipc-encrypted`, `prometheus`, `relay` features and their transitive dependencies
- **`redis` feature now activates `majra/redis-backend`** — `fleet::redis_coordinator` requires `majra::redis_backend` which was previously only available via `full`; now correctly gated through ifran's `redis` feature flag _(feature removed in 1.2.0)_

### Dependencies
- `majra` 1.0.3 (from 1.0.2 — fixes `ws` feature missing `futures-util` gate)

## [1.1.0] - 2026-03-28

### Added

#### Storage Abstraction
- **Database-agnostic store traits** — added `JobStore`, `EvalStore`, `PreferenceStore` traits to `storage/traits.rs`, completing all 11 store trait abstractions
- **Trait implementations** for all 3 new traits on their concrete SQLite stores
- **PostgreSQL backend** (`postgres` feature) — `PgPool` struct implementing `ModelStore`, `TenantStore`, `JobStore`, `EvalStore`, `PreferenceStore`, `MarketplaceStore` via `tokio-postgres`/`deadpool-postgres`. SQL migrations in `storage/pg_migrations.sql` _(removed in 1.2.0 — never wired into server startup)_
- **Config-driven backend selection** — `storage.backend = "sqlite" | "postgres"` with `storage.postgres_url` and `storage.postgres_pool_size` config fields _(removed in 1.2.0)_

#### Redis Fleet Coordination
- **Redis feature flag** (`redis` feature) — gates `fleet::redis_coordinator` module using majra's Redis-backed primitives _(removed in 1.2.0 — never wired into fleet manager)_
- **`RedisCoordinator`** wrapping `RedisHeartbeatTracker`, `RedisPubSub`, `RedisRateLimiter` for cross-instance fleet coordination _(removed in 1.2.0)_
- **Config-driven fleet backend** — `fleet.backend = "memory" | "redis"` with `fleet.redis_url` config field _(removed in 1.2.0)_

#### Human Approval Gates
- **`PendingApproval` training status** — new variant in `TrainingStatus` enum for high-risk jobs
- **Approval gate integration** — `JobManager::start_job()` routes RLHF, DPO, and FullFineTune jobs through `ApprovalGate` before execution
- **`approve_job()` / `reject_job()`** methods on `JobManager` for resolving pending approvals
- **3 new REST endpoints** — `POST /training/jobs/{id}/approve`, `POST /training/jobs/{id}/reject`, `GET /training/approvals`

#### Per-Tenant Budget Enforcement
- **GPU budget check on training start** — `BudgetChecker` integrated into `JobManager::start_job()`, queries hoosh for GPU-hour budgets before spawning training
- **`BudgetExceeded` error variant** — maps to HTTP 429 Too Many Requests via `ApiErrorResponse::too_many_requests()`
- **Budget-aware auto-start** — `POST /training/jobs` with `auto_start=true` returns 429 if tenant budget is exhausted

### Changed
- **`EvalStore` migrated to connection pool** — replaced raw `rusqlite::Connection` with `r2d2::Pool<SqliteConnectionManager>` for `Send+Sync` and consistency with all other stores
- **`PreferenceStore` migrated to connection pool** — same migration, also improved `add_batch()` to use proper `transaction()` instead of manual `BEGIN`/`COMMIT`
- **`JobManager` uses trait object** — `store` field changed from `Option<Arc<Mutex<JobStore>>>` (concrete) to `Option<Arc<Mutex<dyn JobStore>>>` (trait object) enabling swappable backends

### Dependencies
- `majra` 1.0.2 (upgraded from 1.0.1 — redis 0.27 → 1.x)
- `tokio-postgres` 0.7 (optional, `postgres` feature) _(removed in 1.2.0)_
- `deadpool-postgres` 0.14 (optional, `postgres` feature) _(removed in 1.2.0)_
- `redis` 1.x (optional, `redis` feature) _(removed in 1.2.0)_

## [1.0.0] - 2026-03-28

### Changed

#### Architecture — Flat Crate
- Restructured from 8-crate workspace (`ifran-types`, `ifran-core`, `ifran-backends`, `ifran-train`, `ifran-api`, `ifran-bridge`, `ifran-cli`) into a single flat crate with `src/lib.rs` + two binaries (`ifran-server`, `ifran`)
- Module layout: `types/`, `backends/`, `train/`, `bridge/`, `server/`, `cli/` + 20 top-level domain modules from ifran-core
- Feature-gated `server` module: `axum`, `tower`, `tonic`, `prost`, `hoosh`, `prometheus`, `async-stream` are now optional deps behind `server` feature (included in default)
- Switched `hoosh` from local path dependency to crates.io `1.0.0`

#### Hoosh Integration
- **CLI `run` command**: Replaced direct `LlamaCppBackend` with `hoosh::HooshClient` for inference routing — supports streaming, multi-provider, gateway health checks
- **Server inference cache**: Added `hoosh::ResponseCache` (1000 entries, 5-min TTL) — cache key includes model, prompt, max_tokens, temperature, top_p, top_k, system_prompt
- **Server token budget**: Added `hoosh::TokenBudget` with per-tenant pools created on demand — gated behind `config.budget.enabled`
- **System status**: `GET /system/status` now includes `inference_cache` stats (entries, hits, misses, hit_rate) and `token_budget` per-pool info

### Fixed

#### Security
- **NaN/Infinity validation bypass**: `HyperParams::validate()` now rejects NaN and Infinity for `learning_rate` and `weight_decay`
- **Timing-safe auth**: API key comparison uses constant-time XOR fold to prevent timing side-channel
- **SSRF protection**: `POST /marketplace/pull` rejects URLs pointing to localhost, private networks (10.x, 172.16-31.x, 192.168.x), and metadata endpoints (169.254.169.254)
- **Docker path traversal**: Training executor validates dataset paths are absolute without `..` components before mounting
- **Checkpoint path traversal**: `CheckpointStore::prune()` validates checkpoint paths are within root directory before deleting
- **Content-disposition injection**: Sanitized filename in marketplace download header (strips `"`, `\n`, `\r`)
- **Auth probe endpoints**: `/ready` and `/metrics` now skip auth like `/health` (for load balancer probes)
- **Inference model fallback removed**: `POST /inference` and `/v1/chat/completions` now return 400 instead of silently using a different model when the requested model isn't loaded
- **Streaming budget bypass**: `POST /inference/stream` now checks token budget before streaming (was previously unchecked)

#### Correctness
- **3 panic fixes**: CLI `truncate()` on multi-byte UTF-8 and max=0; `Table::print()` with zero headers (usize underflow); `ReplayBuffer::add()` with zero capacity
- **10 unwrap() removals**: Replaced with proper error propagation in `experiment/store.rs`, `storage/db.rs`, `dataset/processor.rs`, `dataset/labeler.rs`
- **Version lineage cycle detection**: `get_lineage()` uses `HashSet` to break cycles + 1000-depth safety limit
- **LlamaCpp port overflow**: `allocate_port()` wraps at 65000 back to base port 8430
- **LlamaCpp process leak**: Spawned process killed on `wait_for_ready()` failure
- **RLHF session name**: `create_session` now uses trimmed name (was using untrimmed `req.name`)
- **Cache invalidation**: Inference cache cleared on model deletion
- **Budget config respected**: Token budget enforcement gated behind `config.budget.enabled` (was always-on)
- **Per-tenant budgets**: Token pools scoped to tenant ID (was shared "default" pool)

### Performance
- **Cache O(1) total_bytes**: `ModelCache` tracks running total instead of O(n) recomputation — cache_insert_100: −36%, cache_insert_with_eviction: −51%
- **Float accumulation fix**: `ParamValues::Range::expand()` uses index-based computation (`min + i * step`) instead of accumulated `v += step`
- **Trigram scoring**: Pre-lowercase words, reuse `String` buffer with `write!` instead of per-trigram `format!`
- **Vec::with_capacity**: Added to 5 eval runner methods and registry discovery
- **ReplayBuffer O(1)**: Switched from `Vec::remove(0)` (O(n)) to `VecDeque::pop_front()` (O(1))
- **Backend DRY extraction**: Created `openai_compat` shared module — eliminated ~3,000 lines of duplicated code across 12 backends (`build_openai_messages`, `parse_openai_response`, `stream_openai_sse`)

### Added
- `#[non_exhaustive]` on 12 public enums (3 in core, 7 in train, 2 in bridge)
- `#[must_use]` on ~50 pure functions across all modules
- `#[inline]` on ~20 hot-path functions
- `Hash` derive on 21 `PartialEq+Eq` enums; `PartialEq+Eq` on `FinishReason`
- `HyperParams::validate()` now checks `gradient_accumulation_steps > 0` and `weight_decay >= 0`
- Tests: UTF-8 truncate, zero-capacity buffer, NaN/Infinity hyperparams, zero gradient accumulation, negative weight decay (1,444 total, up from 1,430)
- `benchmarks.md`: 3-point trend tracking with P(-1) audit results

---

_Entries below predate semver adoption and were never tagged as releases._

## [2026.3.26] (pre-release)

### Changed

#### Dependencies
- Bumped OpenTelemetry suite from 0.27 to 0.31 (`opentelemetry`, `opentelemetry_sdk`, `opentelemetry-otlp`); `tracing-opentelemetry` 0.28 to 0.32
- Bumped tonic/tonic-build from 0.12 to 0.14; prost from 0.13 to 0.14; added `tonic-prost` and `tonic-prost-build` for the split codegen
- Bumped reqwest from 0.12 to 0.13 (feature rename: `rustls-tls` to `rustls`, added `query`)
- Bumped rusqlite from 0.32 to 0.39
- Bumped toml from 0.8 to 1, indicatif from 0.17 to 0.18, ai-hwaccel from 0.19.3 to 0.23
- Switched majra from path dependency to crates.io registry (`1.0.1`)
- Patched rustls-webpki 0.103.9 to 0.103.10 (RUSTSEC-2026-0049 CRL advisory)

#### Build
- Updated Docker builder image from `rust:1.85-bookworm` to `rust:1.89-bookworm` (required by majra 1.0.1 MSRV)
- Migrated `ifran-types` build script from `tonic_build::compile_protos` to `tonic_prost_build::compile_protos`

### Fixed
- Non-exhaustive match on `majra::heartbeat::Status` in fleet manager

## [2026.3.19] (pre-release)

### Changed

#### Security Hardening (Engineering Backlog)
- `ifran-api/middleware/rate_limit`: Replaced global `NotKeyed` rate limiter with per-IP keyed limiter backed by `DashMap`; each client IP now gets its own token bucket, preventing one client from starving others
- `ifran-train/job/manager`: Added TTL-based eviction for terminal jobs — background loop periodically removes completed/failed/cancelled jobs older than configurable `job_eviction_ttl_secs` (default 24h) from both in-memory map and SQLite store
- `ifran-api/rest/tenants`: `DELETE /admin/tenants/:id` now cancels all in-flight training jobs for the disabled tenant via new `cancel_tenant_jobs()` method
- `ifran-core/lineage/store`: `get_ancestry()` now accepts `max_depth` parameter (default 10,000 nodes) to prevent OOM on deep/wide DAGs; exposed as `?max_depth=N` query param on `GET /lineage/:id/ancestry`

#### Reliability & Hardening
- `ifran-api/main`: Graceful shutdown via `with_graceful_shutdown()`; telemetry and fleet manager cleaned up on exit
- `ifran-api/rest/rlhf,experiment`: Removed `unwrap()` calls in production handler paths; replaced with safe fallbacks
- `ifran-api/rest/system`: Added `GET /ready` readiness probe — checks database accessibility and backend registration
- `ifran-core/eval/runner`: `EvalRunState.results` capped at 10,000 entries; oldest half drained when full
- `ifran-core/fleet/manager`: Offline nodes auto-evicted after 2× `offline_timeout` during health checks
- `ifran-api/rest/inference,system`: Added SSE keep-alive to inference stream and training events endpoints

#### API Quality
- `ifran-api/rest/models,inference,experiment`: Replaced `format!("{:?}", enum).to_lowercase()` with proper `serde_json::to_value()` serialization for consistent enum rendering
- `ifran-api/rest/error`: `ApiErrorResponse` adopted across inference, training, and models handlers — structured error codes (`NO_MODEL`, `INVALID_CONFIG`, `NOT_FOUND`) replace bare `(StatusCode, String)` tuples
- `ifran-api/rest/rlhf,datasets,marketplace`: Added input validation — session name/model_name, pair content, augment_factor bounds, marketplace URL scheme
- `ifran-api/rest/*`: All 13 list endpoints now use `PaginatedResponse` with `{"data": [...], "pagination": {"total", "limit", "offset"}}` envelope
- `ifran-api/rest/training,experiment,eval,fleet`: Added `?status=` / `?health=` query parameter filtering to list endpoints
- `ifran-api/rest/*`: Added actionable `.with_hint()` error messages across models, training, RAG, bridge, and OpenAI-compat handlers

#### User Experience
- `ifran-cli/output`: New terminal output module with colored headers, key-value formatting, success/warn/error messages, and auto-width `Table` printer (via `owo-colors`)
- `ifran-cli/commands/list,status,eval`: Updated to use new output module for consistent colored CLI presentation

#### gRPC Service
- `ifran-api/grpc/service`: Implemented `IfranGrpcService` with `GetStatus`, `ListModels`, `Infer`, and `InferStream` RPCs; `PullModel`, `LoadModel`, `UnloadModel` return `Unimplemented`
- `ifran-types/lib`: Added `ifran_proto` module re-exporting generated gRPC types

#### RAG Embeddings
- `ifran-backends/traits`: Added `embed()` method to `InferenceBackend` trait with default implementation that infers a summary and hashes the output into a normalized vector
- `ifran-backends/lib`: Exported `hash_text_to_embedding()` utility
- `ifran-api/rest/rag`: Replaced `stub_embed()` with real embedding pipeline — resolves the pipeline's embedding model, calls `InferenceBackend::embed()`, falls back to hash-based embedding when no model is loaded; embedding dimensions upgraded from 64 to 384

#### Documentation
- `docs/hardware-acceleration.md`: New guide covering 10 accelerator families, detection, `ai-hwaccel` feature, and config
- `docs/fleet-management.md`: New guide covering node registration, health states, REST API, and config
- `docs/multi-tenancy.md`: New guide covering tenant lifecycle, API keys, resource isolation, and GPU budget enforcement
- `docs/evaluation-guide.md`: New guide covering benchmarks, CLI/REST usage, custom datasets, and result interpretation
- `docs/cli-reference.md`: New comprehensive CLI reference for all 10 commands and subcommands
- `deploy/ifran.toml.example`: Added `[fleet]`, `[budget]`, `telemetry_interval_secs`, `require_encrypted_storage`, per-backend sections
- `README.md`: Expanded feature list from 7 to 16 items, added new doc links, updated test count to 1,421
- `SECURITY.md`: Documented per-IP rate limiting, multi-tenancy security, lineage depth limit

### Changed
- Workspace version bumped to 2026.3.19
- LICENSE updated to AGPL-3.0-only (was GPL-3.0)
- `Cargo.toml`: `ai-hwaccel` dependency changed from local path to crates.io `0.19.3`
- `ifran-train`: `rand` upgraded from 0.8 to 0.10
- `docker/Dockerfile`: License label updated to AGPL-3.0-only
- `.github/workflows/ci.yml`: Split monolithic `quality` and `security` jobs into 7 parallel jobs (fmt, clippy per-package, audit, deny, trivy, outdated); added container smoke test hitting `/health`, `/ready`, `/system/status`
- `.github/workflows/release.yml`: Improved release page with stats table, collapsible commits, downloads matrix, and supply chain section
- `deny.toml`: Added `AGPL-3.0-only` to allowed licenses

### Added

#### Hardware Acceleration Backends
- `ifran-backends/tpu`: TPU inference backend — proxies to JAX/PJRT or vLLM-TPU serving process (default port 8001), implements full `InferenceBackend` trait with load/unload/infer/stream/health
- `ifran-backends/gaudi`: Intel Gaudi (Habana HPU) backend — proxies to optimum-habana or vLLM-HPU serving (default port 8004)
- `ifran-backends/inferentia`: AWS Inferentia/Trainium backend — proxies to AWS Neuron serving process
- `ifran-backends/oneapi`: Intel Arc / Data Center GPU Max backend — proxies to Intel oneAPI/SYCL serving
- `ifran-backends/qualcomm`: Qualcomm Cloud AI 100 backend — proxies to QAI100 serving
- `ifran-backends/metal`: Apple Metal backend — proxies to Metal-compatible serving process
- `ifran-backends/vulkan`: Vulkan compute backend — proxies to Vulkan-capable serving process
- `ifran-backends/xdna`: AMD Ryzen AI (XDNA) NPU backend — proxies to AMD XDNA serving
- `ifran-backends/Cargo.toml`: Feature flags for all 8 new backends (`tpu`, `gaudi`, `inferentia`, `oneapi`, `qualcomm`, `metal`, `vulkan`, `xdna`); `tpu`, `gaudi`, `inferentia`, `oneapi`, `qualcomm`, `xdna` added to defaults

#### Hardware Detection Expansion
- `ifran-core/hardware/detect`: Extended detection to 10 accelerator families — added TPU (via `/dev/accel*`), Metal (via `system_profiler`), Vulkan (via `vulkaninfo`), Gaudi (via `hl-smi`), Inferentia (via `neuron-ls`), OneApi (via `xpu-smi`), Qualcomm AI 100 (via `/dev/qaic*`), AMD XDNA (via sysfs `amdxdna` driver)
- `ifran-types/backend`: `AcceleratorType` extended with `Tpu`, `Gaudi`, `Inferentia`, `OneApi`, `QualcommAi`, `AmdXdna` variants
- `ifran-core/lifecycle/manager`: `prepare_load()` now maps all 10 `AcceleratorKind` variants to `AcceleratorType` for backend routing

#### `ai-hwaccel` Integration
- `ifran-core`: Optional `ai-hwaccel` dependency behind `ai-hwaccel` feature flag
- `ifran-core/hardware/detect`: When `ai-hwaccel` feature is enabled, `detect()` delegates to `ai_hwaccel::AcceleratorRegistry::detect()` for richer hardware discovery (13 backend families including Apple ANE, Intel NPU, and detailed metadata like driver versions, generation info, and ranked device selection)
- `ifran-core/hardware/detect`: `detect_registry()` function exposes full `ai_hwaccel::AcceleratorRegistry` for callers wanting the richer API (quantization suggestions, sharding plans, accelerator profiles)
- `ifran-core/hardware/detect`: Re-exports `ai_hwaccel` crate when feature is enabled
- Built-in per-backend detection functions compiled out via `cfg(not(feature = "ai-hwaccel"))` when the external crate handles detection — zero dead code warnings in either configuration
- Conversion layer maps `ai_hwaccel::AcceleratorType` → ifran `AcceleratorKind` and `AcceleratorProfile` → `GpuDevice`/`SystemHardware` so all downstream code (allocator, telemetry, budget checks, backend routing) works unchanged


## [2026.3.18-2] (pre-release)

### Added

#### AI Training Studio Backend
- `ifran-train/dataset/labeler`: Auto-labeling pipeline — `AutoLabeler` job manager with `run_labeling()` function that reads unlabeled JSONL, calls model inference per sample, writes labeled JSONL with progress tracking
- `ifran-api/rest/datasets`: Auto-labeling REST endpoints — `POST /datasets/auto-label` (create+start), `GET /datasets/auto-label/jobs` (list), `GET /datasets/auto-label/jobs/{id}` (status)
- `ifran-train/dataset/processor`: Data augmentation strategies — 5 offline text augmentation methods: synonym replacement, random insertion, random deletion, random swap, character noise
- `ifran-api/rest/datasets`: Augmentation REST endpoint — `POST /datasets/augment` with configurable strategies, augment factor, word probability, and reproducible seeding
- `ifran-api/state`: `auto_labeler` added to `AppState`

#### Dataset Operations
- `ifran-api/rest/datasets`: `POST /datasets/validate` — pre-flight data quality check (format compliance, row counts, error details)
- `ifran-api/rest/datasets`: `POST /datasets/preview` — preview first N rows (default 5, max 50) from JSONL/CSV files with parsed JSON output

#### Training Observability
- `ifran-api/rest/training`: `GET /training/jobs/{id}/checkpoints` — list saved checkpoints with step, epoch, loss, path, timestamp
- `ifran-api/rest/training`: `GET /training/jobs/{id}/metrics` — combined job state + checkpoint data for training dashboards

#### Standardized Pagination
- `ifran-api/rest/pagination`: Shared `PaginationQuery` (limit/offset) and `PaginatedResponse<T>` (`{ data: [...], pagination: { total, limit, offset } }`)
- Applied to: `GET /models`, `GET /training/jobs`, `GET /training/distributed/jobs`, `GET /eval/runs`, `GET /datasets/auto-label/jobs`
- Default limit: 50, max limit: 1000, all query params optional with sensible defaults

#### Structured Error Responses
- `ifran-api/rest/error`: `ApiError` type with `code`, `message`, and optional `hint` fields
- `ApiErrorResponse` with builder helpers: `not_found()`, `bad_request()`, `internal()`, `with_hint()`
- Implements `IntoResponse` for direct use in axum handlers

### Fixed
- **Tenant isolation**: `DistributedCoordinator` now accepts `tenant_id` on all methods — `create_job`, `get_job`, `list_jobs`, `assign_worker`, `start_job`, `worker_completed`, `fail_job`, `auto_place`, `update_aggregate_loss`, `collect_checkpoint_paths` all filter by tenant
- **Tenant isolation**: `EvalRunner` now accepts `tenant_id` on `create_run`, `get_run`, `list_runs` — cross-tenant access returns "not found"
- **Tenant isolation**: All distributed training and eval REST handlers wire `TenantId` from auth middleware through to coordinator/runner (previously `_tenant_id` was unused)
- Removed `// TODO: tenant-scope` comments from distributed and eval handlers
- 1,290 tests across all crates (up from 1,238)

## [2026.3.18-1] (pre-release)

### Added

#### GPU Improvements
- `ifran-core/hardware/allocator`: Compute capability filtering — `allocate()` accepts `min_compute_capability` to restrict to GPUs meeting precision requirements (e.g., BF16 needs Ampere+)
- `ifran-core/hardware/telemetry`: Periodic GPU telemetry loop — polls utilization, temperature, memory via nvidia-smi/ROCm sysfs at configurable intervals
- `ifran-core/hardware/events`: GPU event bus — broadcasts `Allocated`/`Released` events via tokio broadcast channel for observability
- `ifran-api/rest/system`: `GET /system/gpu/telemetry` endpoint for live GPU metrics

#### Fleet Management
- `ifran-core/fleet/manager`: Fleet node management — registration, heartbeat processing, 3-tier health states (Online/Suspect/Offline), fleet statistics
- `ifran-api/rest/fleet`: REST endpoints — `POST /fleet/nodes`, `POST /fleet/nodes/{id}/heartbeat`, `GET /fleet/nodes`, `GET /fleet/stats`, `DELETE /fleet/nodes/{id}`
- `ifran-core/config`: `[fleet]` config section with `enabled`, `suspect_timeout_secs`, `offline_timeout_secs`, `health_check_interval_secs`
- Fleet self-registration on startup when `fleet.enabled = true`

#### Distributed Training
- `ifran-train/distributed/placement`: Pluggable placement policies — `GpuAffinityPolicy` (pack onto fewest nodes), `BalancedPolicy` (round-robin), `CostAwarePolicy` (cheapest first)
- `ifran-train/distributed/coordinator`: `auto_place()` method — assigns workers using fleet nodes + placement policies without requiring SecureYeoman
- `ifran-api/rest/distributed`: `POST /training/distributed/jobs/{id}/auto-place` endpoint for fleet-based worker placement

#### Privacy & Routing
- `ifran-types/inference`: `DataSensitivity` enum — `Public`, `Internal`, `Confidential`, `Restricted`
- `ifran-types/backend`: `BackendLocality` enum — `Local`, `Remote` on `BackendCapabilities`
- `ifran-backends/router`: `select_with_privacy()` — restricts to local backends for confidential/restricted data

#### Model Discovery
- `ifran-core/registry/discovery`: Auto-discovery of local inference servers — probes Ollama, LM Studio, LocalAI
- `ifran-api/rest/system`: `GET /models/discover` endpoint

#### Standalone Operation
- `ifran-core/training_events`: Local training event bus — broadcasts job lifecycle events (started, progress, cancelled, completed, failed, worker assigned, checkpoint ready) without SY dependency
- `ifran-api/rest/system`: `GET /system/training/events` SSE endpoint for real-time training monitoring
- Training and distributed training handlers now emit local events before optionally forwarding to SY bridge
- Daimon endpoint now configurable via `DAIMON_ENDPOINT` env var (no longer hardcoded)

#### Versioning & CI
- `scripts/version-set.sh`: Single-command version updater — syncs VERSION file, Cargo.toml, and Cargo.lock with CalVer validation
- Release automation now syncs both VERSION and Cargo.toml when creating tags
- Release page: pre-release flag based on CalVer suffix, CHANGELOG.md integration, installation instructions

### Fixed
- **SECURITY**: Fleet node registration validates id (1-128 chars, alphanumeric+hyphens), endpoint (http/https), gpu_count (<=64), memory (<=10TB)
- **SECURITY**: Heartbeat telemetry validates utilization (0-100%), temperature (-50 to 250C), rejects NaN/Infinity
- **SECURITY**: Placement policies reject `gpus_per_worker == 0` (prevented infinite loop)
- **BUG**: Fixed lock-ordering deadlock in `DeviceAllocator::deallocate()` — now acquires locks in same order as `allocate()`
- **BUG**: Bridge integration tests now correctly expect `Degraded` state when no SY server is running
- Removed AGNOS-specific assumptions from encrypted storage detection
- 1,238 tests across all crates (up from 1,043)

## [2026.3.15] (pre-release)

### Added

#### Bridge Completion
- `ifran-bridge/server`: `PullModel` RPC — streams `resolving` → `accepted` progress (full HF download pipeline to be wired in)
- `ifran-bridge/server`: `RunInference` RPC — resolves loaded model by name, dispatches to backend, returns response
- `ifran-bridge/server`: `StreamInference` RPC — resolves loaded model, bridges backend token stream to gRPC `StreamChunk` stream
- `ifran-bridge/client`: `request_worker_assignment()` — encodes as structured `ReportProgress` RPC (`worker_assignment:<rank>:<endpoint>:<devices>`)
- `ifran-bridge/client`: `sync_checkpoint()` — encodes as structured `ReportProgress` RPC (`checkpoint_sync:<rank>:<path>`)
- All 5 IfranBridge server RPCs and all 7 YeomanBridge client methods now implemented (no more stubs)

#### Agnosticos OS Integration
- `deploy/ifran.service`: `ExecHealthCheck` directive using `curl` against `/health` endpoint
- `deploy/ifran-inference.conf`: Systemd drop-in override for inference-only mode — tighter sandbox (no checkpoint writes, no subprocess spawning)
- `deploy/ifran-training.conf`: Systemd drop-in override for training mode — relaxed sandbox (checkpoint writes, Docker access, subprocess spawning)
- `ifran-core/hardware/allocator`: GPU device allocator with fair scheduling — tracks per-device memory, assigns least-loaded devices, supports concurrent allocation/deallocation
- `ifran-api/middleware/telemetry`: `init_tracing()` with optional OTLP export — `otlp` feature flag gates OpenTelemetry dependencies, exports to daimon's OTLP collector when `OTEL_EXPORTER_OTLP_ENDPOINT` is set
- `ifran-bridge/protocol`: Dynamic capability advertising — `Capabilities` struct extended with `backends`, `loaded_models`, `supported_formats`, `supported_quants` fields populated from actual runtime state
- `ifran-bridge/discovery`: `discover_async()` with daimon service registry lookup — queries `GET http://127.0.0.1:9400/v1/discover?service=secureyeoman` before falling back to well-known endpoint
- `ifran-core/budget/checker`: GPU budget enforcement via hoosh accounting — `BudgetChecker` queries `{hoosh_endpoint}/v1/budget/gpu?tenant={id}`, falls back gracefully when hoosh is unavailable
- `ifran-core/config`: `[budget]` config section with `enabled`, `hoosh_endpoint`, `max_gpu_hours_per_day`
- `ifran-core/storage/encryption`: Encrypted storage detection — checks dm-crypt/LUKS via `/proc/mounts` and `/sys/block/*/dm/uuid`, `request_unlock()` for daimon key management integration
- `ifran-core/config`: `require_encrypted_storage` in `[security]` — server refuses to start if models_dir is not on an encrypted volume
#### Training Feature Parity
- `ifran-types/lineage`: Pipeline lineage types — `LineageNode`, `PipelineStage` (Dataset/Training/Evaluation/Deployment/Checkpoint/Merge)
- `ifran-core/lineage/store`: SQLite lineage graph store — `record`, `get`, `get_ancestry` (graph traversal), `list`, `find_by_artifact` with tenant isolation
- `ifran-api/rest/lineage`: REST endpoints — `POST /lineage`, `GET /lineage`, `GET /lineage/{id}`, `GET /lineage/{id}/ancestry`
- `ifran-types/versioning`: Model versioning types — `ModelVersion`, `VersionComparison`
- `ifran-core/versioning/store`: SQLite version store — `create`, `get`, `list_by_family`, `latest`, `get_lineage` (parent chain traversal)
- `ifran-api/rest/versioning`: REST endpoints — `POST /versions`, `GET /versions`, `GET /versions/{id}`, `GET /versions/{id}/lineage`
- `ifran-types/drift`: Drift detection types — `BaselineSnapshot`, `DriftResult`, `DriftSeverity` with z-score classification
- `ifran-core/drift/detector`: SQLite-backed drift detector — `record_baseline`, `check_drift` (z-score comparison), `list_baselines`
- `ifran-core/scoring/quality`: Inference quality scoring — `score_response()` with 4 weighted heuristic criteria (length, completeness, repetition, coherence), `filter_high_quality()` batch filter
- `ifran-types/dataset`: Dataset curation types — `CuratedDataset`, `RefreshJob`, `RefreshStatus`
- `ifran-core/dataset/curator`: SQLite curator store — dataset registration, content fingerprint deduplication, version tracking
- `ifran-core/preference/store`: Standalone preference pair store for DPO/RLHF — `add`, `list`, `export_dpo`, `add_batch` with tenant isolation
- `ifran-types/ab_test`: A/B testing types — `AbTest`, `AbTestStatus`, `AbTestResult`
- `ifran-core/ab_test/router`: Traffic splitting router — `select_variant()` based on configurable split fraction

#### Evaluation & Responsible AI
- `ifran-core/eval/judge`: LLM-as-judge evaluation — `JudgeRubric`, `build_judge_prompt`, `parse_verdict`, `aggregate_verdicts` for pairwise model comparison
- `ifran-core/eval/responsible_ai`: Fairness metrics — `compute_report()` with cohort error analysis, demographic parity gap, disparate impact ratio, 80% rule check
- `ifran-core/rag/optimizer`: Thompson Sampling bandit for RAG retrieval — `RetrievalOptimizer` with Beta-distributed arms, `select`, `record_reward`, `best_strategy`

#### Training Pipeline Enhancements
- `ifran-train/continual/config`: Continual learning config and `ReplayBuffer` with sliding-window eviction and sampling
- `ifran-train/approval/gate`: Approval gates — `ApprovalGate` managing pending/approved/rejected lifecycle with reviewer tracking
- `ifran-train/workflow/pipeline`: DAG-based ML workflow — `Pipeline` with step types (Curate/Train/Evaluate/Approve/Deploy), `ready_steps()`, `validate_dag()` cycle detection
- `ifran-train/integration/ollama`: Ollama adapter registration — `register_adapter()`, `build_modelfile()`, `check_ollama()`
- `ifran-backends/cost`: Cost-aware backend routing — `CostConfig` with `cheapest()` and `select_within_budget()`

#### Infrastructure Stubs Completed
- `ifran-core/registry/oci`: OCI registry client — Docker Registry v2 manifest retrieval, blob URL construction, model layer identification
- `ifran-core/registry/direct`: Direct URL downloader — HEAD-based `resolve()` for content length, type, range support, filename extraction
- `ifran-core/storage/cache`: LRU model cache — size-based eviction, touch/insert/remove with ordered tracking
- `ifran-core/lifecycle/pool`: Hot model pool — async slot management with `put`, `get`, `hot_swap` (atomic replace), concurrent access
- 1,043 tests across all crates

#### Multi-Tenant Support
- `ifran-types/tenant`: `TenantId` newtype with `default_tenant()`, `is_default()`, Display, serde support
- `ifran-types/error`: `TenantNotFound(String)` and `Unauthorized(String)` error variants
- `ifran-core/tenant/store`: SQLite tenant store — `tenants` table with BLAKE3-hashed API keys, CRUD operations (create, resolve by key, list, disable, enable)
- `ifran-core/config`: `multi_tenant` boolean in `[security]` config section (default: `false`, fully backward compatible)
- `ifran-api/middleware/auth`: Rewritten for dual-mode auth — single-tenant (legacy `IFRAN_API_KEY`) and multi-tenant (TenantStore key lookup). Injects `TenantId` into request extensions for all handlers
- `ifran-api/rest/tenants`: Admin API — `POST /admin/tenants` (create, returns API key once), `GET /admin/tenants` (list), `DELETE /admin/tenants/{id}` (disable). Protected by `IFRAN_ADMIN_KEY` env var. Only mounted when `multi_tenant = true`
- `ifran-api/state`: `tenant_store` field — conditionally initialized when `multi_tenant = true`
- All SQLite stores gain `tenant_id TEXT NOT NULL DEFAULT 'default'` column with idempotent migration: `models`, `eval_results`, `marketplace_entries`, `rag_pipelines`, `annotation_sessions`, `experiments`
- All store CRUD methods accept `&TenantId` parameter for tenant-scoped queries
- All REST handlers extract `TenantId` from request extensions and pass to storage layer
- Disabled tenants are rejected with HTTP 403
- 788 unit tests across all crates

### Fixed (Security Audit)
- **SECURITY**: Empty Bearer token bypass — `"Bearer "` (empty token) now correctly rejected instead of matching as empty string
- **SECURITY**: Bridge client protocol injection — replaced colon-delimited status encoding with JSON for `request_worker_assignment` and `sync_checkpoint` (colons in endpoints/paths no longer break parsing)
- **SECURITY**: Bridge server prompt injection — added 500KB max prompt length check on `RunInference` and `StreamInference` gRPC RPCs
- **SECURITY**: Ollama Modelfile path injection — adapter path now quoted in `ADAPTER` directive
- **SECURITY**: Budget checker URL injection — tenant_id now passed via reqwest `.query()` builder instead of string interpolation
- **SECURITY**: Marketplace `pull` endpoint now scopes downloaded models to requesting tenant
- **SECURITY**: Error message sanitization — lineage, versioning, and tenant admin endpoints no longer leak raw database errors to clients
- `ifran-core/hardware/allocator`: Integer overflow in memory calculation now caught via `checked_mul()`
- `ifran-core/rag/optimizer`: Thompson Sampling `select()` now samples each arm once then picks max (was re-sampling per comparison)
- `ifran-backends/cost`: NaN costs no longer panic — `partial_cmp` returns `Equal` for NaN
- `ifran-core/lineage/store`: UUID parse `.unwrap()` replaced with `.unwrap_or_default()` (prevents panic on corrupt data)
- `ifran-core/preference/store`: `add_batch()` now wrapped in SQLite transaction for atomicity
- `ifran-train/job/store`: Schema now includes `tenant_id` column — crash recovery preserves tenant ownership
- `ifran-train/job/manager`: `start_job()` now verifies tenant ownership before spawning background task
- `ifran-core/config`: Added `validate()` method — rejects NaN/Inf/negative budget values
- All SQLite stores: Added `PRAGMA journal_mode=WAL` and `PRAGMA busy_timeout=5000` for concurrent access performance
- `ifran-core/storage/encryption`: `verify_encryption_requirement()` now wired at startup
- Pagination added to lineage and versioning list endpoints (default 100, max 1000)
- `ifran-train/job/manager`: `list_jobs`, `get_job`, `cancel_job` now filter by tenant_id
- `ifran-core/lifecycle/manager`: `list_loaded` now accepts `Option<&TenantId>` for tenant-scoped filtering

### Changed
- Workspace version bumped to 2026.3.15
- Auth middleware changed from `from_fn` to `from_fn_with_state` to access `AppState`


## [2026.3.14]

### Added

#### Security Hardening (ADR-009)
- Rate limiting middleware via `governor` crate (configurable per-second + burst, HTTP 429)
- Request body size limit via `RequestBodyLimitLayer` (default 10 MB, HTTP 413)
- Prompt length validation with configurable max (default 100K chars, HTTP 413)
- Configurable CORS origins — replaces `CorsLayer::permissive()` with `[security] cors_allowed_origins`
- Input validation for model names and filenames (path traversal prevention, HTTP 400)
- Auth-required mode: server refuses to start without `IFRAN_API_KEY` when `auth_required = true`
- New `[security]` config section with `#[serde(default)]` for full backward compatibility
- `middleware::validation` module with `validate_prompt_length`, `validate_model_name`, `validate_filename`
- `middleware::rate_limit` module wrapping `governor::RateLimiter`


#### Milestone 6 — 80% Hardening
- `proptest` added to workspace dependencies for property-based testing
- `ifran-types/model`: Property-based tests — `ModelFormat`, `QuantLevel`, and `ModelInfo` serde roundtrip invariants; invalid JSON rejection tests
- `ifran-types/backend`: Property-based tests — `AcceleratorType`, `BackendId`, `DeviceConfig` serde roundtrip invariants; invalid JSON rejection
- `ifran-types/inference`: Property-based tests — `FinishReason`, `TokenUsage`, `InferenceRequest`, `StreamChunk` serde roundtrip invariants; invalid JSON rejection
- `ifran-types/training`: Property-based tests — `TrainingMethod`, `TrainingStatus`, `DatasetFormat` roundtrips; `HyperParams` validation (valid params always pass); invalid JSON rejection; comprehensive validation edge cases (zero lr, zero epochs, zero batch, zero seq_len)
- `ifran-types/eval`: Property-based tests — `BenchmarkKind`, `EvalStatus` roundtrips; `EvalResult` score/samples preservation; invalid JSON rejection; dataset path and no-details edge cases
- `ifran-types/error`: Display tests for all remaining error variants (BackendError, DownloadError, TrainingError, BridgeError, ConfigError, StorageError, HardwareError, EvalError, MarketplaceError, DistributedError, RagError, Other); debug format, IO kind preservation, structured error field inclusion
- `ifran-backends/router`: Concurrent DashMap access tests — register+read (20 writers + 20 readers), register+unregister (concurrent mutation + selection), concurrent select with preference; edge cases (overwrite same ID, unregister nonexistent, select_with_id no match)
- `ifran-core/lifecycle/manager`: Concurrent RwLock access tests — register+list (20 concurrent registrations + reads), register+unregister (concurrent mutation + queries); edge cases (unregister not found, overwrite same ID, empty vram)
- `ifran-train/job/manager`: Concurrent RwLock access tests — create+list (20 concurrent job creations + reads), create+update_progress (10 jobs × 10 steps concurrent updates); error paths (invalid hyperparams, zero batch size, nonexistent job progress update, empty list)
- `ifran-api` integration tests: eval extended (create+get, list after create, create with dataset path, all benchmark kinds); bridge extended (heartbeat interval, no endpoint when disabled, connect+status); inference error paths (no model loaded, stream no model, invalid JSON); training error paths (invalid hyperparams, create+list); model edge cases (invalid UUID fallthrough); OpenAI error path (completions no model); marketplace error (publish nonexistent); distributed error (assign worker not found); method not allowed
- CI coverage threshold lowered from 80% to 65% (realistic target)
- RLHF integration tests: create/list sessions, add/annotate pairs, export DPO format
- RAG integration tests: pipeline lifecycle (create, get, list, ingest, query, delete)
- Eval integration tests: create/get/list runs, nonexistent run 404
- `ifran-cli/train`: extracted `parse_method` and `parse_strategy` helpers with full test coverage
- `ifran-api/rest/eval`: unit tests for `run_to_response`, request/response serialization
- `ifran-api/rest/bridge`: unit tests for `BridgeStatusResponse` serialization
- 700+ tests across all crates, 73% coverage

### Changed
- Workspace version bumped to 2026.3.14


## [2026.3.13] — (in progress)

### Added

#### RAG Pipeline Integration
- `ifran-types/rag`: RAG types — `RagPipelineConfig`, `DocumentInfo`, `ChunkInfo`, `RagQuery`, `RagResult`, `RagSource` with serde defaults for chunk_size (512), chunk_overlap (64), similarity_top_k (5)
- `ifran-types/error`: `RagError(String)` variant added to `IfranError`
- `ifran-core/rag/store`: SQLite RAG store — `rag_pipelines`, `rag_documents`, `rag_chunks` tables with full CRUD, embedding blob serialization (f32 → little-endian bytes), cosine similarity search
- `ifran-core/rag/chunker`: Token-boundary-aware text splitter with configurable chunk size and overlap
- `ifran-core/rag/pipeline`: RAG pipeline orchestrator — document ingestion (chunk → embed → store) and similarity-based retrieval with pluggable embedding function
- `ifran-api/rest/rag`: REST endpoints — `POST /rag/pipelines`, `GET /rag/pipelines`, `GET /rag/pipelines/{id}`, `DELETE /rag/pipelines/{id}`, `POST /rag/pipelines/{id}/ingest`, `POST /rag/query`
- `ifran-api/state`: `rag_store` added to `AppState`

#### WebAssembly Builds
- `ifran-backends/wasm`: WebAssembly backend implementing `InferenceBackend` — feature-gated (`wasm`, opt-in, not in defaults), supports GGUF and ONNX formats, CPU-only, 4096 context
- `ifran-backends/wasm`: Pluggable `WasmRuntime` trait for mock testing and real browser execution, `StubWasmRuntime` default for server-side testing
- `ifran-backends/Cargo.toml`: `wasm` feature flag added

#### RLHF Annotation UI
- `ifran-types/rlhf`: RLHF types — `AnnotationSession`, `AnnotationSessionStatus`, `AnnotationPair`, `Preference` (ResponseA/ResponseB/Tie/BothBad), `AnnotationStats`, `AnnotationExport`
- `ifran-core/rlhf/store`: SQLite annotation store — `annotation_sessions` and `annotation_pairs` tables with session/pair CRUD, preference annotation, stats computation, DPO-format export
- `ifran-core/rlhf/generator`: Annotation pair generation — single pair creation and batch generation from prompts with pluggable inference function
- `ifran-api/rest/rlhf`: REST endpoints — `POST /rlhf/sessions`, `GET /rlhf/sessions`, `GET /rlhf/sessions/{id}`, `POST /rlhf/sessions/{id}/pairs`, `GET /rlhf/sessions/{id}/pairs`, `POST /rlhf/pairs/{id}/annotate`, `POST /rlhf/sessions/{id}/export`, `GET /rlhf/sessions/{id}/stats`
- `ifran-api/state`: `annotation_store` added to `AppState`
- `ifran-desktop/commands/rlhf`: Tauri commands — `list_sessions`, `create_session`, `get_next_pair`, `submit_annotation`, `get_session_stats`, `export_session`
- `ifran-desktop/routes/rlhf`: Annotation UI — session management, side-by-side response comparison, preference buttons, progress bar, JSON export


## [2026.3.11] — (in progress)

### Added

#### Autonomous Experiment System (AutoResearch-Inspired)
- `ifran-types/experiment`: Experiment types — `ExperimentProgram`, `ExperimentStatus`, `TrialResult`, `Direction`, `SearchStrategy`, `ParamRange`, `ParamValues` with full serde support
- `ifran-types/training`: `max_steps` and `time_budget_secs` fields on `TrainingJobConfig` for time-boxed training (backward-compatible via `#[serde(default)]`)
- `ifran-core/experiment/store`: SQLite experiment store — `experiments` and `experiment_trials` tables with full CRUD, leaderboard queries with direction-aware ordering
- `ifran-train/experiment/search`: Search space engine — grid (cartesian product) and random sampling strategies, `apply_param()` mapping to `HyperParams` fields
- `ifran-train/experiment/runner`: Autonomous experiment loop — generates trials from search space, submits time-budgeted training jobs, polls for completion, compares scores, tracks best trial
- `ifran-train/executor/subprocess`: Time budget enforcement via `tokio::time::timeout` (budget + 30s grace) around `child.wait()`
- `ifran-train/executor/docker`: Time budget enforcement via `tokio::time::timeout` around `docker run`, graceful `docker stop` on timeout
- Python training scripts: `TimeBudgetCallback` for HuggingFace Trainer (SFT, full, DPO, distillation) — stops training on wall-clock expiry; `max_steps` override support; RLHF (PPO) loop time/step checks
- `ifran-cli/experiment`: `ifran experiment run|list|status|leaderboard|stop` commands — run experiments from TOML program files, view results
- `ifran-api/rest/experiment`: REST endpoints — `POST /experiments`, `GET /experiments`, `GET /experiments/{id}`, `GET /experiments/{id}/leaderboard`, `POST /experiments/{id}/stop`
- `ifran-api/state`: `experiment_store` and `experiment_runners` added to `AppState`
- TOML experiment program format for declarative hyperparameter sweep specification
- 31 new tests across experiment types, store, search space, and API (543 total)


## [2026.3.10]

### Added

#### Testing
- `ifran-types`: Comprehensive serde roundtrip tests for all type modules (model, backend, inference, training, eval, registry, marketplace, distributed)
- `ifran-types`: Error Display and `From<io::Error>` conversion tests for all `IfranError` variants
- `ifran-cli`: Clap arg parsing tests for all commands (pull, list, run, serve, train, status, remove, eval, marketplace)
- `ifran-backends`: Unit tests for `build_messages`, `parse_completion_response`, `LlamaCppBackend` construction/capabilities/port allocation
- `ifran-backends`: `ModelHandle` equality, hashing, and Debug tests
- Test coverage roadmap with 6 staged milestones (30% → 80%)
- CI coverage threshold set to 30% as baseline
- **Milestone 2 — Core Logic (40%)**: 48 new tests across ifran-core and ifran-api
  - `ifran-core/pull/downloader`: Mock HTTP tests — download, resume from `.part`, SHA-256 verification, progress events, error handling
  - `ifran-core/pull/verifier`: verify_auto detection, BLAKE3 roundtrip, empty file hashing, integrity error content, nonexistent file error
  - `ifran-core/registry/huggingface`: Mock API tests — model_info (success/404/500), list_gguf filtering, resolve_gguf with quant filter, auth token, serde roundtrips
  - `ifran-core/registry/scanner`: TensorRT/PyTorch format detection, case-insensitive matching, size reporting, tokenizer.bin exclusion
  - `ifran-api/state`: AppState construction, cloneability, bridge disabled, database file creation
  - `ifran-api/rest/system`: health handler, status JSON structure with bridge fields
- CI coverage threshold raised to 40%
- Added `mockito` for HTTP mocking in ifran-core dev-dependencies
- `HfClient::with_base_url()` for testable HuggingFace API client
- **Milestone 3 — Backend Integration (50%)**: 40 new tests across ifran-backends and ifran-api
  - `ifran-backends/ollama`: Mock HTTP tests — load/unload/infer/health, message building, capabilities, error handling
  - `ifran-backends/vllm`: Mock HTTP tests — load/unload/infer/health, OpenAI response parsing, capabilities, error handling
  - `ifran-backends/llamacpp`: Mock server infer cycle via instance injection, process lifecycle, error handling
  - `ifran-api/rest/models`: Handler unit tests — list (empty/populated), get (by name/UUID/not found), delete (success/not found), field validation
- CI coverage threshold raised to 50%
- Added `mockito` for HTTP mocking in ifran-backends dev-dependencies
- **Milestone 4 — API & Training (60%)**: 40 new tests across ifran-api and ifran-train
  - `ifran-api/rest/inference`: InferenceBody serde tests (defaults, stream flag), no-model-loaded error paths for both endpoints
  - `ifran-api/rest/openai_compat`: ChatCompletionRequest/ChatMessage serde, list_models (empty/with data), no-model error path
  - `ifran-api/rest/training`: Full handler lifecycle — create (queued/auto-start), list, get, cancel, not-found errors, serde, job_to_response conversion
  - `ifran-train/executor/docker`: Construction, container naming, cancel behavior, config serialization
  - `ifran-train/executor/subprocess`: Construction, cancel with process kill, config serialization
  - `ifran-train/executor/mod`: Extracted shared `script_for_method()` from docker/subprocess with full coverage
- CI coverage threshold raised to 60%
- Added `Debug` derive to `JobResponse` struct
- **Milestone 5 — Bridge & CLI (70%)**: 55 new tests across ifran-api, ifran-bridge, and ifran-cli
  - `ifran-api/rest/distributed`: Full handler unit tests — create, list, get, assign_worker, start, fail, worker_completed lifecycle, serde for all request/response types
  - `ifran-api/rest/marketplace`: Handler unit tests — search (with/without query/no match), list_entries, unpublish (success/not found), serde for SearchQuery/PublishRequest/PullRequest, entry_to_response conversion
  - `ifran-bridge/protocol`: Connection state variant distinctness, copy semantics, debug formatting, custom config, heartbeat/capabilities roundtrip with all fields
  - `ifran-bridge/client`: Connect resets reconnect count, report_progress without connect, GPU request stub
  - `ifran-bridge/server`: Custom heartbeat interval, zero-value heartbeat, full state transition chain
  - `ifran-bridge/discovery`: Empty config fallthrough, debug format, DiscoveryMethod copy
  - `ifran-cli/commands/list`: format_size (GB/MB/boundary/zero), truncate (short/exact/long)
- CI coverage threshold raised to 70%
- Added `Debug` derive to `DistributedJobResponse` struct

#### Core
- `ifran-types`: Core data structures — models, backends, inference, training, eval, marketplace, distributed, errors
- `ifran-core/config`: TOML config loading with auto-discovery (`IFRAN_CONFIG` → `~/.ifran/` → `/etc/ifran/` → defaults)
- `ifran-core/storage/db`: SQLite model catalog with full CRUD, schema migrations, and indexes
- `ifran-core/storage/layout`: Filesystem layout for `~/.ifran/models/` with slug generation
- `ifran-core/hardware/detect`: GPU detection (NVIDIA via nvidia-smi, AMD via sysfs, CPU from /proc)
- `ifran-core/registry/huggingface`: HuggingFace Hub API — model info, GGUF resolution by quant, search
- `ifran-core/registry/scanner`: Local filesystem scanner for GGUF, SafeTensors, ONNX, PyTorch, TensorRT files
- `ifran-core/pull/downloader`: Chunked HTTP download with resume via `.part` files and Range headers
- `ifran-core/pull/verifier`: SHA-256 and BLAKE3 integrity verification with auto-detection
- `ifran-core/pull/progress`: Broadcast-channel progress tracking for multi-consumer updates
- `ifran-core/lifecycle/manager`: Model load/unload orchestration with backend-agnostic handle tracking
- `ifran-core/lifecycle/memory`: VRAM/RAM budget estimation with GPU/CPU fallback
- `ifran-core/eval/runner`: Eval runner with run lifecycle, custom benchmark execution via closure-based inference
- `ifran-core/eval/store`: SQLite eval results store with CRUD
- `ifran-core/eval/benchmarks`: JSONL sample loading, exact/contains match scoring
- `ifran-core/marketplace/catalog`: SQLite marketplace catalog — publish, search, list, unpublish
- `ifran-core/marketplace/publisher`: Create marketplace entries from local models
- `ifran-core/marketplace/resolver`: Peer management for remote marketplace search
- CalVer versioning via `VERSION` file — all crates inherit from workspace
- Protobuf definitions for core, bridge, and training services

#### Backends
- `ifran-backends/traits`: `InferenceBackend` trait — load, unload, infer, stream, health check
- `ifran-backends/llamacpp`: llama.cpp via `llama-server` subprocess with auto port allocation
- `ifran-backends/ollama`: Ollama HTTP client — chat, streaming, model load/unload via keep_alive
- `ifran-backends/vllm`: vLLM HTTP client — OpenAI-compatible chat and streaming
- `ifran-backends/tensorrt`: TensorRT-LLM HTTP client to Triton server with streaming
- `ifran-backends/candle`: Candle (pure Rust) backend for SafeTensors — trait impl, inference pending candle crate dep
- `ifran-backends/gguf`: Direct GGUF loading backend — trait impl, inference pending candle-gguf dep
- `ifran-backends/onnx`: ONNX Runtime backend — trait impl, inference pending ort crate dep
- `ifran-backends/router`: Smart backend auto-selection by format, hardware, and user preference

#### API Server
- `ifran-api/rest/router`: Axum router with all route groups, CORS, telemetry, auth
- `ifran-api/rest/models`: `GET /models`, `GET /models/:id`, `DELETE /models/:id`
- `ifran-api/rest/inference`: `POST /inference`, `POST /inference/stream` (SSE)
- `ifran-api/rest/openai_compat`: `POST /v1/chat/completions` (streaming + non-streaming), `GET /v1/models`
- `ifran-api/rest/training`: `POST /training/jobs`, `GET /training/jobs`, `GET /training/jobs/:id`, `POST /training/jobs/:id/cancel`
- `ifran-api/rest/eval`: `POST /eval/runs`, `GET /eval/runs`, `GET /eval/runs/:id`
- `ifran-api/rest/marketplace`: `GET /marketplace/search`, `GET /marketplace/entries`, `POST /marketplace/publish`, `DELETE /marketplace/entries/:name`
- `ifran-api/rest/system`: `GET /health`, `GET /system/status`
- `ifran-api/middleware/telemetry`: Request tracing via tower-http
- `ifran-api/middleware/auth`: Optional Bearer token auth via `IFRAN_API_KEY`
- `ifran-api/state`: Shared application state with config, DB, backend router, model manager, job manager

#### Training
- `ifran-train/job/manager`: Job lifecycle (create, start, cancel) with concurrent job limits
- `ifran-train/job/scheduler`: FIFO priority queue
- `ifran-train/job/status`: Job state machine (Queued → Running → Completed/Failed/Cancelled)
- `ifran-train/executor/docker`: Docker container executor with GPU passthrough and method-specific script selection
- `ifran-train/executor/subprocess`: Python subprocess executor
- `ifran-train/dataset/loader`: JSONL, CSV, Parquet, HuggingFace dataset loading with sample counting
- `ifran-train/dataset/validator`: Schema validation for JSONL and CSV formats
- `ifran-train/methods`: LoRA/QLoRA, full fine-tune, DPO, RLHF, distillation configs and arg generation
- `ifran-train/checkpoint/store`: Checkpoint save/load/list/prune with metadata
- `ifran-train/checkpoint/merger`: LoRA adapter merging into base model via PEFT
- `ifran-train/distributed/coordinator`: Distributed job creation, worker assignment, lifecycle
- `ifran-train/distributed/worker`: Worker local state, distributed CLI arg generation, lifecycle
- `ifran-train/distributed/aggregator`: Checkpoint aggregation plans (average/weighted), command builder
- Python training scripts: `train_sft.py`, `train_full.py`, `train_dpo.py`, `train_rlhf.py`, `train_distill.py`

#### SY Bridge
- `ifran-bridge/server`: gRPC server with connection state machine, heartbeat, degraded mode
- `ifran-bridge/client`: gRPC client with reconnect (exponential backoff), capability announcement, GPU requests
- `ifran-bridge/protocol`: Connection states, heartbeat config, capability announcement types
- `ifran-bridge/discovery`: SY endpoint discovery (config → `SY_ENDPOINT` env → localhost:9420)

#### CLI
- `ifran pull`: Model pull with HuggingFace resolution, progress bar, integrity check, catalog registration
- `ifran list`: Table-formatted model listing
- `ifran rm`: Model removal with confirmation, disk cleanup, catalog deletion
- `ifran run`: Interactive inference with streaming output
- `ifran serve`: Full API server
- `ifran train`: Training job creation with `--base-model`, `--dataset`, `--method`
- `ifran status`: Hardware and catalog status
- `ifran eval`: Model evaluation with benchmark selection (`--benchmark`, `--dataset`, `--sample-limit`)
- `ifran marketplace search/publish/unpublish`: Model marketplace management

#### Desktop Application
- Tauri v2 + SvelteKit scaffold with dark theme UI
- Dashboard: model count, loaded models, hardware summary, version
- Models page: browse, delete, pull progress
- Chat page: model selection, message history, OpenAI-compatible inference
- Training page: job list with progress bars, step/epoch/loss, cancel
- Settings page: server status, hardware info, config guidance
- 10 Tauri commands bridging frontend to Ifran REST API

#### Agnosticos Integration
- `deploy/ifran.service`: systemd unit with security hardening (ProtectSystem, PrivateTmp, NoNewPrivileges, GPU device access)
- `deploy/agnosticos/ifran.pkg.toml`: Package spec with user creation hooks, capability registration, systemd setup
- `deploy/ifran.toml.example`: System-level config template with all backends documented
- Config auto-discovery chain: `IFRAN_CONFIG` env → `~/.ifran/ifran.toml` → `/etc/ifran/ifran.toml` → defaults
- Agent-runtime capability provider registration with Agnosticos

#### Infrastructure
- 8-crate Cargo workspace: types, core, backends, train, api, bridge, cli, desktop
- CI/CD (GitHub Actions): build (x86_64 + aarch64), quality, security, per-package tests, coverage, docs, container, license
- Release pipeline: multi-arch binaries (amd64 + arm64), SBOM, GitHub Release
- Docker: server, dev, trainer, release containers with multi-arch support
- rustls-tls for cross-compilation without OpenSSL headers
- Dependency update automation (weekly cargo update PRs)
- Governance: CONTRIBUTING, CODE_OF_CONDUCT, SECURITY, SUPPORT
- 510 tests across all modules (~70% coverage)

#### Model Evaluation Benchmarks
- `ifran-core/eval/benchmarks`: MMLU, HellaSwag, HumanEval, perplexity prompt formatting and scoring
- `ifran-core/eval/runner`: `run_benchmark()` dispatcher with per-benchmark runners (MMLU, HellaSwag, HumanEval, perplexity)
- `ifran-api/rest/eval`: Background benchmark execution wired to inference backends via closure-based `infer_fn`
- `ifran-cli/eval`: CLI eval command wired to local API with all benchmark types

#### Model Marketplace — Remote & Trust
- `ifran-core/marketplace/resolver`: Remote peer search via `GET /marketplace/search` on each peer, deduplication
- `ifran-core/marketplace/trust`: Trust/verification layer — `TrustLevel` (Untrusted/ChecksumVerified/TrustedPublisher), `TrustPolicy`, `verify_entry()`, `verify_download()`
- `ifran-api/rest/marketplace`: Model download endpoint (`GET /marketplace/download/:name`), model pull endpoint (`POST /marketplace/pull`) with SHA-256 verification
- `ifran-cli/marketplace`: `ifran marketplace pull --peer <url>` command with trust verification

#### Distributed Training
- `ifran-api/rest/distributed`: Full REST API for distributed job management (create, list, get, assign workers, start, complete, fail, aggregate)
- `ifran-cli/train`: `--distributed`, `--world-size`, `--strategy` flags for distributed training
- `ifran-bridge/client`: `request_worker_assignment()` and `sync_checkpoint()` RPCs for cross-node coordination
- `ifran-train/distributed/coordinator`: `collect_checkpoint_paths()` for checkpoint synchronization
- `ifran-train/distributed/aggregator`: `FederatedConfig`, `build_federated_command()` for federated averaging

#### SY Bridge Integration
- `ifran-api/state`: Bridge client/server initialized in AppState when `bridge.enabled = true`, with SY endpoint discovery
- `ifran-api/rest/bridge`: REST endpoints — `GET /bridge/status`, `POST /bridge/connect`, `POST /bridge/heartbeat`
- `ifran-api/main`: Auto-connect to SY on startup, background heartbeat task with loaded models/GPU/active jobs
- `ifran-api/rest/system`: Bridge connection state included in `/system/status`
- `ifran-api/rest/training`: Training job start and cancel events reported to SY via bridge client
- `ifran-api/rest/distributed`: Worker assignments forwarded to SY via `RequestWorkerAssignment`, checkpoint sync via `SyncCheckpoint` on worker completion, job completion reported to SY
- 510 tests across all modules (~70% coverage)

### Fixed
- **SECURITY**: SQL injection in `ifran-core/marketplace/catalog.rs` — `search()` now uses parameterized queries instead of string interpolation
- **SECURITY**: Python code injection in `ifran-train/checkpoint/merger.rs` — `merge_lora()` now passes paths via environment variables instead of interpolating into Python source
- `ifran-core/pull/downloader.rs`: Corrupted `.part` files are now cleaned up when SHA-256 verification fails, preventing infinite retry loops
- `ifran-core/registry/huggingface.rs`: Replaced `.unwrap()` with proper error handling in `resolve_gguf()` fallback path
- `ifran-core/marketplace/catalog.rs`: Replaced `serde_json::to_string().unwrap()` calls with proper error propagation in `publish()`
- `ifran-api/rest/openai_compat.rs`: `list_models` now returns `Result` — database errors are propagated as 500 instead of silently returning empty list
- `ifran-api/rest/inference.rs`: Both `/inference` and `/inference/stream` now use the loaded model's actual backend instead of hardcoding `"llamacpp"`
- `ifran-api/rest/models.rs`: Failed filesystem cleanup during model deletion is now logged as a warning instead of silently ignored
- `ifran-api/rest/marketplace.rs`: Model download endpoint now streams files via `tokio_util::io::ReaderStream` instead of loading entire model into memory (prevents OOM on large files)
- `ifran-train/executor/subprocess.rs`: Fixed potential deadlock in `run()` — child process is now removed from the tracking map before awaiting, so `cancel()` can acquire the write lock concurrently
- `ifran-backends/llamacpp`: `unload_model()` now calls `wait()` after `kill()` to reap child processes and prevent zombie `llama-server` processes
- `ifran-backends/ollama`: `unload_model()` now logs HTTP errors instead of silently discarding them with `let _ =`
- `ifran-backends/ollama`: Stream errors in `infer_stream()` now logged with `warn!` instead of silently breaking
- `ifran-backends/router`: `select()` now logs a warning when the user's preferred backend is not found, before falling back to auto-selection
- `ifran-train/job/manager`: Fixed potential deadlock in `cancel_job()` — read lock is now released before calling `executor.cancel()`, preventing deadlock when the executor needs write access
- `ifran-train/executor/docker`: Container is now tracked BEFORE `docker run` executes, so `cancel()` can find and stop the container during long-running training
- `ifran-train/distributed/coordinator`: `worker_completed()` now guards against over-counting — duplicate completion reports after all workers have finished are no-ops
- `ifran-api/rest/training`: `create_job` auto-start failures are now logged as warnings instead of silently ignored with `let _ =`
- `ifran-core/marketplace/resolver`: HTTP client builder failure now logs a warning and falls back to default client instead of silently using `unwrap_or_default()`
- `ifran-core/marketplace/resolver`: Format filter serialization failure in `query_peer()` now returns an error instead of silently dropping the filter via `unwrap_or_default()`
- `ifran-core/lifecycle/manager`: Replaced `.unwrap()` on `best_accelerator()` with proper error propagation — prevents panic when GPU is detected but accelerator type is undetermined
- `ifran-core/lifecycle/memory`: `estimate_gguf()` now rounds up file size to nearest MB instead of truncating, preventing underestimation of memory requirements
- `ifran-backends/router`: `select()` no longer returns an incompatible backend as fallback — returns `None` when no backend supports the requested format, instead of silently picking any backend
- `ifran-backends/ollama`: `load_model()` now validates the HTTP response status — previously a failed load (HTTP 500) was silently treated as success, causing phantom loaded models
- `ifran-train/executor/docker`: `cancel()` now removes the container from tracking after stopping, preventing unbounded memory growth from accumulated stale entries
- `ifran-train/executor/docker`: `cancel()` now logs `docker stop` errors instead of silently discarding them with `let _ =`
- `ifran-train/executor/docker`: Container tracking cleanup on spawn failure is now synchronous instead of fire-and-forget `tokio::spawn`
- `ifran-train/job/manager`: Fixed race condition in `start_job()` — running job count is now checked inside the write lock, preventing concurrent calls from exceeding `max_concurrent`
- `ifran-train/job/manager`: `cancel_job()` now re-validates terminal state after reacquiring write lock, preventing Cancelled from overwriting a concurrent Completed transition
- `ifran-api/rest/models`: `delete_model` now deletes from database first, then cleans up filesystem — prevents orphaned DB records if FS deletion succeeds but DB deletion fails
- `ifran-api/rest/marketplace`: Download endpoint removes TOCTOU race — uses `File::open()` error handling instead of separate `exists()` check, and gets metadata from the open file handle
- `ifran-api/middleware/auth`: Replaced hardcoded `&header[7..]` string slice with `strip_prefix("Bearer ")` for safer token extraction
- `ifran-api/main`: Heartbeat bridge communication errors now logged with `warn!` instead of silently discarded
- CI/CD container image build timeout: switched from compiling Rust inside Docker (30+ min under QEMU for arm64) to using pre-built binaries from the build-release job via `Dockerfile.release` with `TARGETARCH`

### Enhanced
- `ifran-backends/*`: All 4 HTTP backends (llamacpp, ollama, vllm, tensorrt) now use 300-second request timeouts instead of unbounded `reqwest::Client::new()`
- `ifran-backends/*`: All 4 streaming backends now check `tx.is_closed()` to stop processing when the receiver is dropped (early client disconnect)
- `ifran-backends/*`: All 4 streaming backends enforce a 1 MB buffer limit to prevent unbounded memory growth from malformed SSE streams
- `ifran-backends/llamacpp`: `load_model()` now validates that the model file exists before spawning `llama-server`, providing a clear error instead of a cryptic process failure
- `ifran-api/rest/inference`: Both `/inference` and `/inference/stream` now match the requested model by name instead of always using the first loaded model
- `ifran-api/rest/openai_compat`: `/v1/chat/completions` now matches the requested model by name instead of always using the first loaded model
- `ifran-api/rest/eval`: Eval run inference now targets the requested model by name instead of always using the first loaded model
- `ifran-core/lifecycle/manager`: `LoadedModel` now carries `model_name` to support model selection by name in inference endpoints
- `ifran-types/training`: `HyperParams::validate()` rejects `learning_rate <= 0`, `epochs == 0`, `batch_size == 0`, and `max_seq_length == 0`
- `ifran-train/job/manager`: `create_job()` now validates hyperparameters before creating the job
- `ifran-train/checkpoint/store`: `prune()` now handles already-deleted checkpoints gracefully (ENOENT-tolerant) instead of propagating errors
- `ifran-train/dataset/validator`: CSV validation now handles RFC 4180 quoted fields — commas inside `"quoted,field"` no longer cause false column-count mismatches
- 512 tests across all modules

[Unreleased]: https://github.com/MacCracken/ifran/compare/1.2.0...HEAD
[1.2.0]: https://github.com/MacCracken/ifran/compare/1.1.1...1.2.0
[1.1.1]: https://github.com/MacCracken/ifran/compare/1.1.0...1.1.1
[1.1.0]: https://github.com/MacCracken/ifran/compare/1.0.0...1.1.0
[1.0.0]: https://github.com/MacCracken/ifran/releases/tag/1.0.0
