# ifran — Current State

> Refreshed every release. CLAUDE.md is preferences/process/procedures
> (durable); this file is **state** (volatile — rewrite in place, don't
> accrete; history lives in the CHANGELOG + port-ledger).

## Version

**2.5.2 — 2026-12-21 (toolchain).** cyrius `6.7.24` with every dep at its latest
tag. A new `ifran.db` is `0600`, and `dataset validate` fails JSONL lines that
break after their first pair. Suite **186/186**. Detail in CHANGELOG `[2.5.2]`.

**2.5.1 — 2026-11-05 (packaging).** Releases ship an aarch64 binary and a
multi-arch image (`ghcr.io/maccracken/ifran`, amd64 + arm64); CI runs the
suite as aarch64 code under qemu and dry-runs the image; zugot's `ai/` and
`marketplace/` recipes package 2.5.0. tula `1.6.1`; the metadata table is not
counted as a tensor. Suite **186/186**. Detail in CHANGELOG `[2.5.1]`.

**2.5.0 — 2026-11-04 (the experiment auto-loop).** `[sweep.eval]` runs a
recorded eval per combo and ranks the combos by it (`sweep best <id>`
re-ranks); `store add` records tula's strict canonical-layout check, with
opt-in `--strict` / `--require-signed`, and copies atomically; `IFRAN_HOME`
roots the db, store, datasets and keys (set explicitly in the images and
units). tula `1.4.0`. All additive; a 2.4.1 `ifran.db` migrates in place.
Suite **183/183**. Detail in CHANGELOG `[2.5.0]`.

**2.4.1 — 2026-11-04 (packaging).** `docker/` and `deploy/` converted from the
Rust server to the Cyrius CLI and verified: four images (source, release,
dev, GPU trainer) plus compose, systemd units for the reaper (oneshot +
timer) and per-job runs, and a zugot-format package recipe. Workflow actions
moved to their latest stable releases (checkout v7.0.1, action-gh-release
v3.0.3), CI smokes the image, `sbom.yml` retired. Suite **133/133**. Detail in
CHANGELOG `[2.4.1]`.

**2.4.0 — 2026-11-04.** tula `1.2.0`; `assert`/`bench` moved to the `[test]`
scope (binary −17 KB); readers of a non-`STR` column (a foreign or damaged
`ifran.db`) fail cleanly instead of writing before a buffer; `tests/`
lint-clean. No surface change. Suite **133/133**. Detail in CHANGELOG
`[2.4.0]`.

**2.3.3 — 2026-11-04 (housekeeping).** `scripts/` and
`release-automation.yml` ported from cargo to cyrius; CI resolves with
`cyrius deps --locked`; CONTRIBUTING rewritten for the Cyrius project; the
roadmap is forward-looking only, by release line. Suite **129/129**. Detail in
CHANGELOG `[2.3.3]`.

**2.3.0–2.3.2 — 2026-11-04.** cyrius `6.6.20` → `6.7.9` (git-first resolution)
→ `6.7.18`, with the deps following each pin; bayan's deprecated getters
replaced (no behavior change), and `dataset validate` now fails duplicate-key
JSONL lines (bayan 1.11.1); sweep combos honor the template's `timeout_s`
again (broken since 2.1.0). Detail in CHANGELOG `[2.3.0]`–`[2.3.2]`.

**2.2.1–2.2.3 — 2026-09-11 → 11-04 (toolchain maintenance).** cyrius
`6.4.3` → `6.6.2` (the `Result` value form; `rust-old/` removed) → `6.6.20`,
with the deps following each pin. Detail in CHANGELOG `[2.2.1]`–`[2.2.3]`.

**2.2.0 — RELEASED 2026-07-05 (the pre-removal-audit additives).** Sweep
leaderboard (`sweep best <id> <metric> [min|max]` — eval-extractor metrics
ranked by direction) · sweep budgets (`max_trials` announced cap +
`time_budget_s` wall-clock stop) · `dataset validate <id>` (NUL/line/JSONL
checks) · 4-state preferences (`pref tie|bothbad`, exported with `a`/`b`
fields) + pair `conf 0-100` (new column, migrated). Suite **120**; all proven
live incl. tarka `--pref` skipping the new kinds loudly. The other 4 audit
items are roadmapped with blockers ([`roadmap.md`](roadmap.md)). Detail in
CHANGELOG `[2.2.0]`.

**2.1.0 — RELEASED 2026-07-05 (Lane 1 executor hardening).** `timeout_s`
enforcement (poll-paced capture, SIGKILL → `timed-out`/137) · child PID
recorded on the run row + `ifran reap` (signal-0 probe; orphans only
definitely-dead rows) · quoted `args` (escapes; unterminated rejects loud) ·
`ifran show <id>` (full record + 4 KB line-aligned log tail). Suite 77→**100**;
all proven live. Detail in CHANGELOG `[2.1.0]`. The `rust-old/` removal window
is now OPEN (~2.1/2.2 per the hold) — a user call, not automatic.

**2.0.0 — RELEASED + TAGGED 2026-07-05.** The Cyrius port shipped whole (the
M0–M6 arc + stabilization + cmdit CLI, 2026-07-04→05); cut detail in
CHANGELOG `[2.0.0]`, the port record in [`port-ledger.md`](port-ledger.md).
Post-release doc sweep done 2026-07-05 (roadmap = the post-2.0 lanes; Rust-era
ADRs/docs relocated to `rust-old/docs/`; README/CLAUDE/guides/dep-watch
rewritten; ADR 0001 + `examples/` seeded).

## Surface (frozen 2.x — `docs/api.md`)

Jobs (`run`/`runs`/`show`/`reap`, quoted args + `timeout_s` — 2.1) · operator
keys (`keys`) · signed model store (`store`) · datasets + real dedup
(`dataset`) · sweeps (`sweep`/`sweeps`) · evals + the benchmark store
(`eval`/`evals`) · preferences + JSONL export (`pref`).
CLI on **cmdit** (generated help/version/errors). Exit codes: `run` = child's,
`eval` = the gate, usage = 2.

## Toolchain & deps

- **Cyrius pin**: `6.7.24` (cyrius.cyml).
- Deps: patra 1.17.3 · sigil 3.14.10 · tula 1.13.0 · cmdit 1.5.1, the latest
  tag of each (pins + watch: [`dependency-watch.md`](dependency-watch.md)).
- **Git first**: a default `cyrius deps` / `build` / `test` resolves the
  tags, sibling checkouts or not. `CYRIUS_LOCAL=1` / `--local` builds the
  `../<dep>` checkouts from `build/local-deps/` instead.
- License: **GPL-3.0-only** (policy: AGPL = desktop apps; the removed Rust
  line keeps its original AGPL in git history).

## Tests / quality

- `tests/ifran.tcyr` — **186/186** on cyrius 6.7.24, x86_64 and aarch64 (jobspec, executor incl. failure paths, keys,
  model store incl. tamper-detection, datasets incl. dedup, sweeps incl.
  seeded-random reproducibility, evals, prefs incl. JSON-escaping round-trip).
  All against `/tmp`.
- Audit PASS (`docs/audit/2026-07-05-audit.md`, 0 changes) · benchmarks
  captured (`docs/benchmarks.md` — orchestration overhead ~0.6 ms/job).
- Packaging: CI's `docker` job builds `docker/Dockerfile` and runs a job
  inside it; CI's build job also builds `docker/Dockerfile.release` for amd64
  and arm64 (not pushed). The dev/trainer images, compose, the systemd units
  (`systemd-analyze verify` + a sandboxed `systemd-run`) and the recipes'
  build/install steps were verified by hand (2.4.1, 2.5.1), not in CI. The
  source-build images on an arm64 host are untested (the installer has an
  aarch64 toolchain; nothing here can run arm64 build steps).

## Consumers / proof

The v1.0-acceptance workspace ran **attn11** (train + 3-combo sweep),
**anukūlana** (HF-fidelity oracle as eval 1, `maxrel=0.000001049`; NF4
checkpoint + adapter in the signed store), and **tarka** (ALL GATES PASS) —
entirely as recorded ifran jobs over ifran-curated datasets, with a preference
set exported. **SY** still HTTP-proxies the Rust ifran — re-wiring is Lane 4's
trigger.

## In flight / next

Nothing in flight. The next work is in [`roadmap.md`](roadmap.md), and none of
it is ready without a trigger: 2.6.x waits on cross-repo triggers (Lane 4
bote-MCP on the SY re-wire, the benchmark harness on a serving path); 2.7.x
is the server stage (Lane 6, the priority queue); later 2.x is demand- or
platform-gated (Lane 5, Lane 7, annotation sessions on tanur, agnos). Each
release tag also needs the zugot recipe sync (CONTRIBUTING, release step 4).
Closed so far: Lanes 1–3, the `rust-old/` removal and its audit triage, the
2.5.0 minor and the 2.5.x packaging work — history in the CHANGELOG.
