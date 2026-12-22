# Dependency Watch

Pinned versions, upgrade paths, and gates for ifran's deps. (The Rust-era
watch — redis/tokio/axum — retired with the port; see `rust-old/`.)

## Pins (cyrius.cyml)

| Dep | Pin | Role | Watch |
|---|---|---|---|
| cyrius | 6.7.24 | toolchain | bump opportunistically per release discipline; check its CHANGELOG + `docs/development/ecosystem-migration.md` first |
| patra | 1.17.3 | run/model/dataset/pref tables | dialect gotchas recorded in CHANGELOG porting notes (0-based binds, no implicit rowid, type-keyword column names). Creates a database `0600` since 1.17. Latest tag; pins 6.7.21; the version the 6.7.24 toolchain bundles |
| sigil | 3.14.10 | ed25519 (keys, tula verify) + sha256 (content addressing) | tula's unresolved-symbol supplier — include BEFORE tula. Latest tag; pins 6.7.24, which bundles 3.14.9, so builds warn that `lib/sigil.cyr` shadows it: the declared tag in use |
| tula | 1.13.0 | artifact format (validate/verify) | format v1 frozen. Latest tag; pins 6.7.18 with sigil 3.13.15; ifran's own sigil is the one compiled. ifran uses `tula_validate_strict` (the recorded `canonical` layout, `--strict`), `tula_has_long_names` + `tula_meta_count` (the reserved names table, 1.3.0, and metadata table, 1.6.0, are not counted as tensors) and `tula_write_file_atomic` (the store's copy). Signing and verifying big files is bound by sigil's SHA-512 (~18 MB/s with 3.13.15, tula 1.4.0 notes; faster since 3.14.6) |
| cmdit | 1.5.1 | CLI (verbs/help/version/exit codes) | API frozen at 1.0; append-only. Latest tag; pins 6.7.18 |

bayan (stdlib) deprecates its single-name getters (`toml_get`,
`bayan_toml_get_sections`, `bayan_json_v_obj_get`, …) in favor of explicit
`_by_cstr` / `_by_str` forms; ifran uses `_by_cstr` throughout since 2.3.1.

Git first (cyrius ≥ 6.7.6): every default `cyrius deps` / `build` resolves the
tag, so a pin move re-vendors in place (`cyrius lib sync --full`, then
`cyrius deps`) and `cyrius deps --locked` confirms `lib/` + `cyrius.lock`
match the tags. The `path = "../<dep>"` lines apply only in local mode
(`CYRIUS_LOCAL=1` / `--local`).

Stdlib set: see `[deps] stdlib` in `cyrius.cyml` (bayan for spec TOML +
JSONL, process/syscalls for the executor, chrono, hashmap for dedup, random
for keygen entropy).

## Sibling binaries (runtime, not build deps)

Jobs execute whatever `bin` names — the proofs used attn11 / tarka /
anukūlana. ifran has **no build dependency** on any sibling; a missing binary
is a recorded exit-127 run.

## Gates

- **agnos target**: blocked on process/patra agnos support (their arcs, not
  ours) — Linux-first by design for now.
- **bote** (Lane 4): becomes a dep only when the MCP interface opens.
