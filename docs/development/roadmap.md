# ifran — Roadmap

> What comes next, by release line. Shipped work lives in the
> [CHANGELOG](../../CHANGELOG.md) (the port record in
> [`port-ledger.md`](port-ledger.md)); live state →
> [`state.md`](state.md); the frozen surface →
> [`../api.md`](../api.md) + [`STABILITY.md`](../../STABILITY.md).

Everything here is additive on the frozen 2.x surface. Nothing is calendared:
an item opens when its trigger fires or the maintainer pulls it forward. A
release line is the earliest an item could land, not a promise that it will.

## 2.6.x — cross-repo triggers

- **Lane 4 — the bote-MCP interface** (*trigger*: SecureYeoman re-wires off
  its Rust-ifran HTTP proxy). Expose the run/store/dataset/eval verbs as MCP
  tools via **bote**. The CLI stays the primary surface; the Rust REST boundary
  is not carried over. Parity target:
  [`reference/`](reference/) (`sy-integration`, `bridge-protocol`,
  `api-reference`). `proto/` still holds the Rust line's gRPC definitions
  (`bridge`, `ifran`, `training`): keep them as part of that reference, or
  retire them once Lane 4 picks its transport.
- **Structured benchmark harness** (MMLU/HellaSwag/HumanEval formatters and
  scorers). *Blocked on a serving path*: the harness scores inference results,
  so it needs hoosh serving (or the Lane 4 re-wire) to have something to score.
  The exit-code gate + metric extraction stays the default.

- **A signed shard manifest must not be stored as `verified`** (*trigger*: tula and anukulana make shard sets the
  normal way to store a big model). A manifest is an ordinary signed tula file with no tensors, and `src/store.cyr`
  runs `tula_verify` on the one file it is given. So ifran would record `verified` although no shard was hashed or
  copied. Open a manifest with tula's `tula_set_open`, which checks every shard, and store the whole set; or refuse
  one. Done when a set with one changed byte in one shard is refused, in a test. Found 2026-12-22 by reading the code;
  not reproduced.

## 2.7.x — server stage

- **Lane 6 — approval, quotas, journal depth.** Job approval gates, per-set
  quotas, and a **libro**-backed run journal (an audit chain), with the
  aegis/kavach seams. A single-operator box doesn't need them; multi-user,
  server-stage deployments do.
- **Job priority queue** (Low/Normal/High/Critical). *Blocked on a scheduler or
  daemon existing*: fork-per-invocation ifran has no queue to prioritize. Lands
  with Lane 6 or Lane 7.

## Later 2.x — demand- or platform-gated

- **Lane 5 — black-box optimization sweeps** (GP-BO / CMA-ES over job
  templates; *trigger*: a sibling sweep actually needs it). The one unmapped gap
  from the 2026-06-25 mining (agnosticos `planning/ml-product-mining.md`).
  Prototype on rosnet + tyche. Grid and seeded-random stay the honest default.
- **Lane 7 — distributed execution** (*rides the seema port*). Multi-node job
  placement is seema's work, not ifran-local; the model store is already the
  shared substrate seema's fleet distribution needs.
- **Annotation sessions** (lifecycle, next-unannotated cursor, stats). *Blocked
  on **tanur***, the desktop model-studio app (agnosticos `planning/tanur.md`;
  desktop stage). ifran never grows a GUI: it stays the CLI control plane, and
  tanur consumes it as its backend. The 4-state preference store is ready.
- **agnos-side story.** Linux-first today (fork/exec and patra are Linux); an
  on-agnos control plane rides patra's and the kernel's own arcs, not ifran's.
- **aarch64 packages.** Releases publish `ifran-aarch64` and an arm64 image
  (2.5.1), but zugot's recipes are `arch = "x86_64"`. Add aarch64 variants when
  an arm64 AGNOS target wants them, and test the source-build images on an
  arm64 runner then (they install cyrius's aarch64 toolchain, untested here).

## Standing rules

- **The extraction watch (second-consumer rule).** The model store
  (`keys.cyr` + `store.cyr`, kept behind a crisp boundary) is the named
  first-extraction candidate. It lifts to a shared lib when a second consumer
  needs the load/verify path without going through ifran (the murti-seam /
  hoosh "load the checkpoint I just produced" case). Do not extract ahead of
  that consumer.
- **Toolchain pins** move per [`dependency-watch.md`](dependency-watch.md):
  `cyrius lib sync --full`, `cyrius deps`, then `cyrius deps --locked`.
- **At each release tag, sync zugot**: `ai/ifran.cyml` (from
  `deploy/agnosticos/ifran.cyml`) and `marketplace/ifran.cyml` take the tag's
  version and the `sha256` lines from its `SHA256SUMS` (CONTRIBUTING, release
  step 4). Synced at 2.5.0.
