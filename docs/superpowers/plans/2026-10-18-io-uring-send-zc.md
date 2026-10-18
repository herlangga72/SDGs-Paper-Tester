# io_uring SEND_ZC Response Path Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add optional, efficient `IORING_OP_SEND_ZC` response sending at the shared HTTP writer so every endpoint is covered, then retain it only if comparable before/after benchmarks support the change.

**Architecture:** Keep routing and response construction in `web.rs`. Add Linux/feature-gated response transport in `web_support/io_backend.rs`, with a separately initialized send ring, explicit SEND_ZC primary/notification CQE lifetime handling, partial-send progression, and a safe ordinary-write path for small payloads or unavailable operations. Share no request/response state across handlers. Benchmark the current accept-io_uring baseline and the modified binary with the same tool, fixture, routes, concurrency, and repetitions.

**Tech Stack:** Rust 2021, existing optional `io-uring` 0.7.15 dependency and feature, `std::net::TcpStream`, Cargo tests, `wrk` Lua scripts.

## Global Constraints

- Default and non-Linux builds must retain the ordinary response-write path.
- All endpoint responses must pass through the same transport decision point.
- Preserve response bytes, headers, gzip, close behavior, access logging, and route semantics.
- Never release a SEND_ZC buffer before its completion notification when one is issued.
- Never retry bytes through ordinary writes if SEND_ZC may already have sent part of the response.
- Do not claim a performance improvement unless comparable repeated runs show a material improvement without correctness regressions or elevated failures.
- Localhost measurements are not production-capacity evidence.

---

## File map

- Modify `rust/src/bin/web_support/io_backend.rs`: feature-gated SEND_ZC capability probe, safe send-ring lifecycle, response-send helper, completion/partial-send handling, and testable send behavior.
- Modify `rust/src/bin/web.rs`: replace the direct response `write_all` call with the shared transport helper while retaining ordinary write fallback for default builds and ineligible responses.
- Modify `rust/Cargo.toml` and `rust/Cargo.lock` only if the existing `io-uring` feature lacks required APIs or configuration. Prefer no additional dependencies.
- Create `benchmarks/send-zc-post.lua`: fixed-fixture POST request builder used identically for before/after comparisons.
- Create `benchmarks/send-zc-2026-10-18.md`: hardware/kernel/tool/build details, baseline and after results, failure counts, and recommendation.

### Task 1: Capture and preserve pre-change baseline

**Files:** `benchmarks/send-zc-post.lua`, `benchmarks/send-zc-2026-10-18.md`.

- [x] Add a wrk script that loads a passed fixed fixture and sends POST requests to a selected path.
- [x] Build the unchanged server with `cd rust && cargo build --release --features io-uring --bin web`.
- [x] Run it with `SDG_ROOT` pointed at isolated scratch state so load tests do not mutate tracked access logs, counters, or visitor data.
- [ ] Record baseline runs for `/health`, `/static/app.js`, `/match`, `/api/match`, and `/api/keywords`, at concurrency 8 and 32, three repeats, with `wrk -t4 -d8s --latency`; use the committed match and keyword fixtures.
- [ ] Save raw output in `$JCODE_SCRATCH_DIR/send-zc-baseline-20261018-wrk.txt`, and record the source revision, active backend/header, Linux/kernel, online CPUs, compiler, and wrk version in the benchmark report.
- [ ] Verify representative endpoint status and response-body sizes with `curl`, and confirm no benchmark-generated data touched tracked runtime files.
- [ ] Commit the reusable benchmark script and baseline report before implementation.

### Task 2: Implement and test shared SEND_ZC response sending

**Files:** `rust/src/bin/web_support/io_backend.rs`, `rust/src/bin/web.rs`, optional Cargo feature files only if necessary.

- [ ] Read the exact `io-uring` 0.7.15 `SendZc` builder and `IoUring` completion APIs before coding. Ensure the `SendZc` opcode is probed independently from `Accept`.
- [ ] Add tests first for: no initialized send ring uses ordinary writes; empty response completes without invalid ring submission; a local TCP peer receives the exact response bytes; the response storage remains alive through a notification CQE; partial CQE results advance the buffer without duplicate or missing bytes; an unsupported-opcode/error path falls back only if zero bytes were sent.
- [ ] Implement a Linux-feature-gated send ring initialized once at server startup. Keep it separate from the accept ring so response sends do not pause `accept_one`. Serialize only access required by the ring API; use a conservative payload cutoff determined from baseline response sizes and later comparisons. The ordinary `write_all` path remains for below-cutoff responses, missing capability, and safe pre-send fallback.
- [ ] For each submitted SEND_ZC, associate CQEs using stable `user_data`; consume the result CQE, wait for and consume the notification CQE when `IORING_CQE_F_MORE` indicates it is required, and do not drop/mutate the response buffer until the notification arrives. Advance by each positive send result until all bytes are sent. Treat zero-byte results as `WriteZero`.
- [ ] If an error happens after any response bytes were sent, stop and close the connection rather than retrying the full buffer and duplicating a prefix. Fall back to `write_all` only before any bytes may have been sent.
- [ ] Wire the helper into the single `handle_conn` response-write location; do not add endpoint-specific branches or change response headers merely to report send mode.
- [ ] Run focused tests until all SEND_ZC lifecycle and byte-integrity tests pass. Commit the implementation after tests.

### Task 3: Verify portability, endpoint compatibility, and performance decision

**Files:** `benchmarks/send-zc-2026-10-18.md`, changed Rust files.

- [ ] Run `cd rust && cargo test --bin web`.
- [ ] Run `cd rust && cargo test --features io-uring --bin web` and `cd rust && cargo build --release --features io-uring --bin web`.
- [ ] Verify default `cd rust && cargo build --release --bin web` and check non-Linux compilation if an installed target is available.
- [ ] Run `curl` assertions against `/health`, `/static/app.js`, `/match`, `/api/match`, and `/api/keywords`; compare status, body bytes, `Content-Length`, gzip behavior, and existing headers against the baseline.
- [ ] Rerun the identical `wrk` commands, same server isolation, fixtures, concurrency, repeats, and run duration. Capture backend selection and zero-failure evidence.
- [ ] Compare throughput, mean and percentile latency, response sizes, failures, and run-to-run variance for each route and concurrency. Choose whether SEND_ZC stays enabled based on measured results, not intuition. If results are neutral/noisy or worse, disable the optimization by default or revert it, and record why.
- [ ] Update the benchmark report with raw-output location, summary table, limitations, and explicit keep/disable recommendation. Commit the measured report and final implementation state.
