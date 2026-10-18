# io_uring SEND_ZC Response Path Design

**Date:** 2026-10-18  
**Status:** Approved for implementation and benchmark comparison

## Goal

Evaluate `IORING_OP_SEND_ZC` as an optional Linux response-send optimization for the Rust HTTP server, covering responses from every endpoint through the existing shared response writer. Keep the ordinary threaded/write path available wherever io_uring or SEND_ZC cannot be used. Use repeatable before/after measurements to decide whether to retain the optimization.

## Current context

`rust/src/bin/web.rs::handle_conn` performs routing and constructs every HTTP response, then writes the complete response buffer with `TcpStream::write_all`. The optional `io-uring` feature currently uses a ring only for connection acceptance in `rust/src/bin/web_support/io_backend.rs`; each accepted connection is handled synchronously on its own thread. The existing endpoint and concurrent benchmark documents provide reusable request fixtures and workload definitions. This host has `wrk` and `curl`; ApacheBench is not installed.

## Approaches considered

1. **Use the accept ring directly from response-handler threads:** avoids a new ring but requires moving ring ownership into concurrent handlers and complicates submission/completion synchronization.
2. **Add a separately owned shared send ring:** allows every handler to submit response sends, but shared ring access must not serialize all response work or invalidate buffers before send notifications. This is the selected direction only if a safe, low-overhead ownership boundary can be implemented.
3. **Keep ordinary writes:** simplest and portable, and may outperform SEND_ZC for the application's mostly small responses. This remains the fallback and is also the outcome if the measured implementation is not worthwhile.

The implementation must verify crate/kernel support and response-size behavior. It must not claim that every SEND_ZC request results in hardware/kernel zero-copy. Small responses may bypass SEND_ZC under an evidence-based adaptive threshold.

## Design

- Centralize transport selection at the existing shared response-write point so routes do not need per-endpoint changes.
- Gate SEND_ZC code behind the existing optional Linux `io-uring` feature. Default and non-Linux builds retain the current ordinary-write behavior.
- Preserve response bytes, headers, content length, close semantics, gzip behavior, route logging, and endpoint behavior.
- Correctly handle partial sends, CQE errors, and the SEND_ZC notification CQE. Keep the response allocation alive until the kernel signals it is safe to release. Never retry a possibly partially completed response through ordinary writes, which could duplicate bytes.
- Fall back to ordinary writes only when the operation is known not to have sent response bytes or when SEND_ZC is not selected. On runtime ring failure, report the failure and preserve service behavior.
- Apply an adaptive payload-size cutoff only when benchmark evidence supports it. Cover all response sizes and all endpoints through the shared writer, while allowing small payloads to use the faster ordinary path.
- Report the active response-send mode in diagnostics or a response header only if it can be done without changing existing API semantics; do not conflate accept backend with send backend.

## Validation and decision criteria

1. Capture a baseline on the current source before changing server behavior. Record revision, build command, kernel/CPU, tools, backend actually selected, routes, concurrency, request counts, repeats, and errors.
2. Run correctness tests for ordinary and SEND_ZC response paths, including short writes/partial completions, operation errors, completion notification lifetime, and fallback. Verify representative endpoint payloads and headers.
3. Build/test default and Linux `io-uring` feature configurations. Confirm feature-disabled and fallback behavior.
4. Repeat the same endpoint/concurrency workload after the change under comparable conditions. Compare throughput, mean/tail latency, failures, and variability. Include large and small response examples.
5. Keep SEND_ZC enabled by default only if repeated comparable measurements show a material improvement without correctness regressions or elevated failures. Otherwise retain it as opt-in/disabled or revert the optimization, documenting the evidence.
6. Treat local loopback results as local evidence, not production capacity claims.

## Out of scope

- Replacing the synchronous HTTP server or rewriting routing/request processing.
- Applying SEND_ZC to unrelated outbound HTTP clients, file writes, or logs.
- Claiming guaranteed zero-copy for all response sizes or environments.
- Deploying the change or claiming production gains without production measurements.
