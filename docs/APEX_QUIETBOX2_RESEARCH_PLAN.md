# Project Apex: QuietBox 2 intelligence and performance roadmap

Status: proposed research plan, 2026-12-23. No QuietBox 2 results claimed.

## Mission
Build the strongest practical local reasoning system on one Blackhole QuietBox 2. Maximize verified task quality, interactive speed, sustained throughput and energy efficiency. Compete with leading local deployments first; cloud frontier models are stretch comparators on bounded tasks. One resident model weight pool, no ensemble of full models, no required cloud inference. Do not optimize parameter count or utilization at the expense of correct answers.

## Relationship to UpTens
UpTens is the native performance and monitoring layer; TensCUDA is the compatibility layer. Keep Apex as an isolated experimental subsystem initially, with a clean backend interface allowing later extraction to a separate repository. Use native TT-Metalium/TT-NN and vLLM-TT for performance, not the CUDA compatibility shim. Preserve existing P150 behavior and tests. README reports P150 aggregate Llama-8B throughput and GPT-OSS-20B results; these are not QB2 or single-user results. Reuse benchmark and monitoring infrastructure after inspecting it.

## P0: Hardware and baseline laboratory
- Confirm SKU, chip count, topology, per-device usable DRAM, host RAM, firmware, KMD, runtime, cooling and power limits on arrival. Planning assumption: two P300-class cards, four Blackhole chips, 128 GB aggregate accelerator DRAM; verify rather than treating as unified memory.
- Pin runtime, model revision, tokenizer, precision, kernel versions, and configuration in run manifests. Record temperature, throttling, device/host memory, interconnect, power source and measurement uncertainty.
- Establish Qwen3-32B or other vendor-supported baseline, Llama 70B if supported, and existing GPT-OSS-20B as a porting smoke test. Reproduce stock native inference before applying optimizations.
- Candidate bakeoff: GPT-OSS-120B, Qwen3-Next-80B-A3B, Qwen3-30B-A3B, Gemma family (strongest supported variant), and supported dense 70B models. Verify actual model and kernel support, licenses, precision and quality; no assumption that a nominal 4-bit model fits or runs. Test sequentially, never require all weights resident. Do not prioritize 235B-class models until memory and runtime feasibility are proven.
- Measure actual per-chip allocations including weights, metadata, KV cache, activations, scratch and fragmentation. Test 1/4/8/16/32 concurrent sequences and 2K/8K/32K contexts where supported. Establish safe memory headroom empirically.
- Exit: reproducible baseline, compatibility matrix, quality and performance results, chosen resident model with documented tradeoffs.

## P1: Single-resident inference engine
Implement backend interface for generate, batch, cancel, health, capabilities and metrics. Use an OpenAI-compatible gateway; support streaming and cancellation. Keep a single distributed weight pool. Independent sequences share weights, not private mutable KV state. Reuse common prefixes only when semantically and tenant-safe. Compare supported tensor/expert parallel layouts and measure collective overhead. Avoid host weight offload unless a controlled test proves a net benefit. Tune prefill/decode scheduling, continuous batching and KV allocation. Quantization is an experiment with quality gates, not an assumption. Preserve stock runtime fallback.

## P2: Adaptive reasoning (no model training required)
Task -> budget controller -> plan -> candidate generation -> deterministic verification / critic -> targeted revision -> final answer or abstain.
- Fast: direct generation; balanced: plan and verify; deep: bounded parallel candidates; extreme: adaptive search under explicit token, wall-clock, energy and memory limits.
- Reuse the same model for all logical expert roles. Native MoE routing remains inside the model; prompt roles are not additional trained neural experts.
- Branch from shared prompt prefixes where supported; keep branch state isolated. Rank candidates by executable tests, evidence and task-specific scores, not just model self-confidence.
- Stop on verified success, diminishing returns, budget exhaustion or cancellation. Do not force extra loops for simple tasks. Detect repeated states and contradictory outputs.
- Sandboxed Python/math/code verification with network disabled by default, timeouts, resource caps and no access to credentials. Treat retrieved content as untrusted.
- Expose answer, evidence, confidence limitations and concise audit metadata, not private reasoning traces.

## P3: Blackhole performance engineering
Profile before patching. Measure per-chip imbalance, expert routing skew, collective traffic, DRAM bandwidth, compute occupancy and cache pressure. Investigate expert placement, fused routing/dispatch, overlap of compute and communication, supported low precision, paged KV and prefix caching. Use upstream-supported APIs first. Gate custom patches by correctness, reproducibility, license and rollback. Never bypass thermal/power protections. Compare single-user latency against aggregate throughput; optimize both with separate profiles.

## P4: Evaluation-driven learning
Collect opt-in, sanitized task outcomes, verifier results, latency and compute budgets. Train a lightweight budget/ranking controller only after enough labeled examples exist. Keep evaluation holdouts isolated; do not train on test solutions. Compare against deterministic heuristics. Consider LoRA/distillation offline with verified data and separate training resources if needed. No automatic production weight updates. Promote only after regression gates and human review.

## P5: Original architecture research
Explore recurrent sparse MoE with shared blocks, latent state updates, cross-loop attention and learned halting. This is a separate neural architecture experiment, not a simple inference wrapper or a guaranteed modification of existing pretrained models. Start with small prototypes, compare matched parameter and compute budgets, establish training stability, then consider larger models. Assess custom TT kernels and training compute requirements before committing. Preserve deployable P2 system if research fails.

## Evaluation and competitive gates
Use pinned benchmark versions and prompts: MATH-500, GPQA Diamond, AIME sets, SWE-bench Verified subset then full where feasible, structured extraction, citation verification and synthetic enterprise workflows. Use public or synthetic data only in this public repo. No confidential customer data. Compare against direct generation of the identical model and precision, fixed-budget best-of-N, adaptive loops, strongest other supported local model, and external local hardware baselines when independently reproducible. Cloud references are optional evaluation comparators, never runtime dependencies.
Record accuracy/pass@1, confidence intervals, invalid outputs, abstentions, TTFT, inter-token latency p50/p95, end-to-end latency, unique generated tokens/s (single user and aggregate), peak per-chip memory, wall power and joules per verified correct answer. Include prefill, all reasoning branches, verification and host work. Report equal-budget and maximum-quality comparisons separately. Never compare aggregate tokens/s to single-user throughput.
Proposed gates (not achieved): >=10% relative error reduction over same-model direct inference on held-out verifiable tasks at a documented compute budget; no material regression on simple tasks; zero OOMs in declared supported workload; 24-hour mixed-load soak without crashes or unbounded memory growth; reproducible results across three runs. Stretch: 30-50% relative error reduction and frontier-level scores on selected tasks. Publish Pareto curves, failures and negative results; no blanket claim of beating all local or enterprise models.

## Enterprise readiness
Local-only by default; API keys, tenant isolation, per-tenant quotas, cancellation, bounded queues, redacted logs, encrypted transport for remote access, model/license inventory, health/readiness endpoints, metrics, versioned configuration and rollback. No external telemetry without opt-in. A single workstation is not high availability; document recovery and downtime expectations.

## Proposed implementation layout
- apex/backends/ : mock and native TT adapters
- apex/engine/ : budgets, branching, verification, ranking
- apex/api/ : gateway and streaming
- apex/eval/ : manifests, datasets, scoring, Pareto reports
- tests/apex/ : unit, mock integration, cancellation, isolation, regressions
- docs/apex/ : architecture decisions, compatibility and measured results
Names are proposed; inspect existing repository conventions before implementation.

## Execution sequence
Before hardware: audit repo; create isolated package, mock backend, deterministic evaluation harness, budget controller, verifier and CLI. Unit-test stopping, cancellation, budget accounting and failure handling. No fabricated accelerator benchmarks.
Arrival week: inventory and stock baseline; sequential model bakeoff; choose resident model.
Next 2-4 weeks: adaptive inference, matched-budget experiments, profiling and regression gates.
Following 1-3 months: native optimization, enterprise hardening and learned controller if data supports it.
Longer-term: latent recurrent MoE research contingent on evidence and training resources.
Timelines are estimates, not commitments.

## First implementation ticket
Inspect existing UpTens native scripts and GPT-OSS notes. Implement an isolated mock-backed Apex evaluation CLI and run manifest schema, with tests for deterministic scoring and budget accounting. Do not modify production P150 paths or install drivers remotely. Next, document the QB2 bring-up checklist and model bakeoff commands after validating vendor support. Each phase must end with tests, documented measurements or explicit blockers, and a reviewable commit.
