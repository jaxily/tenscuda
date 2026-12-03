#!/usr/bin/env bash
# Create sleep-only CQ wait branch and commit on tens tt-metal checkout.
set -euo pipefail
cd /home/jake/tt-metal

git stash push -m "wip-cq-wait-local" -- tt_metal/impl/dispatch/cq_backing.cpp || true
git fetch origin main
git checkout -B fix/cq-wait-sleep-us origin/main

python3 <<'PY'
from pathlib import Path

path = Path("tt_metal/impl/dispatch/cq_backing.cpp")
text = path.read_text()

old = r"""namespace tt::tt_metal {

namespace {

// The timeout counts from the last change in get_progress(); a non-positive timeout_duration waits forever.
template <typename StillWaiting, typename OnTimeout, typename GetProgress>
void loop_and_wait_with_timeout(
    MetalContext& ctx,
    const StillWaiting& still_waiting,
    const OnTimeout& on_timeout,
    std::chrono::duration<float> timeout_duration,
    const GetProgress& get_progress,
    std::chrono::milliseconds progress_update_interval,
    ChipId device_id,
    std::atomic<bool>* exit_condition = nullptr) {
    tt::tt_metal::internal::L1EccHaltWatch ecc_watch(ctx, device_id);
    if (timeout_duration.count() > 0.0f) {
        auto last_progress_time = std::chrono::high_resolution_clock::now();
        uint32_t last_progress_value = 0;
        // First sampled after one interval; most waits end sooner.
        auto last_progress_update_time = std::chrono::high_resolution_clock::now();

        while (true) {
            if (exit_condition != nullptr && exit_condition->load(std::memory_order_acquire)) {
                break;
            }

            if (!still_waiting()) {
                break;
            }

            if (std::chrono::high_resolution_clock::now() - last_progress_update_time >= progress_update_interval) {
                uint32_t current_progress = get_progress();

                last_progress_update_time = std::chrono::high_resolution_clock::now();
                if (current_progress != last_progress_value) {
                    last_progress_value = current_progress;
                    last_progress_time = std::chrono::high_resolution_clock::now();
                }
            }

            auto current_time = std::chrono::high_resolution_clock::now();
            auto elapsed = std::chrono::duration<float>(current_time - last_progress_time).count();

            if (elapsed >= timeout_duration.count()) {
                ecc_watch.check_now();
                on_timeout();
                break;
            }
            ecc_watch.poll();

            std::this_thread::yield();
        }
    } else {
        while (exit_condition == nullptr || !exit_condition->load(std::memory_order_acquire)) {
            ecc_watch.poll();
            if (!still_waiting()) {
                break;
            }
        }
    }
}
"""

new = r"""namespace tt::tt_metal {

namespace {

// Optional host backoff while spin-polling completion/fetch queues.
// Unset / 0 preserves historical behavior (yield on the timed path; busy-wait
// on the untimed path). Set TT_METAL_CQ_WAIT_SLEEP_US (e.g. 50) to sleep that
// many microseconds per poll iteration and cut host CPU usage under vLLM-TT
// light load without a measurable tok/s drop on Blackhole P150.
inline long cq_wait_sleep_us() {
    static const long sleep_us = []() -> long {
        const char* value = std::getenv("TT_METAL_CQ_WAIT_SLEEP_US");
        if (value == nullptr || value[0] == '\0') {
            return 0;
        }
        char* end = nullptr;
        const long parsed = std::strtol(value, &end, 10);
        if (end == value || parsed < 0) {
            return 0;
        }
        return parsed;
    }();
    return sleep_us;
}

inline void cq_wait_backoff(bool yield_when_unset) {
    const long sleep_us = cq_wait_sleep_us();
    if (sleep_us > 0) {
        std::this_thread::sleep_for(std::chrono::microseconds(sleep_us));
    } else if (yield_when_unset) {
        std::this_thread::yield();
    }
}

// The timeout counts from the last change in get_progress(); a non-positive timeout_duration waits forever.
template <typename StillWaiting, typename OnTimeout, typename GetProgress>
void loop_and_wait_with_timeout(
    MetalContext& ctx,
    const StillWaiting& still_waiting,
    const OnTimeout& on_timeout,
    std::chrono::duration<float> timeout_duration,
    const GetProgress& get_progress,
    std::chrono::milliseconds progress_update_interval,
    ChipId device_id,
    std::atomic<bool>* exit_condition = nullptr) {
    tt::tt_metal::internal::L1EccHaltWatch ecc_watch(ctx, device_id);
    if (timeout_duration.count() > 0.0f) {
        auto last_progress_time = std::chrono::high_resolution_clock::now();
        uint32_t last_progress_value = 0;
        // First sampled after one interval; most waits end sooner.
        auto last_progress_update_time = std::chrono::high_resolution_clock::now();

        while (true) {
            if (exit_condition != nullptr && exit_condition->load(std::memory_order_acquire)) {
                break;
            }

            if (!still_waiting()) {
                break;
            }

            if (std::chrono::high_resolution_clock::now() - last_progress_update_time >= progress_update_interval) {
                uint32_t current_progress = get_progress();

                last_progress_update_time = std::chrono::high_resolution_clock::now();
                if (current_progress != last_progress_value) {
                    last_progress_value = current_progress;
                    last_progress_time = std::chrono::high_resolution_clock::now();
                }
            }

            auto current_time = std::chrono::high_resolution_clock::now();
            auto elapsed = std::chrono::duration<float>(current_time - last_progress_time).count();

            if (elapsed >= timeout_duration.count()) {
                ecc_watch.check_now();
                on_timeout();
                break;
            }
            ecc_watch.poll();

            cq_wait_backoff(/*yield_when_unset=*/true);
        }
    } else {
        while (exit_condition == nullptr || !exit_condition->load(std::memory_order_acquire)) {
            ecc_watch.poll();
            if (!still_waiting()) {
                break;
            }
            // Untimed path was a pure busy-wait. Sleep only when requested via env.
            cq_wait_backoff(/*yield_when_unset=*/false);
        }
    }
}
"""

if old not in text:
    raise SystemExit("anchor not found on origin/main cq_backing.cpp")
path.write_text(text.replace(old, new, 1))
print("applied sleep-only patch")
PY

git add tt_metal/impl/dispatch/cq_backing.cpp
git commit -m "$(cat <<'EOF'
fix(dispatch): optional CQ wait sleep to cut host CPU busy-wait

When TT_METAL_CQ_WAIT_SLEEP_US is unset, preserve historical yield/busy-wait
behavior. When set (e.g. 50), sleep that many microseconds per completion/
fetch-queue poll iteration.

On Blackhole P150 with vLLM-TT Llama-3.1-8B, TT_METAL_CQ_WAIT_SLEEP_US=50
cut light-load EngineCore CPU ~157% -> ~74% with tok/s unchanged (~49.5).

EOF
)"

git status -sb
git log -1 --format='%h %s'
git push -u jaxily HEAD
EOF
