// Paste into dispatch wait translation unit (anonymous namespace).
// TT_METAL_CQ_WAIT_SLEEP_US: unset => 50µs sleep phase; 0 => stock (yield or busy-wait).
// TT_METAL_CQ_WAIT_SPIN: spin/yield polls before sleep phase (default 128).

inline long cq_wait_sleep_us_from_env() {
    static const long sleep_us = []() -> long {
        const char* value = std::getenv("TT_METAL_CQ_WAIT_SLEEP_US");
        if (value == nullptr || value[0] == '\0') {
            return 50;
        }
        char* end = nullptr;
        const long parsed = std::strtol(value, &end, 10);
        if (end == value || parsed < 0) {
            return 50;
        }
        return parsed;
    }();
    return sleep_us;
}

inline uint32_t cq_wait_spin_budget() {
    static const uint32_t budget = []() -> uint32_t {
        const char* value = std::getenv("TT_METAL_CQ_WAIT_SPIN");
        if (value == nullptr || value[0] == '\0') {
            return 128;
        }
        char* end = nullptr;
        const long parsed = std::strtol(value, &end, 10);
        if (end == value || parsed < 0) {
            return 128;
        }
        return static_cast<uint32_t>(std::min(parsed, 1'000'000L));
    }();
    return budget;
}

inline void cq_wait_backoff(bool yield_when_unset = true) {
    const long sleep_us = cq_wait_sleep_us_from_env();
    if (sleep_us == 0) {
        if (yield_when_unset) {
            std::this_thread::yield();
        }
        return;
    }
    thread_local uint32_t polls = 0;
    const uint32_t budget = cq_wait_spin_budget();
    polls++;
    if (polls <= budget) {
        std::this_thread::yield();
        return;
    }
    polls = 0;
    std::this_thread::sleep_for(std::chrono::microseconds(sleep_us));
}