/*
 * zedskel2_cond_fix.c
 *
 * Lightweight Linux LD_PRELOAD guard for a lost-wakeup race in Stereolabs ZED
 * SDK 5.x sl::Fusion (libsl_zed.so ReSynchronizedQueue::pop and
 * SourceQueue::waitForTimestamp).
 *
 * Root cause:
 *   Both internal functions wait on a member std::condition_variable using a
 *   stack-local std::mutex while the notifying thread holds a different member
 *   mutex. When a notification fires between the predicate check and the futex
 *   wait, the wakeup is lost and the thread blocks for the full timeout
 *   (100 ms in ReSynchronizedQueue::pop, 1000 ms in SourceQueue::waitForTimestamp).
 *   In INTRA_PROCESS multi-camera Fusion, sl::Fusion::process() also drives
 *   camera ingestion on the same thread, so a 100 ms lost-wakeup wait halts
 *   ingestion for all cameras and produces periodic 130-160 ms frame gaps.
 *
 * Fix:
 *   Intercept pthread_cond_clockwait() ONLY when the caller passes a
 *   stack-local mutex (within 4096 bytes of the current stack frame, which
 *   cannot occur in valid cross-thread condition variable waits). Cap each
 *   individual kernel sleep quantum to 1-2 ms and return 0 (a standards-
 *   compliant POSIX spurious wakeup) before the caller's real abstime. The
 *   caller's own predicate loop immediately re-checks its ready flag and exits
 *   within <= 1-2 ms on a lost wakeup, while preserving exact abstime timeouts
 *   when no data has genuinely arrived.
 */

#ifndef _GNU_SOURCE
#  define _GNU_SOURCE
#endif

#include <dlfcn.h>
#include <errno.h>
#include <pthread.h>
#include <stdint.h>
#include <time.h>

typedef int (*pccw_fn_t)(pthread_cond_t *, pthread_mutex_t *, clockid_t, const struct timespec *);

static pccw_fn_t g_real_pccw = NULL;

static pccw_fn_t resolve_real_pccw(void) {
    pccw_fn_t fn = __atomic_load_n(&g_real_pccw, __ATOMIC_ACQUIRE);
    if (__builtin_expect(fn == NULL, 0)) {
        fn = (pccw_fn_t)dlsym(RTLD_NEXT, "pthread_cond_clockwait");
        __atomic_store_n(&g_real_pccw, fn, __ATOMIC_RELEASE);
    }
    return fn;
}

__attribute__((constructor))
static void zs2_cond_fix_init(void) {
    (void)resolve_real_pccw();
}

int pthread_cond_clockwait(
    pthread_cond_t *cond,
    pthread_mutex_t *mutex,
    clockid_t clock_id,
    const struct timespec *abstime
) {
    pccw_fn_t real_fn = resolve_real_pccw();
    if (__builtin_expect(real_fn == NULL, 0)) {
        return ENOSYS;
    }

    const uintptr_t m_addr = (uintptr_t)mutex;
    const uintptr_t a_addr = (uintptr_t)abstime;
    if (__builtin_expect(m_addr != 0 && a_addr != 0, 1)) {
        volatile char stack_anchor = 0;
        intptr_t diff = (intptr_t)m_addr - (intptr_t)&stack_anchor;
        if (diff < 0) {
            diff = -diff;
        }
        if (__builtin_expect(diff < 4096, 0)) {
            struct timespec now;
            if (clock_gettime(clock_id, &now) == 0) {
                int64_t rem_ns =
                    ((int64_t)abstime->tv_sec - (int64_t)now.tv_sec) * 1000000000LL +
                    ((int64_t)abstime->tv_nsec - (int64_t)now.tv_nsec);
                /* Use 1 ms quantum for <=150 ms waits (ReSynchronizedQueue::pop) and
                 * 2 ms quantum for longer waits (SourceQueue::waitForTimestamp). */
                const int64_t quantum_ns = (rem_ns <= 150000000LL) ? 1000000LL : 2000000LL;
                if (rem_ns > quantum_ns + 500000LL) {
                    struct timespec short_ts = now;
                    short_ts.tv_nsec += (long)quantum_ns;
                    if (short_ts.tv_nsec >= 1000000000L) {
                        short_ts.tv_sec += 1;
                        short_ts.tv_nsec -= 1000000000L;
                    }
                    int rc = real_fn(cond, mutex, clock_id, &short_ts);
                    if (rc == ETIMEDOUT) {
                        return 0; /* POSIX spurious wakeup: caller re-checks predicate */
                    }
                    return rc;
                }
            }
        }
    }

    return real_fn(cond, mutex, clock_id, abstime);
}
