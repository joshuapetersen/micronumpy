# Applies his ring hand-off to the CPython GIL (Dpython). Run from cpython_source. Sandboxed tree only.
import sys

def patch(path, old, new, count=1):
    s = open(path, encoding="utf-8").read()
    n = s.count(old)
    if n != count:
        sys.exit("ANCHOR MISMATCH in %s (found %d, want %d): %r" % (path, n, count, old[:70]))
    s = s.replace(old, new)
    open(path, "w", encoding="utf-8", newline="").write(s)

H = "Include/internal/pycore_gil.h"
C = "Python/ceval_gil.c"

# 1. the ring in the GIL state
patch(H,
"""    PyCOND_T cond;
    PyMUTEX_T mutex;
""",
"""    PyCOND_T cond;
    PyMUTEX_T mutex;
    /* Dpython: his ring hand-off. A waiter takes a ticket and waits on its own ring
       slot; release serves the next ticket in FIFO order and wakes only that slot
       (no thundering herd, no starvation). A ticket abandoned by a thread that must
       exit is marked in its slot's skip, so the ring never stalls on it. */
    unsigned long ring_next;
    unsigned long ring_serving;
    struct { PyCOND_T cond; unsigned long skip; } ring[64];
""")

# 2. broadcast macro
patch(C,
"""#define COND_WAIT(cond, mut) \\
""",
"""#define COND_BROADCAST(cond) \\
    if (PyCOND_BROADCAST(&(cond))) { \\
        Py_FatalError("PyCOND_BROADCAST(" #cond ") failed"); };
#define GIL_RING_N 64
#define COND_WAIT(cond, mut) \\
""")

# 3. create / destroy the ring
patch(C,
"""    COND_INIT(gil->cond);
#ifdef FORCE_SWITCHING
    COND_INIT(gil->switch_cond);
#endif
""",
"""    COND_INIT(gil->cond);
#ifdef FORCE_SWITCHING
    COND_INIT(gil->switch_cond);
#endif
    gil->ring_next = 0;
    gil->ring_serving = 0;
    for (int i = 0; i < GIL_RING_N; i++) {
        COND_INIT(gil->ring[i].cond);
        gil->ring[i].skip = (unsigned long)-1;
    }
""")
patch(C,
"""    COND_FINI(gil->cond);
    MUTEX_FINI(gil->mutex);
""",
"""    for (int i = 0; i < GIL_RING_N; i++) {
        COND_FINI(gil->ring[i].cond);
    }
    COND_FINI(gil->cond);
    MUTEX_FINI(gil->mutex);
""")

# 4. release: serve the next ticket, skip abandoned ones, wake only that slot
patch(C,
"""        tstate->_status.holds_gil = 0;
    }
    COND_SIGNAL(gil->cond);
    MUTEX_UNLOCK(gil->mutex);
}
""",
"""        tstate->_status.holds_gil = 0;
    }
    gil->ring_serving++;
    while (gil->ring[gil->ring_serving % GIL_RING_N].skip == gil->ring_serving) {
        gil->ring_serving++;
    }
    COND_BROADCAST(gil->ring[gil->ring_serving % GIL_RING_N].cond);
    MUTEX_UNLOCK(gil->mutex);
}
""")

# 5. acquire: take a ticket, wait on own slot until it is served
patch(C,
"""    int drop_requested = 0;
    while (_Py_atomic_load_int_relaxed(&gil->locked)) {
        unsigned long saved_switchnum = gil->switch_number;

        unsigned long interval = (gil->interval >= 1 ? gil->interval : 1);
        int timed_out = 0;
        COND_TIMED_WAIT(gil->cond, gil->mutex, interval, timed_out);
""",
"""    int drop_requested = 0;
    unsigned long my_ticket = gil->ring_next++;
    PyCOND_T *my_cond = &gil->ring[my_ticket % GIL_RING_N].cond;
    while (_Py_atomic_load_int_relaxed(&gil->locked) || gil->ring_serving != my_ticket) {
        unsigned long saved_switchnum = gil->switch_number;

        unsigned long interval = (gil->interval >= 1 ? gil->interval : 1);
        int timed_out = 0;
        COND_TIMED_WAIT(*my_cond, gil->mutex, interval, timed_out);
""")

# 6. a waiter that must exit abandons its ticket before hanging, so the ring never stalls
patch(C,
"""            if (_PyThreadState_MustExit(tstate)) {
                MUTEX_UNLOCK(gil->mutex);
                // gh-96387""",
"""            if (_PyThreadState_MustExit(tstate)) {
                gil->ring[my_ticket % GIL_RING_N].skip = my_ticket;
                if (gil->ring_serving == my_ticket &&
                    !_Py_atomic_load_int_relaxed(&gil->locked)) {
                    gil->ring_serving++;
                    while (gil->ring[gil->ring_serving % GIL_RING_N].skip == gil->ring_serving) {
                        gil->ring_serving++;
                    }
                    COND_BROADCAST(gil->ring[gil->ring_serving % GIL_RING_N].cond);
                }
                MUTEX_UNLOCK(gil->mutex);
                // gh-96387""")

print("ring GIL patch applied (6 edits)")
