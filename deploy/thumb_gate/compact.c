// Offline candidate provider. Only the Weftlark writer may commit its output.
// Generated thumb_table.h contains absolute nanoradian targets at change points.
#include <stdint.h>
#include <stddef.h>
#include "thumb_table.h"

enum { LOOK = 2 };
typedef struct {
    int32_t q[22];
    int32_t sum;
    uint16_t next, cursor, stop;
    uint8_t request;
} Spin;

size_t spin_size(void) { return sizeof(Spin); }
size_t table_size(void) { return sizeof(at) + sizeof(value) + sizeof(offset); }

int spin_decide(int32_t sum, int band) {
    if (band && sum >= INNER_MIN && sum <= INNER_MAX) return 3;
    return sum >= OUTER_MIN && sum <= OUTER_MAX ? LOOK : 1;
}

// Start with a zero-initialized Spin. Provide a fresh IP sample each tick.
// At 360 ms only, pass 0 (no detection), 1 or 3 if LOOK was returned at 350.
// Use -1 for absent visual inputs. On error discard the run.
int spin_tick(Spin *s, int t, int32_t ip_urad, int band, int visual, int32_t *out) {
    if (!s || !out || t != s->next || t >= 1150) return -1;
    if (t == 360 && s->request == LOOK) {
        if (visual != 0 && visual != 1 && visual != 3) return -1;
    } else if (visual != -1) return -1;
    if (t == 0) s->stop = offset[1];
    if (t >= 311 && t <= 350) {
        if (ip_urad < -2000000 || ip_urad > 2000000) return -1;
        s->sum += ip_urad;
    }
    if (t == 350) s->request = spin_decide(s->sum, band);
    if (t == 360) {
        int a = s->request == LOOK ? visual : s->request;
        int block = a == 3 ? 3 : a + 1;
        s->cursor = offset[block];
        s->stop = offset[block + 1];
    }
    while (s->cursor < s->stop && at[s->cursor] / 22 == t) {
        s->q[at[s->cursor] % 22] = value[s->cursor];
        s->cursor++;
    }
    for (int i = 0; i < 22; i++) out[i] = s->q[i];
    s->next++;
    return t == 350 && s->request == LOOK;
}
