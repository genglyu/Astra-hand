#include "wave.h"
#include <math.h>
#include <stdio.h>

int main(void) {
    int choices[WAVE_PHASES] = {0};
    unsigned phase = 0;
    for (unsigned tick = 0; tick < WAVE_TICKS; ++tick) {
        if (phase < WAVE_PHASES && tick == wave_gate_ticks[phase]) {
            float h[WAVE_HISTORY * WAVE_COLUMNS];
            int expected;
            for (unsigned k = 0; k < WAVE_HISTORY * WAVE_COLUMNS; ++k)
                if (scanf("%f", &h[k]) != 1) return 1;
            if (scanf("%d", &expected) != 1) return 1;
            choices[phase] = wave_select(phase, h);
            if (choices[phase] != expected || expected < 0) return 2;
            printf("%u ms, action %d\n", 2*tick, choices[phase]);
            ++phase;
        }
        double u[WAVE_JOINTS];
        if (wave_target(tick, choices, u)) return 3;
        for (unsigned j=0; j<WAVE_JOINTS; ++j)
            if (!isfinite(u[j])) return 4;
    }
    printf("Checked %d command vectors.\n", WAVE_TICKS);
    return 0;
}
