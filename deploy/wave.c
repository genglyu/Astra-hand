#include "wave.h"
#include <math.h>
#include "weights.inc"

static const float *dense(const float *weights, unsigned nin, unsigned nout,
                          const float *in, float *out, int relu) {
    for (unsigned j=0; j<nout; ++j) out[j] = 0.f;
    for (unsigned i=0; i<nin; ++i)
        for (unsigned j=0; j<nout; ++j)
            out[j] += in[i] * *weights++;
    for (unsigned j=0; j<nout; ++j) {
        out[j] += *weights++;
        if (relu && out[j] < 0.f) out[j] = 0.f;
    }
    return weights;
}

int wave_select(unsigned phase, const float history[WAVE_HISTORY * WAVE_COLUMNS]) {
    if (phase >= WAVE_PHASES || !history) return -1;
    const float *w = wave_net + phase * (sizeof wave_net / sizeof(float) / WAVE_PHASES);
    float x[48], h[32], z[16], score[WAVE_ACTIONS];
    for (unsigned i=0; i<48; ++i) {
        if (!isfinite(history[i])) return -1;
        float value = (history[i] - w[i]) * w[48+i];
        x[i] = value < -5.f ? -5.f : (value > 5.f ? 5.f : value);
    }
    w = dense(w+96, 48, 32, x, h, 1);
    w = dense(w, 32, 16, h, z, 1);
    dense(w, 16, WAVE_ACTIONS, z, score, 0);
    int pick = 0;
    for (int j=1; j<WAVE_ACTIONS; ++j)
        if (score[j] > score[pick]) pick = j;
    return pick;
}

int wave_target(unsigned tick, const int choices[WAVE_PHASES], double out[WAVE_JOINTS]) {
    if (tick >= WAVE_TICKS || !out || !choices) return -1;
    for (unsigned j=0; j<WAVE_JOINTS; ++j) out[j] = wave_posture[j];
    for (unsigned j=0; j<WAVE_COLUMNS; ++j)
        out[wave_columns[j]] = wave_base[tick*WAVE_COLUMNS+j];
    for (unsigned k=0; k<WAVE_PHASES; ++k) {
        if (tick < wave_gate_ticks[k] || tick >= wave_gate_ticks[k] + wave_length[k]) continue;
        if (choices[k] < 0 || choices[k] >= WAVE_ACTIONS) return -1;
        const unsigned pos = wave_offset[k] + choices[k]*wave_length[k] + tick-wave_gate_ticks[k];
        for (unsigned j=0; j<WAVE_COLUMNS; ++j)
            out[wave_columns[j]] = wave_library[pos*WAVE_COLUMNS+j];
    }
    return 0;
}

size_t wave_model_bytes(void) { return sizeof wave_net; }
size_t wave_table_bytes(void) {
    return sizeof wave_base + sizeof wave_library + sizeof wave_posture +
        sizeof wave_length + sizeof wave_offset + sizeof wave_columns +
        sizeof wave_gate_ticks + sizeof wave_lag_ticks;
}
