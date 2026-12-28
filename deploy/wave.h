/* Charge simulation policy, no hardware transport. C99, no heap or runtime ML dependencies. */
#ifndef WAVE_CHARGE_H
#define WAVE_CHARGE_H
#include <stddef.h>
#define WAVE_PHASES 4
#define WAVE_ACTIONS 10
#define WAVE_HISTORY 8
#define WAVE_COLUMNS 6
#define WAVE_JOINTS 22
#define WAVE_TICKS 1293
extern const unsigned wave_gate_ticks[WAVE_PHASES];
extern const unsigned wave_columns[WAVE_COLUMNS];
extern const unsigned wave_lag_ticks[WAVE_HISTORY];
/* Eight rows in descending lag order. Columns are joint angles in radians,
 * indexed by wave_columns. Returns the action index (0..9) or -1 on error. */
int wave_select(unsigned phase, const float history[WAVE_HISTORY * WAVE_COLUMNS]);
/* Returns 0 on success or -1 on invalid input. Call once per 2 ms tick,
 * after wave_select if at a decision. Initialize choices to zero. */
int wave_target(unsigned tick, const int choices[WAVE_PHASES], double out[WAVE_JOINTS]);
size_t wave_model_bytes(void);
size_t wave_table_bytes(void);
#endif
