// Offline accelerator only. Same 1 kHz encoder/servo as thumb_timing_servo.
// Python executes startup calibration and independently replays the selected policy.
#include <mujoco/mujoco.h>
#include <algorithm>
#include <cmath>

extern "C" int advance_hand(mjModel* m, mjData* d, int start, int stop, int sub,
    const double* ctrl, const double* error, const double* trim, const double* flow,
    const int* groups, int pen, int pivot, double* states) {
  if (mj_version() != mjVERSION_HEADER || m->nq != 29 || m->nu != 22 ||
      m->nv != 28 || m->nsensordata < 1 || m->nbody != 25 || sub <= 0 ||
      start <= 20 || stop <= start || stop > 2000) {
    return -1;
  }
  for (int t = start; t < stop; ++t) {
    mju_copy3(m->opt.wind, flow + 3 * (t >= 220));
    for (int a = 0; a < 22; ++a) {
      const double q = d->qpos[a], kp = m->actuator_gainprm[a * mjNGAIN];
      const double enc = std::nearbyint((q * 1e6 + error[t * 22 + a]) / 100) * 100;
      m->actuator_biasprm[a * mjNBIAS] = -kp * (enc * 1e-6 - q) + kp * trim[a] * 1e-6;
      d->ctrl[a] = ctrl[t * 22 + a];
    }
    for (int b = 0; b < sub; ++b) {
      mj_step(m, d);
      double* row = states + 68 * (sub * t + b);
      std::copy_n(d->qpos, 29, row);
      std::copy_n(d->qvel, 28, row + 29);
      mju_copy3(row + 57, d->xipos + 3 * pivot);
      row[60] = d->sensordata[0];
      // 61..64: independently graded normal loads against the pen.
      // 65..67: all normal loads at the three pads, including other contacts.
      std::fill(row + 61, row + 68, 0.);
      for (int j = 0; j < d->ncon; ++j) {
        const mjContact& c = d->contact[j];
        if (c.efc_address < 0) continue;
        double w[6];
        mj_contactForce(m, d, j, w);
        for (int side = 0; side < 2; ++side) {
          const int g = groups[m->geom_bodyid[c.geom[side]]];
          if (g >= 0 && g <= 2) row[65 + g] += w[0];
          if (c.geom[1 - side] == pen) {
            const int digit = g < 0 ? 3 : (g == 3 ? 0 : g);
            row[61 + digit] += w[0];
          }
        }
      }
    }
  }
  for (int i = 0; i < mjNWARNING; ++i) {
    if (d->warning[i].number) return i + 1;
  }
  return 0;
}
