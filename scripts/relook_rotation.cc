// Record the same state, motor and contact arrays as fruit.play, at 1 kHz.
// Only the offline branching experiment uses this accelerator.
#include <mujoco/mujoco.h>
#include <algorithm>

extern "C" int rotate(mjModel* model, mjData* data, int start, int stop,
                      const double* command, int skin, const int* group,
                      double* output) {
  if (mj_version() != mjVERSION_HEADER || model->nu != 22 || model->nq != 29 ||
      model->nv != 28 || model->opt.cone != mjCONE_ELLIPTIC || start < 0 ||
      start >= stop || skin < 0 || skin >= model->ngeom) {
    return -1;
  }
  for (int i = start; i < stop; ++i) {
    std::copy_n(command + 22 * i, 22, data->ctrl);
    mj_step(model, data);
    double* row = output + 93 * i;
    std::copy_n(data->qpos, 29, row);
    std::copy_n(data->qvel, 28, row + 29);
    std::copy_n(data->qfrc_actuator, 22, row + 57);
    std::fill(row + 79, row + 93, 0.);
    for (int j = 0; j < data->ncon; ++j) {
      const auto& contact = data->contact[j];
      if (contact.efc_address < 0) continue;
      if (contact.geom[0] == skin || contact.geom[1] == skin) {
        const int k = group[contact.geom[0] + contact.geom[1] - skin];
        if (k < 0 || k > 5) return -2;
        row[79 + k] += 1;
        row[85 + k] += std::max(0., data->efc_force[contact.efc_address]);
        row[91] = std::max(row[91], -contact.dist);
      } else {
        row[92] = std::max(row[92], -contact.dist);
      }
    }
  }
  for (int i = 0; i < mjNWARNING; ++i) {
    if (data->warning[i].number) return i + 1;
  }
  return 0;
}
