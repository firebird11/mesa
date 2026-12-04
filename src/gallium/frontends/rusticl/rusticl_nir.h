/*
 * Copyright 2022 Red Hat.
 *
 * SPDX-License-Identifier: MIT
 */

#include "nir.h"

struct rusticl_lower_state {
    size_t base_global_invoc_id_loc;
    size_t base_workgroup_id_loc;
    size_t const_buf_loc;
    size_t global_size_loc;
    size_t printf_buf_loc;
    size_t format_arr_loc;
    size_t order_arr_loc;
    size_t work_dim_loc;
    size_t num_workgroups_loc;
};

bool rusticl_lower_intrinsics(nir_shader *nir, struct rusticl_lower_state *state);
bool rusticl_lower_inputs(nir_shader *nir);
bool rusticl_insert_libclc_config(nir_shader *nir);
bool rusticl_lower_qcom_image_ops(nir_shader *nir);
bool rusticl_sink_global_loads(nir_shader *nir);
bool rusticl_lower_fast_trig(nir_shader *nir);
uint32_t rusticl_lower_constant_args(nir_shader *nir, const uint32_t *locs, unsigned count, unsigned first_ubo, unsigned window);
