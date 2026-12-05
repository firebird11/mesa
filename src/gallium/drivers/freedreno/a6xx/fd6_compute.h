/*
 * Copyright © 2019 Rob Clark <robclark@freedesktop.org>
 * SPDX-License-Identifier: MIT
 *
 * Authors:
 *    Rob Clark <robclark@freedesktop.org>
 */

#ifndef FD6_COMPUTE_H_
#define FD6_COMPUTE_H_

#include "pipe/p_context.h"

struct pipe_qcom_native_arg;

struct fd6_compute_state {
   void *hwcso;    /* ir3_shader_state */
   struct ir3_shader_variant *v;
   struct fd_ringbuffer *stateobj;

   /* Native Qualcomm CL kernel (PIPE_SHADER_IR_NATIVE, see p_qcom_native.h):
    * v is built from the raw ISA at create time and owned here.
    */
   bool native;
   struct ir3_shader *native_shader;
   uint32_t wgsize_regid, wgoffset_regid;
   uint32_t num_args;
   struct pipe_qcom_native_arg *args;
   uint32_t arg_dwords;      /* const dwords covered by the arg slots, from c20 */
   uint32_t *arg_init;       /* initial arg slot dwords: literals sharing their vec4s */
   uint32_t num_images;      /* t#0.. / s#0.. */
   void *default_sampler;    /* for images read without an app sampler */
   uint32_t num_uavs;        /* non-bindless UAV slots 0.. = shader images 0.. */
};

template <chip CHIP>
void fd6_compute_init(struct pipe_context *pctx);

#endif /* FD6_COMPUTE_H_ */
