/*
 * Copyright © 2019 Rob Clark <robclark@freedesktop.org>
 * SPDX-License-Identifier: MIT
 *
 * Authors:
 *    Rob Clark <robclark@freedesktop.org>
 */

#include "drm/freedreno_ringbuffer.h"

#include "pipe/p_qcom_native.h"
#include "pipe/p_state.h"
#include "util/u_upload_mgr.h"
#include "util/ralloc.h"
#include "util/simple_mtx.h"
#include "util/u_dump.h"
#include "u_tracepoints.h"

#include "freedreno_resource.h"
#include "freedreno_tracepoints.h"

#include "fd6_barrier.h"
#include "fd6_compute.h"
#include "fd6_const.h"
#include "fd6_context.h"
#include "fd6_emit.h"
#include "fd6_image.h"
#include "fd6_pack.h"

#include <ctype.h>

#include "common/disasm.h"
#include "ir3/ir3_assembler.h"
#include "ir3/ir3_compiler.h"

/* nregs: 2 */
template <chip CHIP>
static void
cs_program_emit_local_size(struct fd_screen *screen, fd_crb &crb,
                           struct ir3_shader_variant *v, uint16_t local_size[3])
{
   /*
    * Devices that do not support double threadsize take the threadsize from
    * A6XX_SP_PS_WAVE_CNTL_THREADSIZE instead of A6XX_SP_CS_WGE_CNTL_THREADSIZE
    * which is always set to THREAD128.
    */
   enum a6xx_threadsize thrsz = v->info.double_threadsize ? THREAD128 : THREAD64;
   enum a6xx_threadsize thrsz_cs = screen->info->props
      .supports_double_threadsize ? thrsz : THREAD128;

   if (CHIP >= A7XX) {
      unsigned tile_height = (local_size[1] % 8 == 0)   ? 3
                             : (local_size[1] % 4 == 0) ? 5
                             : (local_size[1] % 2 == 0) ? 9
                                                           : 17;

      crb.add(SP_CS_WGE_CNTL(CHIP,
         .linearlocalidregid = INVALID_REG,
         .threadsize = thrsz_cs,
         .workgrouprastorderzfirsten = true,
         .wgtilewidth = 4,
         .wgtileheight = tile_height,
      ));

      crb.add(SP_CS_NDRANGE_7(CHIP,
         .localsizex = local_size[0] - 1,
         .localsizey = local_size[1] - 1,
         .localsizez = local_size[2] - 1,
      ));
   }
}

/* nregs: 9 */
template <chip CHIP>
static void
cs_program_emit(struct fd_screen *screen, fd_crb &crb, struct ir3_shader_variant *v,
                uint32_t wg_size_regid = INVALID_REG,
                uint32_t wg_offset_regid = INVALID_REG)
   assert_dt
{
   crb.add(SP_UPDATE_CNTL(CHIP,
      .vs_state = true, .hs_state = true,
      .ds_state = true, .gs_state = true,
      .fs_state = true, .cs_state = true,
      .cs_uav = true, .gfx_uav = true,
   ));

   crb.add(SP_CS_CONST_CONFIG(CHIP,
      .constlen = v->constlen,
      .enabled = true,
   ));

   crb.add(A6XX_SP_CS_CONFIG(
      .bindless_tex = v->bindless_tex,
      .bindless_samp = v->bindless_samp,
      .bindless_uav = v->bindless_ibo,
      .bindless_ubo = v->bindless_ubo,
      .enabled = true,
      .ntex = v->num_samp,
      .nsamp = v->num_samp,
      .nuav = ir3_shader_num_uavs(v),
   ));

   uint32_t local_invocation_id = v->cs.local_invocation_id;
   uint32_t work_group_id = v->cs.work_group_id;

   /*
    * Devices that do not support double threadsize take the threadsize from
    * A6XX_SP_PS_WAVE_CNTL_THREADSIZE instead of A6XX_SP_CS_WGE_CNTL_THREADSIZE
    * which is always set to THREAD128.
    */
   enum a6xx_threadsize thrsz = v->info.double_threadsize ? THREAD128 : THREAD64;
   enum a6xx_threadsize thrsz_cs = screen->info->props
      .supports_double_threadsize ? thrsz : THREAD128;

   if (CHIP == A6XX) {
      crb.add(SP_CS_CONST_CONFIG_0(CHIP,
         .wgidconstid = work_group_id,
         .wgsizeconstid = wg_size_regid,
         .wgoffsetconstid = wg_offset_regid,
         .localidregid = local_invocation_id,
      ));
      crb.add(SP_CS_WGE_CNTL(CHIP,
         .linearlocalidregid = INVALID_REG,
         .threadsize = thrsz_cs,
      ));

      if (!screen->info->props.supports_double_threadsize) {
         crb.add(SP_PS_WAVE_CNTL(CHIP, .threadsize = thrsz));
      }

      if (screen->info->props.has_lpac) {
         crb.add(A6XX_SP_CS_WIE_CNTL_0(
            .wgidconstid = work_group_id,
            .wgsizeconstid = wg_size_regid,
            .wgoffsetconstid = wg_offset_regid,
            .localidregid = local_invocation_id,
         ));
         crb.add(SP_CS_WIE_CNTL_1(CHIP,
            .linearlocalidregid = INVALID_REG,
            .threadsize = thrsz,
         ));
      }
   } else {
      crb.add(SP_PS_WAVE_CNTL(CHIP, .threadsize = THREAD64));
      crb.add(A6XX_SP_CS_WIE_CNTL_0(
         .wgidconstid = work_group_id,
         .wgsizeconstid = wg_size_regid,
         .wgoffsetconstid = wg_offset_regid,
         .localidregid = local_invocation_id,
      ));
      crb.add(SP_CS_WIE_CNTL_1(CHIP,
         .linearlocalidregid = INVALID_REG,
         .threadsize = thrsz_cs,
         .workitemrastorder =
            v->cs.force_linear_dispatch ? WORKITEMRASTORDER_LINEAR
                                          : WORKITEMRASTORDER_TILED,
      ));
      crb.add(SP_CS_HYSTERESIS(CHIP, 0)); // Sometimes is 0x08000000
   }

   if (!v->local_size_variable)
      cs_program_emit_local_size<CHIP>(screen, crb, v, v->local_size);
}

/*
 * Native Qualcomm CL kernels (see p_qcom_native.h)
 */

#define QCOM_NATIVE_ARG_BASE 80 /* c20.x, in dwords */

/* Const dwords an arg occupies: pointers and by-value struct copies (passed as
 * a pointer) take 2, scalars and vectors their size. The Qualcomm compiler packs
 * small scalars into consecutive dwords (int args at c20.y, c20.z, ..).
 */
static uint32_t
qcom_native_arg_dwords(const struct pipe_qcom_native_arg *a)
{
   if (a->kind != PIPE_QCOM_NATIVE_ARG_SCALAR)
      return 2;
   return DIV_ROUND_UP(a->size, 4);
}

/* End of the arg slots, in dwords from c20.x, rounded up to whole vec4s. */
static uint32_t
qcom_native_args_end(const struct pipe_qcom_native_cs *n)
{
   uint32_t end = 0;
   for (unsigned i = 0; i < n->num_args; i++)
      end = MAX2(end, n->args[i].const_dword - QCOM_NATIVE_ARG_BASE +
                         qcom_native_arg_dwords(&n->args[i]));
   return align(end, 4);
}

/* Register footprint of raw ISA: highest rN / hrN it names (r48+ are the
 * preloaded sysval registers, not part of the footprint).
 */
static void
qcom_native_footprint(struct fd_screen *screen, const uint64_t *isa, uint32_t instrs,
                      int *max_full, int *max_half)
{
   char *txt = NULL;
   size_t len = 0;
   FILE *f = open_memstream(&txt, &len);

   *max_full = *max_half = -1;
   if (!f)
      return;
   disasm_a3xx((const uint32_t *)isa, instrs * 2, 0, f, screen->gpu_id);
   fclose(f);

   for (const char *p = txt; p && *p; p++) {
      if (*p != 'r' || (p > txt && isalnum((unsigned char)p[-1]) && p[-1] != 'h'))
         continue;
      bool half = p > txt && p[-1] == 'h';
      if (half && p > txt + 1 && isalnum((unsigned char)p[-2]))
         continue;
      char *end;
      long n = strtol(p + 1, &end, 10);
      if (end == p + 1 || *end != '.' || n >= 48)
         continue;
      if (half)
         *max_half = MAX2(*max_half, (int)n);
      else
         *max_full = MAX2(*max_full, (int)n);
   }
   free(txt);
}

/* Everything in pipe_qcom_native_cs comes from an app-supplied program
 * binary: reject what would index past the const file, the kernel input or
 * the image/sampler tables, or overflow the register fields it lands in.
 */
static bool
qcom_native_cs_valid(const struct ir3_compiler *compiler,
                     const struct pipe_qcom_native_cs *n)
{
   const uint64_t max_dwords = compiler->max_const_compute * 4;

   if (!n->isa || !n->isa_instrs || n->isa_instrs > (1u << 20))
      return false;
   if (n->wgid_regid > 0xff || n->wgsize_regid > 0xff ||
       n->wgoffset_regid > 0xff || n->localid_regid > 0xff)
      return false;
   if (n->num_images > 16 || n->num_uavs > PIPE_MAX_SHADER_IMAGES)
      return false;
   /* SP_CS_CNTL_0: 6-bit register footprints, 7-bit branch stack */
   if (n->full_regs > 64 || n->half_regs > 64 || n->branchstack > 127)
      return false;
   if ((n->num_lits && !n->lits) || (n->num_args && !n->args))
      return false;

   for (unsigned i = 0; i < n->num_lits; i++) {
      if (n->lits[i].const_dword >= max_dwords)
         return false;
   }
   for (unsigned i = 0; i < n->num_args; i++) {
      const struct pipe_qcom_native_arg *a = &n->args[i];
      if (a->kind > PIPE_QCOM_NATIVE_ARG_STRUCT ||
          a->const_dword < QCOM_NATIVE_ARG_BASE ||
          (uint64_t)a->const_dword + qcom_native_arg_dwords(a) > max_dwords ||
          (uint64_t)a->input_offset + a->size > n->input_size)
         return false;
   }
   return true;
}

template <chip CHIP>
static void *
fd6_native_compute_state_create(struct pipe_context *pctx,
                                const struct pipe_qcom_native_cs *n)
{
   struct fd_context *ctx = fd_context(pctx);
   struct fd_screen *screen = ctx->screen;
   struct ir3_compiler *compiler = (struct ir3_compiler *)screen->compiler;

   if (!qcom_native_cs_valid(compiler, n)) {
      mesa_loge("rejecting malformed native Qualcomm kernel");
      return NULL;
   }

   /* Const slots: literals from the binary, zeroed arg slots (so constlen
    * covers them); the assembler turns these into immediates.
    */
   uint32_t max_dword = QCOM_NATIVE_ARG_BASE + qcom_native_args_end(n);
   for (unsigned i = 0; i < n->num_lits; i++)
      max_dword = MAX2(max_dword, n->lits[i].const_dword + 1);
   uint32_t vec4s = DIV_ROUND_UP(max_dword, 4);
   uint32_t *cvals = (uint32_t *)calloc(vec4s * 4, 4);
   bool *used = (bool *)calloc(vec4s, sizeof(bool));
   for (unsigned i = 0; i < n->num_lits; i++) {
      cvals[n->lits[i].const_dword] = n->lits[i].value;
      used[n->lits[i].const_dword / 4] = true;
   }
   for (unsigned i = 0; i < n->num_args; i++) {
      for (unsigned d = 0; d < qcom_native_arg_dwords(&n->args[i]); d++)
         used[(n->args[i].const_dword + d) / 4] = true;
   }

   char *hdr = NULL;
   size_t hdr_len = 0;
   FILE *hf = open_memstream(&hdr, &hdr_len);
   fprintf(hf, "@localsize 1, 1, 1\n@invocationid(r%u.%c)\n@branchstack 16\n",
           n->localid_regid >> 2, "xyzw"[n->localid_regid & 3]);
   for (unsigned c = 0; c < vec4s; c++) {
      if (used[c])
         fprintf(hf, "@const(c%u.x) 0x%08x, 0x%08x, 0x%08x, 0x%08x\n", c,
                 cvals[c * 4], cvals[c * 4 + 1], cvals[c * 4 + 2], cvals[c * 4 + 3]);
   }
   fprintf(hf, "end\nnop\n");
   fclose(hf);
   free(cvals);
   free(used);

   FILE *in = fmemopen(hdr, hdr_len, "r");
   struct ir3_kernel_info kinfo = {};
   struct ir3_shader *shader = in ? ir3_parse_asm(compiler, &kinfo, in) : NULL;
   if (in)
      fclose(in);
   free(hdr);
   if (!shader)
      return NULL;

   struct ir3_shader_variant *v = shader->variants;

   /* OpenCL kernels: CL isam mode (out-of-bounds isam returns 0, as the vendor
    * driver programs it), not the GL mode of the assembler's compute type. */
   shader->type = MESA_SHADER_KERNEL;
   v->type = MESA_SHADER_KERNEL;

   /* Swap in the native code. */
   unsigned align_bytes = compiler->instr_align * 8;
   unsigned isa_bytes = n->isa_instrs * 8;
   unsigned sz = align(isa_bytes + 4 * 8, align_bytes);
   void *bin = rzalloc_size(v, sz); /* zero = nop */
   memcpy(bin, n->isa, isa_bytes);
   v->bin = (uint32_t *)bin;
   v->info.size = sz;
   v->info.instrs_count = n->isa_instrs;
   v->instrlen = sz / align_bytes;

   if (n->full_regs) {
      /* the vendor's own footprint and branch stack, as its driver programs them */
      v->info.max_reg = n->full_regs - 1;
      v->info.max_half_reg = (int)n->half_regs - 1;
      v->branchstack = n->branchstack;
   } else {
      int max_full, max_half;
      qcom_native_footprint(screen, n->isa, n->isa_instrs, &max_full, &max_half);
      /* +2 covers (rptN)/(r) register runs the text scan does not expand */
      v->info.max_reg = MIN2(max_full + 3, 47);
      v->info.max_half_reg = MIN2(max_half + 3, 47);
   }
   /* wave size like the vendor driver (captured: 128 up to 12 regs, 64 from 18 on),
    * which is ir3's non-fp16 rule: max waves stay >= 4 * wave granularity */
   v->info.double_threadsize = (v->info.max_reg + 1) * 2 <= compiler->reg_size_vec4 / 4 &&
                               ir3_shader_branchstack_hw(v) <= compiler->max_branchstack;
   v->mergedregs = false;
   v->local_size_variable = true;
   v->cs.local_invocation_id = n->localid_regid;
   v->cs.work_group_id = n->wgid_regid;
   v->num_samp = n->num_images;
   v->num_uavs = n->num_uavs;

   v->bo = fd_bo_new(screen->dev, sz, FD_BO_NOMAP, "qcom-native-cs");
   fd_bo_upload(v->bo, v->bin, 0, sz);
   fd_bo_mark_for_dump(v->bo);

   struct fd6_compute_state *cp =
      (struct fd6_compute_state *)calloc(1, sizeof(*cp));
   cp->native = true;
   cp->native_shader = shader;
   cp->v = v;
   cp->wgsize_regid = n->wgsize_regid;
   cp->wgoffset_regid = n->wgoffset_regid;
   cp->num_args = n->num_args;
   cp->args = (struct pipe_qcom_native_arg *)
      malloc(n->num_args * sizeof(*cp->args));
   memcpy(cp->args, n->args, n->num_args * sizeof(*cp->args));
   cp->arg_dwords = qcom_native_args_end(n);
   /* literals sharing a vec4 with the last args: the arg upload rewrites them */
   cp->arg_init = (uint32_t *)calloc(MAX2(cp->arg_dwords, 1), 4);
   for (unsigned i = 0; i < n->num_lits; i++) {
      uint32_t d = n->lits[i].const_dword;
      if (d >= QCOM_NATIVE_ARG_BASE && d < QCOM_NATIVE_ARG_BASE + cp->arg_dwords)
         cp->arg_init[d - QCOM_NATIVE_ARG_BASE] = n->lits[i].value;
   }
   cp->num_images = n->num_images;
   cp->num_uavs = n->num_uavs;
   if (n->num_images) {
      /* image reads without a sampler, with the vendor driver's sampler
       * (captured: nearest, unnormalized; clamp to edge for ArcSoft night
       * mode's SharpSum, clamp to border (0) for ArcSoft body slimming)
       * shortcut: picked by "kernel writes images", the only difference found
       * between the two (not the binary header, image format, type field or
       * mem flags); capture more native image kernels if one mismatches.
       */
      struct pipe_sampler_state ss = {};
      ss.wrap_s = ss.wrap_t = ss.wrap_r = n->num_uavs ? PIPE_TEX_WRAP_CLAMP_TO_BORDER
                                                      : PIPE_TEX_WRAP_CLAMP_TO_EDGE;
      ss.min_img_filter = ss.mag_img_filter = PIPE_TEX_FILTER_NEAREST;
      ss.min_mip_filter = PIPE_TEX_MIPFILTER_NONE;
      ss.unnormalized_coords = true;
      cp->default_sampler = pctx->create_sampler_state(pctx, &ss);
   }

   cp->stateobj = fd_ringbuffer_new_shareable_object(ctx->pipe, 0x1000);
   fd_cs cs(cp->stateobj);
   with_crb (cs, 9)
      cs_program_emit<CHIP>(screen, crb, v, cp->wgsize_regid, cp->wgoffset_regid);
   fd6_emit_shader<CHIP>(screen, cs, v);

   return cp;
}

/* Copy the frontend's kernel input into the Qualcomm arg slots. */
template <chip CHIP>
static void
fd6_emit_native_args(struct fd_context *ctx, fd_cs &cs, struct fd6_compute_state *cp)
{
   struct pipe_constant_buffer *cb = &ctx->constbuf[MESA_SHADER_COMPUTE].cb[0];
   const uint8_t *in = (const uint8_t *)cb->user_buffer;

   if (!in && cb->buffer)
      in = (const uint8_t *)fd_bo_map(fd_resource(cb->buffer)->bo) + cb->buffer_offset;
   if (!cp->arg_dwords)
      return;

   uint32_t *dw = (uint32_t *)malloc(cp->arg_dwords * 4);
   memcpy(dw, cp->arg_init, cp->arg_dwords * 4);
   for (unsigned i = 0; in && i < cp->num_args; i++) {
      const struct pipe_qcom_native_arg *a = &cp->args[i];
      uint32_t *dst = &dw[a->const_dword - QCOM_NATIVE_ARG_BASE];

      if (a->kind == PIPE_QCOM_NATIVE_ARG_STRUCT) {
         struct pipe_resource *res = NULL;
         unsigned off = 0;
         u_upload_data_ref(ctx->base.stream_uploader, 0, a->size, 64,
                           in + a->input_offset, &off, &res);
         if (!res)
            continue;
         struct fd_bo *bo = fd_resource(res)->bo;
         uint64_t iova = fd_bo_get_iova(bo) + off;
         cs.attach_bo(bo);
         memcpy(dst, &iova, 8);
         pipe_resource_reference(&res, NULL);
      } else {
         memcpy(dst, in + a->input_offset, MIN2(a->size, 4 * qcom_native_arg_dwords(a)));
      }
   }
   fd6_emit_const_user(cs, cp->v, QCOM_NATIVE_ARG_BASE, cp->arg_dwords, dw);
   free(dw);
}

template <chip CHIP>
static void
fd6_launch_grid(struct fd_context *ctx, const struct pipe_grid_info *info) in_dt
{
   struct fd6_compute_state *cp = (struct fd6_compute_state *)ctx->compute;

   if (unlikely(!cp->v)) {
      struct fd_screen *screen = ctx->screen;
      static simple_mtx_t lock = SIMPLE_MTX_INITIALIZER;

      simple_mtx_lock(&lock);
      /* check again under lock: */
      if (!cp->v) {
         struct ir3_shader_state *hwcso = (struct ir3_shader_state *)cp->hwcso;
         struct ir3_shader_key key = {};

         struct ir3_shader_variant *v =
            ir3_shader_variant(ir3_get_shader(hwcso), key, false, &ctx->debug);
         if (v) {
            cp->stateobj = fd_ringbuffer_new_shareable_object(ctx->pipe, 0x1000);
            fd_cs cs(cp->stateobj);
            with_crb (cs, 9)
               cs_program_emit<CHIP>(screen, crb, v);
            fd6_emit_shader<CHIP>(screen, cs, v);

            cp->v = v;

            if (!v->pvtmem_per_wave)
               perf_debug_ctx(ctx, "falling back to per-fiber pvtmem layout");
         }
      }

      simple_mtx_unlock(&lock);
   }

   /* Qualcomm kernels take no sampler args: their image reads always use
    * the driver's implicit sampler (s#i next to t#i).
    */
   if (cp->native && cp->num_images) {
      void *samplers[16];
      for (unsigned i = 0; i < MIN2(cp->num_images, 16); i++)
         samplers[i] = cp->default_sampler;
      ctx->base.bind_sampler_states(&ctx->base, MESA_SHADER_COMPUTE, 0,
                                    MIN2(cp->num_images, 16), samplers);
   }

   fd_cs cs(ctx->batch->draw);

   /* global buffers are only reached by address: attach them so the submit
    * knows about them (residency, cache maintenance of imported buffers)
    */
   util_dynarray_foreach (&ctx->global_bindings, struct pipe_resource *, res) {
      if (*res)
         cs.attach_bo(fd_resource(*res)->bo);
   }

   fd6_set_render_mode<CHIP>(cs, {RM6_COMPUTE});

   trace_start_compute(&ctx->batch->trace, cs, !!info->indirect, info->work_dim,
                       info->block[0], info->block[1], info->block[2],
                       info->grid[0],  info->grid[1],  info->grid[2],
                       cp->v->shader_id);

   fd6_barrier_flush<CHIP>(cs, ctx->batch);

   bool emit_instrlen_workaround =
      cp->v->instrlen > ctx->screen->info->props.instr_cache_size;

   /* There appears to be a HW bug where in some rare circumstances it appears
    * to accidentally use the FS instrlen instead of the CS instrlen, which
    * affects all known gens. Based on various experiments it appears that the
    * issue is that when prefetching a branch destination and there is a cache
    * miss, when fetching from memory the HW bounds-checks the fetch against
    * SP_CS_INSTR_SIZE, except when one of the two register contexts is active
    * it accidentally fetches SP_PS_INSTR_SIZE from the other (inactive)
    * context. To workaround it we set the FS instrlen here and do a dummy
    * event to roll the context (because it fetches SP_PS_INSTR_SIZE from the
    * "wrong" context). Because the bug seems to involve cache misses, we
    * don't emit this if the entire CS program fits in cache, which will
    * hopefully be the majority of cases.
    *
    * See https://gitlab.freedesktop.org/mesa/mesa/-/merge_requests/19023
    */
   if (emit_instrlen_workaround) {
      fd_pkt4(cs, 1)
         .add(A6XX_SP_PS_INSTR_SIZE(cp->v->instrlen));
      fd6_event_write<CHIP>(ctx, cs, FD_LABEL);
   }

   if (ctx->gen_dirty)
      fd6_emit_cs_state<CHIP>(ctx, cs, cp);

   if (cp->native) {
      fd6_emit_native_args<CHIP>(ctx, cs, cp);
      if (cp->num_uavs)
         fd6_emit_native_uavs<CHIP>(ctx, cs, cp->num_uavs);
   } else {
      if (ctx->gen_dirty & BIT(FD6_GROUP_CONST))
         fd6_emit_cs_user_consts<CHIP>(ctx, cs, cp->v);

      if (cp->v->need_driver_params)
         fd6_emit_cs_driver_params<CHIP>(ctx, cs, cp->v, info);
   }

   const unsigned *local_size =
      info->block; // v->shader->nir->info->workgroup_size;
   const unsigned *num_groups = info->grid;
   /* for some reason, mesa/st doesn't set info->work_dim, so just assume 3: */
   const unsigned work_dim = info->work_dim ? info->work_dim : 3;

   with_crb (cs, 15) {
      uint32_t shared_size =
         MAX2(((int)(cp->v->cs.req_local_mem + info->variable_shared_mem) - 1) / 1024, 1);
      enum a6xx_const_ram_mode mode =
         cp->v->constlen > 256 ? CONSTLEN_512 :
         (cp->v->constlen > 192 ? CONSTLEN_256 :
         (cp->v->constlen > 128 ? CONSTLEN_192 : CONSTLEN_128));
      crb.add(A6XX_SP_CS_CNTL_1(
         .shared_size = shared_size,
         .constantrammode = mode,
      ));

      if (CHIP == A6XX && ctx->screen->info->props.has_lpac) {
         crb.add(HLSQ_CS_CTRL_REG1(CHIP,
            .shared_size = shared_size,
            .constantrammode = mode,
         ));
      }

      if (cp->v->local_size_variable) {
         uint16_t wg[] = {local_size[0], local_size[1], local_size[2]};
         cs_program_emit_local_size<CHIP>(ctx->screen, crb, cp->v, wg);
      }

      crb.add(SP_CS_NDRANGE_0(CHIP,
         .kerneldim = work_dim,
         .localsizex = local_size[0] - 1,
         .localsizey = local_size[1] - 1,
         .localsizez = local_size[2] - 1,
      ));
      crb.add(SP_CS_NDRANGE_1(CHIP,
         .globalsize_x = local_size[0] * num_groups[0],
      ));
      crb.add(SP_CS_NDRANGE_2(CHIP, .globaloff_x = cp->native ? info->global_offset[0] : 0));
      crb.add(SP_CS_NDRANGE_3(CHIP,
         .globalsize_y = local_size[1] * num_groups[1],
      ));
      crb.add(SP_CS_NDRANGE_4(CHIP, .globaloff_y = cp->native ? info->global_offset[1] : 0));
      crb.add(SP_CS_NDRANGE_5(CHIP,
         .globalsize_z = local_size[2] * num_groups[2],
      ));
      crb.add(SP_CS_NDRANGE_6(CHIP, .globaloff_z = cp->native ? info->global_offset[2] : 0));

      crb.add(SP_CS_KERNEL_GROUP_X(CHIP, num_groups[0]));
      crb.add(SP_CS_KERNEL_GROUP_Y(CHIP, num_groups[1]));
      crb.add(SP_CS_KERNEL_GROUP_Z(CHIP, num_groups[2]));
   }

   if (info->indirect) {
      struct fd_resource *rsc = fd_resource(info->indirect);

      fd_pkt7(cs, CP_EXEC_CS_INDIRECT, 4)
         .add(A4XX_CP_EXEC_CS_INDIRECT_0())
         .add(A5XX_CP_EXEC_CS_INDIRECT_ADDR(rsc->bo, info->indirect_offset))
         .add(A5XX_CP_EXEC_CS_INDIRECT_3(
            .localsizex = local_size[0] - 1,
            .localsizey = local_size[1] - 1,
            .localsizez = local_size[2] - 1,
         ));
   } else {
      fd_pkt7(cs, CP_EXEC_CS, 4)
         .add(CP_EXEC_CS_0())
         .add(CP_EXEC_CS_1(info->grid[0]))
         .add(CP_EXEC_CS_2(info->grid[1]))
         .add(CP_EXEC_CS_3(info->grid[2]));
   }

   trace_end_compute(&ctx->batch->trace, cs);

   fd_context_all_clean(ctx);
}

template <chip CHIP>
static void *
fd6_compute_state_create(struct pipe_context *pctx,
                         const struct pipe_compute_state *cso)
{
   if (cso->ir_type == PIPE_SHADER_IR_NATIVE_QCOM) {
      const struct pipe_qcom_native_cs *n =
         (const struct pipe_qcom_native_cs *)cso->prog;
      if (!n || n->magic != PIPE_QCOM_NATIVE_MAGIC)
         return NULL;
      return fd6_native_compute_state_create<CHIP>(pctx, n);
   }

   struct fd6_compute_state *hwcso =
         (struct fd6_compute_state *)calloc(1, sizeof(*hwcso));
   hwcso->hwcso = ir3_shader_compute_state_create(pctx, cso);
   return hwcso;
}

static void
fd6_compute_state_delete(struct pipe_context *pctx, void *_hwcso)
{
   struct fd6_compute_state *hwcso = (struct fd6_compute_state *)_hwcso;
   if (!hwcso)
      return;
   if (hwcso->native) {
      if (hwcso->default_sampler)
         pctx->delete_sampler_state(pctx, hwcso->default_sampler);
      free(hwcso->arg_init);
      fd_bo_del(hwcso->v->bo);
      ralloc_free(hwcso->native_shader);
      free(hwcso->args);
   } else {
      ir3_shader_state_delete(pctx, hwcso->hwcso);
   }
   if (hwcso->stateobj)
      fd_ringbuffer_del(hwcso->stateobj);
   free(hwcso);
}

static struct ir3_shader_key null_key; /* static is implicitly zeroed */

static void
fd6_get_compute_state_info(struct pipe_context *pctx, void *cso, struct pipe_compute_state_object_info *cinfo)
{
   struct fd6_compute_state *cs = (struct fd6_compute_state *)cso;
   if (!cs) {
      /* failed create (e.g. a rejected native kernel): nothing can launch */
      memset(cinfo, 0, sizeof(*cinfo));
      return;
   }
   struct ir3_shader_variant *v = cs->native ? cs->v :
      ir3_shader_variant(ir3_get_shader((struct ir3_shader_state *)cs->hwcso),
                         null_key, false, &pctx->debug);
   const struct fd_dev_info *info = fd_context(pctx)->screen->info;
   uint32_t threadsize_base = info->threadsize_base;

   cinfo->max_threads = threadsize_base * info->max_waves;
   cinfo->simd_sizes = threadsize_base;
   cinfo->preferred_simd_size = threadsize_base;

   if (info->props.supports_double_threadsize && v->info.double_threadsize) {
      cinfo->max_threads *= 2;
      cinfo->simd_sizes *= 2;
      cinfo->preferred_simd_size *= 2;
   }

   unsigned reg_file_size_vec4 = info->props.reg_size_vec4 * threadsize_base * info->wave_granularity;
   unsigned vec4_regs_per_thread = MAX2(v->info.max_reg + 1, 1);

   /* Native Qualcomm kernels were compiled for the vendor driver's limits: it
    * reports the wave limit (1024 on A640) whatever their register footprint
    * (ArcSoft body slimming launches 16x4x16 groups of 26-register kernels).
    */
   if (!cs->native)
      cinfo->max_threads = MIN2(cinfo->max_threads, reg_file_size_vec4 / vec4_regs_per_thread);

   cinfo->private_memory = v->pvtmem_size;
}

template <chip CHIP>
void
fd6_compute_init(struct pipe_context *pctx)
   disable_thread_safety_analysis
{
   struct fd_context *ctx = fd_context(pctx);

   ctx->launch_grid = fd6_launch_grid<CHIP>;
   pctx->create_compute_state = fd6_compute_state_create<CHIP>;
   pctx->delete_compute_state = fd6_compute_state_delete;
   pctx->get_compute_state_info = fd6_get_compute_state_info;
}
FD_GENX(fd6_compute_init);
