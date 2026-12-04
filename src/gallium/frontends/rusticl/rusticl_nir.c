/*
 * Copyright 2022 Red Hat.
 *
 * SPDX-License-Identifier: MIT
 */

#include "CL/cl.h"

#include "nir.h"
#include "nir_builder.h"
#include "util/set.h"

#include "rusticl_nir.h"

static bool
rusticl_lower_intrinsics_filter(const nir_instr* instr, const void* state)
{
    return instr->type == nir_instr_type_intrinsic;
}

static nir_def*
rusticl_lower_intrinsics_instr(
    nir_builder *b,
    nir_instr *instr,
    void* _state
) {
    nir_intrinsic_instr *intrins = nir_instr_as_intrinsic(instr);
    struct rusticl_lower_state *state = _state;

    switch (intrins->intrinsic) {
    case nir_intrinsic_image_deref_format:
    case nir_intrinsic_image_deref_order: {
        int32_t offset;
        nir_deref_instr *deref;
        nir_def *val;
        nir_variable *var;

        if (intrins->intrinsic == nir_intrinsic_image_deref_format) {
            offset = CL_SNORM_INT8;
            var = nir_find_variable_with_location(b->shader, nir_var_uniform, state->format_arr_loc);
        } else {
            offset = CL_R;
            var = nir_find_variable_with_location(b->shader, nir_var_uniform, state->order_arr_loc);
        }

        val = intrins->src[0].ssa;

        /* a cast of a plain image index (rusticl_lower_qcom_image_ops): use the index */
        if (nir_def_is_deref(val) && nir_def_as_deref(val)->deref_type == nir_deref_type_cast &&
            !nir_deref_instr_parent(nir_def_as_deref(val)))
            val = nir_def_as_deref(val)->parent.ssa;

        if (nir_def_is_deref(val)) {
            nir_deref_instr *deref = nir_def_as_deref(val);
            nir_variable *var = nir_deref_instr_get_variable(deref);
            assert(var);
            val = nir_imm_intN_t(b, var->data.binding, val->bit_size);
        }

        // we put write images after read images
        if (glsl_type_is_image(var->type)) {
            val = nir_iadd_imm(b, val, b->shader->info.num_textures);
        }

        deref = nir_build_deref_var(b, var);
        deref = nir_build_deref_array(b, deref, val);
        val = nir_u2uN(b, nir_load_deref(b, deref), 32);

        // we have to fix up the value base
        val = nir_iadd_imm(b, val, -offset);

        return val;
    }
    case nir_intrinsic_load_global_invocation_id:
        if (intrins->def.bit_size == 64)
            return nir_u2u64(b, nir_load_global_invocation_id(b, 32));
        return NULL;
    case nir_intrinsic_load_base_global_invocation_id:
        return nir_load_var(b, nir_find_variable_with_location(b->shader, nir_var_uniform, state->base_global_invoc_id_loc));
    case nir_intrinsic_load_base_workgroup_id:
        return nir_load_var(b, nir_find_variable_with_location(b->shader, nir_var_uniform, state->base_workgroup_id_loc));
    case nir_intrinsic_load_global_size:
        return nir_load_var(b, nir_find_variable_with_location(b->shader, nir_var_uniform, state->global_size_loc));
    case nir_intrinsic_load_num_workgroups:
        return nir_load_var(b, nir_find_variable_with_location(b->shader, nir_var_uniform, state->num_workgroups_loc));
    case nir_intrinsic_load_constant_base_ptr:
        return nir_load_var(b, nir_find_variable_with_location(b->shader, nir_var_uniform, state->const_buf_loc));
    case nir_intrinsic_load_printf_buffer_address:
        return nir_load_var(b, nir_find_variable_with_location(b->shader, nir_var_uniform, state->printf_buf_loc));
    case nir_intrinsic_load_work_dim:
        assert(nir_find_variable_with_location(b->shader, nir_var_uniform, state->work_dim_loc));
        return nir_u2uN(b, nir_load_var(b, nir_find_variable_with_location(b->shader, nir_var_uniform, state->work_dim_loc)),
                        intrins->def.bit_size);
    default:
        return NULL;
    }
}

bool
rusticl_lower_intrinsics(nir_shader *nir, struct rusticl_lower_state* state)
{
    return nir_shader_lower_instructions(
        nir,
        rusticl_lower_intrinsics_filter,
        rusticl_lower_intrinsics_instr,
        state
    );
}

static nir_def*
rusticl_lower_input_instr(struct nir_builder *b, nir_instr *instr, void *_)
{
   nir_intrinsic_instr *intrins = nir_instr_as_intrinsic(instr);
   if (intrins->intrinsic != nir_intrinsic_load_kernel_input)
      return NULL;

   nir_def *ubo_idx = nir_imm_int(b, 0);
   nir_def *uniform_offset = intrins->src[0].ssa;

   assert(intrins->def.bit_size >= 8);
   nir_def *load_result =
      nir_load_ubo(b, intrins->num_components, intrins->def.bit_size,
                   ubo_idx, nir_iadd_imm(b, uniform_offset, nir_intrinsic_base(intrins)));

   nir_intrinsic_instr *load = nir_def_as_intrinsic(load_result);

   nir_intrinsic_set_align_mul(load, nir_intrinsic_align_mul(intrins));
   nir_intrinsic_set_align_offset(load, nir_intrinsic_align_offset(intrins));
   nir_intrinsic_set_range_base(load, nir_intrinsic_base(intrins));
   nir_intrinsic_set_range(load, nir_intrinsic_range(intrins));

   return load_result;
}

bool
rusticl_lower_inputs(nir_shader *shader)
{
   bool progress = false;

   assert(!shader->info.first_ubo_is_default_ubo);

   progress = nir_shader_lower_instructions(
      shader,
      rusticl_lower_intrinsics_filter,
      rusticl_lower_input_instr,
      NULL
   );

   nir_foreach_variable_with_modes(var, shader, nir_var_mem_ubo) {
      var->data.binding++;
      var->data.driver_location++;
   }
   shader->info.num_ubos++;

   if (shader->num_uniforms > 0) {
      const struct glsl_type *type = glsl_array_type(glsl_uint8_t_type(), shader->num_uniforms, 1);
      nir_variable *ubo = nir_variable_create(shader, nir_var_mem_ubo, type, "kernel_input");
      ubo->data.binding = 0;
      ubo->data.explicit_binding = 1;
   }

   shader->info.first_ubo_is_default_ubo = true;
   return progress;
}

static void
create_libclc_config_func_impl(nir_shader *shader, const char *name, bool value)
{
    nir_function *fma = nir_function_create(shader, name);

    fma->num_params = 1;
    fma->params = ralloc_array(fma, nir_parameter, 1);
    fma->params[0] = (struct nir_parameter) {
        .num_components = 1,
        .bit_size = shader->info.cs.ptr_size,
        .is_return = true,
        .type = glsl_uintN_t_type(shader->info.cs.ptr_size),
    };

    nir_function_impl_create(fma);
    nir_builder b = nir_builder_at(nir_before_impl(fma->impl));
    nir_def *param = nir_load_param(&b, 0);
    nir_deref_instr *deref = nir_build_deref_cast(&b, param, nir_var_function_temp, glsl_bool_type(), 0);
    nir_store_deref(&b, deref, nir_imm_bool(&b, value), 0x1);
}

bool
rusticl_insert_libclc_config(nir_shader *shader)
{
    nir_foreach_function_impl(impl, shader)
        nir_no_progress(impl);

    bool has_fma = nir_has_ffma(shader, 32);
    bool daz16 = nir_is_denorm_flush_to_zero(shader->info.float_controls_execution_mode, 16);
    bool daz32 = nir_is_denorm_flush_to_zero(shader->info.float_controls_execution_mode, 32);
    bool daz64 = nir_is_denorm_flush_to_zero(shader->info.float_controls_execution_mode, 64);
    bool dp16 = nir_is_denorm_preserve(shader->info.float_controls_execution_mode, 16);
    bool dp32 = nir_is_denorm_preserve(shader->info.float_controls_execution_mode, 32);
    bool dp64 = nir_is_denorm_preserve(shader->info.float_controls_execution_mode, 64);

    create_libclc_config_func_impl(shader, "__clc_runtime_has_hw_fma32", has_fma);

    create_libclc_config_func_impl(shader, "__clc_fp16_subnormals_supported", dp16);
    create_libclc_config_func_impl(shader, "__clc_fp32_subnormals_supported", dp32);
    create_libclc_config_func_impl(shader, "__clc_fp64_subnormals_supported", dp64);

    /* LLVM-23 renamed the denorm ones and reversed their meaning */
    create_libclc_config_func_impl(shader, "__clc_denormals_are_zero_fp16", daz16);
    create_libclc_config_func_impl(shader, "__clc_denormals_are_zero_fp32", daz32);
    create_libclc_config_func_impl(shader, "__clc_denormals_are_zero_fp64", daz64);

    return true;
}

/*
 * Qualcomm accelerated image built-ins (cl_qcom_accelerated_image_ops, see
 * core/qcom.rs): replace calls to the noinline __rusticl_qcom_* helpers with
 * the matching texture op before functions get inlined. The helpers take
 * (return pointer, image, sampler, vec2 coord, vec2 size).
 *
 * The texture-unit ops match the vendor driver only on 8-bit UNORM images and on
 * P010 planes (sampled as FMT6_P010_Y/UV, reported as CL_QCOM_UNORM_INT10): on
 * UNORM16 the a6xx op returns garbage (the vendor's too). So the op is guarded by
 * the image's data type and other images keep the call, i.e. the software body.
 * Done here rather than in the CL source so kernels rebuilt from older cached
 * SPIR-V get the guard too.
 */
static bool
lower_qcom_image_op(nir_builder *b, nir_instr *instr, void *data)
{
   struct set *sw_calls = data;
   if (instr->type != nir_instr_type_call || _mesa_set_search(sw_calls, instr))
      return false;

   nir_call_instr *call = nir_instr_as_call(instr);
   const char *name = call->callee->name;
   if (!name || call->num_params != 5)
      return false;
   bool box = strstr(name, "__rusticl_qcom_box_filter_f") != NULL;
   bool conv = strstr(name, "__rusticl_qcom_convolve_f") != NULL;
   if (!box && !conv)
      return false;

   b->cursor = nir_before_instr(instr);

   const struct glsl_type *img_type =
      glsl_image_type(GLSL_SAMPLER_DIM_2D, false, GLSL_TYPE_FLOAT);
   nir_deref_instr *img =
      nir_build_deref_cast(b, call->params[1].ssa, nir_var_image, img_type, 0);
   nir_deref_instr *smp =
      nir_build_deref_cast(b, call->params[2].ssa, nir_var_uniform,
                           glsl_bare_sampler_type(), 0);

   /* image_deref_format is lowered to (CL data type - CL_SNORM_INT8); hardware for 8-bit UNORM and
    * CL_QCOM_UNORM_INT10 (P010 planes, sampled as FMT6_P010_Y/UV) */
   nir_def *fmt = nir_image_deref_format(b, 32, &img->def);
   nir_push_if(b, nir_ior(b, nir_ieq_imm(b, fmt, CL_UNORM_INT8 - CL_SNORM_INT8),
                          nir_ieq_imm(b, fmt, 0x415D /* CL_QCOM_UNORM_INT10 */ - CL_SNORM_INT8)));

   nir_tex_instr *tex = nir_tex_instr_create(b->shader, 4);
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->dest_type = nir_type_float32;
   tex->coord_components = 2;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_deref, &img->def);
   tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_sampler_deref, &smp->def);
   tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_coord, call->params[3].ssa);
   if (conv) {
      /* (ret, image, sampler, coord, weight image) */
      nir_deref_instr *wgt =
         nir_build_deref_cast(b, call->params[4].ssa, nir_var_image, img_type, 0);
      tex->op = nir_texop_sample_weighted_qcom;
      tex->src[3] = nir_tex_src_for_ssa(nir_tex_src_texture_2_deref, &wgt->def);
   } else {
      /* (ret, image, sampler, coord, box size) */
      tex->op = nir_texop_box_filter_qcom;
      tex->src[3] = nir_tex_src_for_ssa(nir_tex_src_box_size, call->params[4].ssa);
   }
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(b, &tex->instr);
   nir_deref_instr *ret =
      nir_build_deref_cast(b, call->params[0].ssa, nir_var_function_temp,
                           glsl_vec4_type(), 0);
   nir_store_deref(b, ret, &tex->def, 0xf);

   nir_push_else(b, NULL);
   nir_call_instr *sw = nir_call_instr_create(b->shader, call->callee);
   for (unsigned i = 0; i < call->num_params; i++)
      sw->params[i] = nir_src_for_ssa(call->params[i].ssa);
   nir_builder_instr_insert(b, &sw->instr);
   _mesa_set_add(sw_calls, &sw->instr);
   nir_pop_if(b, NULL);

   nir_instr_remove(instr);
   return true;
}

bool
rusticl_lower_qcom_image_ops(nir_shader *nir)
{
   struct set *sw_calls = _mesa_pointer_set_create(NULL);
   bool progress =
      nir_shader_instructions_pass(nir, lower_qcom_image_op, nir_metadata_none, sw_calls);
   _mesa_set_destroy(sw_calls, NULL);
   return progress;
}

/* Returns the def a 64-bit address was packed from, looking through
 * pack(unpack(x)) round trips left by the 32bit_offset address format. */
static nir_def *
rusticl_strip_addr_pack(nir_def *def)
{
   if (!nir_def_is_alu(def))
      return def;
   nir_alu_instr *alu = nir_def_as_alu(def);
   if (alu->op == nir_op_pack_64_2x32_split) {
      nir_def *x = alu->src[0].src.ssa, *y = alu->src[1].src.ssa;
      if (nir_def_is_alu(x) && nir_def_is_alu(y) &&
          nir_def_as_alu(x)->op == nir_op_unpack_64_2x32_split_x &&
          nir_def_as_alu(y)->op == nir_op_unpack_64_2x32_split_y &&
          nir_def_as_alu(x)->src[0].src.ssa == nir_def_as_alu(y)->src[0].src.ssa)
         return nir_def_as_alu(x)->src[0].src.ssa;
   } else if (alu->op == nir_op_pack_64_2x32) {
      nir_def *v = alu->src[0].src.ssa;
      if (nir_def_is_alu(v) && nir_def_as_alu(v)->op == nir_op_unpack_64_2x32 &&
          alu->src[0].swizzle[0] == 0 && alu->src[0].swizzle[1] == 1)
         return nir_def_as_alu(v)->src[0].src.ssa;
   }
   return def;
}

/* Index into locs of the kernel-input pointer def loads from, or -1. */
static int
rusticl_const_arg_index(nir_def *base, const uint32_t *locs, unsigned count)
{
   base = rusticl_strip_addr_pack(base);
   if (base->bit_size != 64 || base->num_components != 1 ||
       !nir_def_is_intrinsic(base))
      return -1;
   nir_intrinsic_instr *ld = nir_def_as_intrinsic(base);
   if (ld->intrinsic != nir_intrinsic_load_ubo ||
       !nir_src_is_const(ld->src[0]) || nir_src_as_uint(ld->src[0]) != 0 ||
       !nir_src_is_const(ld->src[1]))
      return -1;
   uint64_t off = nir_src_as_uint(ld->src[1]);
   for (unsigned i = 0; i < count; i++)
      if (locs[i] == off)
         return i;
   return -1;
}

/* Rewrites 32-bit loads through __constant pointer kernel args (kernel-input
 * offsets in locs) into load_ubo from UBO first_ubo + i with range [0, window),
 * so the driver can push the data into its constant file (ir3: c<a0.x + n>) or
 * at least use its constant cache, instead of a per-thread global load. The
 * caller must bind a UBO holding the whole arg range readable for `window`
 * bytes, i.e. only use this when the arg range fits the window. Other uses of
 * the pointer keep working since the address stays in the kernel input.
 * Returns the mask of locs that got loads rewritten. */
uint32_t
rusticl_lower_constant_args(nir_shader *nir, const uint32_t *locs,
                            unsigned count, unsigned first_ubo, unsigned window)
{
   uint32_t used = 0;
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_builder b = nir_builder_create(impl);
   struct util_dynarray loads;
   util_dynarray_init(&loads, NULL);

   nir_foreach_block (block, impl) {
      nir_foreach_instr (instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         bool has_off = intr->intrinsic == nir_intrinsic_load_global_offset ||
                        intr->intrinsic == nir_intrinsic_load_global_constant_offset;
         if (!has_off && intr->intrinsic != nir_intrinsic_load_global &&
             intr->intrinsic != nir_intrinsic_load_global_constant)
            continue;
         if (intr->def.bit_size != 32 || nir_intrinsic_align(intr) < 4)
            continue;
         if (rusticl_const_arg_index(intr->src[0].ssa, locs, count) >= 0)
            util_dynarray_append(&loads, intr);
      }
   }

   util_dynarray_foreach (&loads, nir_intrinsic_instr *, pintr) {
      nir_intrinsic_instr *intr = *pintr;
      int idx = rusticl_const_arg_index(intr->src[0].ssa, locs, count);
      bool has_off = intr->intrinsic == nir_intrinsic_load_global_offset ||
                     intr->intrinsic == nir_intrinsic_load_global_constant_offset;

      b.cursor = nir_before_instr(&intr->instr);
      nir_def *offset;
      if (has_off) {
         offset = intr->src[1].ssa;
         if (nir_intrinsic_has_offset_shift(intr) && nir_intrinsic_offset_shift(intr))
            offset = nir_ishl_imm(&b, offset, nir_intrinsic_offset_shift(intr));
         if (nir_intrinsic_has_base(intr) && nir_intrinsic_base(intr))
            offset = nir_iadd_imm(&b, offset, nir_intrinsic_base(intr));
      } else {
         offset = nir_imm_int(&b, 0);
      }

      nir_def *res = nir_load_ubo(&b, intr->def.num_components, 32,
                                  nir_imm_int(&b, first_ubo + idx), offset,
                                  .access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER,
                                  .align_mul = nir_intrinsic_align_mul(intr),
                                  .align_offset = nir_intrinsic_align_offset(intr),
                                  .range_base = 0, .range = window);
      nir_def_replace(&intr->def, res);
      used |= 1u << idx;
   }
   util_dynarray_fini(&loads);

   if (used) {
      nir->info.num_ubos = MAX2(nir->info.num_ubos, first_ubo + count);
      nir_progress(true, impl, nir_metadata_control_flow);
   } else {
      nir_no_progress(impl);
   }
   return used;
}

/* True if instr may write memory or synchronize (anything a load must not move across). */
static bool
rusticl_instr_blocks_load_sink(nir_instr *instr)
{
   if (instr->type == nir_instr_type_call)
      return true;
   if (instr->type != nir_instr_type_intrinsic)
      return false;
   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   return !(nir_intrinsic_infos[intr->intrinsic].flags & NIR_INTRINSIC_CAN_ELIMINATE);
}

static bool
rusticl_cf_blocks_load_sink(nir_cf_node *node)
{
   nir_foreach_block_in_cf_node (block, node) {
      nir_foreach_instr (instr, block) {
         if (rusticl_instr_blocks_load_sink(instr))
            return true;
      }
   }
   return false;
}

/* The ancestor of instr's block whose parent is `parent`, or NULL. */
static nir_cf_node *
rusticl_ancestor_in(nir_instr *instr, nir_cf_node *parent)
{
   nir_cf_node *node = &instr->block->cf_node;
   while (node && node->parent != parent)
      node = node->parent;
   return node;
}

static bool
rusticl_try_sink_load(nir_intrinsic_instr *load)
{
   nir_block *block = load->instr.block;
   nir_cf_node *parent = block->cf_node.parent;
   nir_cf_node *target = NULL;
   bool in_then = false;

   nir_foreach_use_including_if (src, &load->def) {
      if (nir_src_is_if(src))
         return false;
      nir_instr *use = nir_src_use_instr(src);
      if (use->type == nir_instr_type_phi)
         return false;
      nir_cf_node *anc = rusticl_ancestor_in(use, parent);
      if (!anc || anc == &block->cf_node || anc->type != nir_cf_node_if)
         return false;
      nir_if *nif = nir_cf_node_as_if(anc);
      /* which branch: the node directly inside the if */
      nir_cf_node *child = rusticl_ancestor_in(use, &nif->cf_node);
      bool then = false;
      foreach_list_typed (nir_cf_node, n, node, &nif->then_list) {
         if (n == child)
            then = true;
      }
      if (target && (target != anc || in_then != then))
         return false;
      target = anc;
      in_then = then;
   }
   if (!target)
      return false;

   /* nothing between the load and the if may write memory or synchronize */
   for (nir_instr *i = nir_instr_next(&load->instr); i; i = nir_instr_next(i)) {
      if (rusticl_instr_blocks_load_sink(i))
         return false;
   }
   for (nir_cf_node *n = nir_cf_node_next(&block->cf_node); n != target; n = nir_cf_node_next(n)) {
      if (rusticl_cf_blocks_load_sink(n))
         return false;
   }

   nir_if *nif = nir_cf_node_as_if(target);
   nir_instr_move(nir_before_cf_list(in_then ? &nif->then_list : &nif->else_list), &load->instr);
   return true;
}

/* Moves global loads into the later if-branch holding all their uses when no store, atomic,
 * barrier or call lies in between, so a load only needed on a rare path (e.g. after an early
 * distance check) isn't issued every iteration. Never moves into loops. */
bool
rusticl_sink_global_loads(nir_shader *nir)
{
   bool progress = false;
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   bool again;
   do {
      again = false;
      nir_foreach_block (block, impl) {
         nir_foreach_instr_safe (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_load_global &&
                intr->intrinsic != nir_intrinsic_load_global_offset &&
                intr->intrinsic != nir_intrinsic_load_global_constant &&
                intr->intrinsic != nir_intrinsic_load_global_constant_offset)
               continue;
            if (nir_intrinsic_access(intr) & ACCESS_VOLATILE)
               continue;
            if (rusticl_try_sink_load(intr))
               again = progress = true;
         }
      }
   } while (again);

   return nir_progress(progress, impl, nir_metadata_control_flow);
}

static bool
lower_fast_trig_call(nir_builder *b, nir_instr *instr, void *_)
{
   if (instr->type != nir_instr_type_call)
      return false;
   nir_call_instr *call = nir_instr_as_call(instr);
   const char *name = call->callee->name;
   if (!name || call->num_params != 2)
      return false;

   static const char *const names[] = {
      "_Z3sinf", "_Z3sinDv2_f", "_Z3sinDv3_f", "_Z3sinDv4_f", "_Z3sinDv8_f", "_Z3sinDv16_f",
      "_Z3cosf", "_Z3cosDv2_f", "_Z3cosDv3_f", "_Z3cosDv4_f", "_Z3cosDv8_f", "_Z3cosDv16_f",
   };
   int found = -1;
   for (unsigned i = 0; i < ARRAY_SIZE(names); i++) {
      if (!strcmp(name, names[i]))
         found = i;
   }
   if (found < 0)
      return false;

   nir_def *x = call->params[1].ssa;
   if (x->bit_size != 32)
      return false;

   b->cursor = nir_before_instr(instr);
   nir_def *res = found < 6 ? nir_fsin(b, x) : nir_fcos(b, x);
   const struct glsl_type *type = x->num_components == 1 ?
      glsl_float_type() : glsl_vector_type(GLSL_TYPE_FLOAT, x->num_components);
   nir_deref_instr *ret =
      nir_build_deref_cast(b, call->params[0].ssa, nir_var_function_temp, type, 0);
   nir_store_deref(b, ret, res, nir_component_mask(x->num_components));
   nir_instr_remove(instr);
   return true;
}

/* -cl-fast-relaxed-math / -cl-unsafe-math-optimizations only require sin and cos to be within
 * 2^-11 absolute error on [-pi, pi]; the a6xx SIN/COS instructions are within ~1.4e-7 even for
 * |x| up to 1e5, while libclc's full-precision versions cost hundreds of instructions. Must run
 * before libclc gets inlined. */
bool
rusticl_lower_fast_trig(nir_shader *nir)
{
   return nir_shader_instructions_pass(nir, lower_fast_trig_call, nir_metadata_none, NULL);
}
