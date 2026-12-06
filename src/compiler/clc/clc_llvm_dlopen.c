/*
 * Copyright 2026 raphael-6-12
 * SPDX-License-Identifier: MIT
 *
 * Loader for the LLVM/Clang front end (clc_helpers_llvm.cpp) when it is built as
 * its own library (clc-llvm-dlopen): it is mapped on the first compile from
 * OpenCL C or SPIR (LLVM IR), never by processes that only run cached kernels,
 * like Qualcomm's split of its CL runtime (libCB) and compiler (libllvm-qcom).
 */

#include <dlfcn.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "c11/threads.h"
#include "util/build_id.h"
#include "util/log.h"
#include "util/macros.h"

#include "clc.h"
#include "clc_helpers.h"
#include "clc_llvm_id.h"

static struct clc_llvm_funcs funcs;
static bool loaded;
static const char *load_error = "not found";
static once_flag load_once = ONCE_FLAG_INIT;

static void *
try_open(const char *path)
{
   void *h = path && *path ? dlopen(path, RTLD_NOW | RTLD_LOCAL) : NULL;
   if (!h && path && *path)
      mesa_logd("clc: %s", dlerror());
   return h;
}

/* The driver's compiler cache is keyed on CLC_LLVM_ID, and struct layouts
 * (clc_compile_args, clc_binary, struct set) cross the library boundary, so
 * only the libclc_llvm.so this driver was built with may be used: a stale one
 * (CLC_LLVM_LIB, the fallback path, a bind mount left from another build)
 * would poison the cache or crash.
 */
static bool
is_paired_build(const void *sym)
{
#if HAVE_BUILD_ID && CLC_LLVM_ID_IS_BUILD_ID
   const struct build_id_note *note = build_id_find_nhdr_for_addr(sym);
   if (!note) {
      /* can't tell (no note found for the mapping): don't refuse on that */
      mesa_logd("clc: no build id found for %s, not checked", CLC_LLVM_LIB_NAME);
      return true;
   }

   const uint8_t *id = build_id_data(note);
   unsigned len = build_id_length(note);
   char hex[2 * 64 + 1];
   if (len * 2 != strlen(CLC_LLVM_ID) || len * 2 >= sizeof(hex))
      return false;
   for (unsigned i = 0; i < len; i++)
      snprintf(hex + 2 * i, 3, "%02x", id[i]);
   return strcmp(hex, CLC_LLVM_ID) == 0;
#else
   (void)sym;
   return true;
#endif
}

static void
load(void)
{
   /* CLC_LLVM_LIB, then next to this library (packaged builds), then the
    * build-time fallback (e.g. a module that binds it over another file) */
   void *h = try_open(getenv("CLC_LLVM_LIB"));

   Dl_info info;
   if (!h && dladdr((void *)load, &info) && info.dli_fname) {
      char path[PATH_MAX];
      const char *slash = strrchr(info.dli_fname, '/');
      int dir = slash ? (int)(slash - info.dli_fname + 1) : 0;
      if (snprintf(path, sizeof(path), "%.*s%s", dir, info.dli_fname, CLC_LLVM_LIB_NAME) < (int)sizeof(path))
         h = try_open(path);
   }
#ifdef CLC_LLVM_LIB_FALLBACK
   if (!h)
      h = try_open(CLC_LLVM_LIB_FALLBACK);
#endif
   if (!h) {
      mesa_loge("clc: OpenCL C compiler library %s not found", CLC_LLVM_LIB_NAME);
      return;
   }

   /* never dlclose: its static constructors (LLVM's) have run and registered atexit handlers */
   clc_llvm_load_fn fn = (clc_llvm_load_fn)dlsym(h, CLC_LLVM_LOAD_SYMBOL);
   if (!fn) {
      load_error = "has no " CLC_LLVM_LOAD_SYMBOL;
   } else if (!is_paired_build((const void *)fn)) {
      load_error = "is from another build (build id != " CLC_LLVM_ID ")";
   } else {
      loaded = fn(&funcs, clc_debug_flags());
      if (!loaded)
         load_error = "failed to initialize";
   }
   if (!loaded)
      mesa_loge("clc: OpenCL C compiler library %s %s", CLC_LLVM_LIB_NAME, load_error);
}

static bool
ensure_loaded(const struct clc_logger *logger)
{
   call_once(&load_once, load);
   if (!loaded && logger)
      clc_error(logger, "OpenCL C compiler library %s %s", CLC_LLVM_LIB_NAME, load_error);
   return loaded;
}

void
clc_initialize_llvm(void)
{
   if (ensure_loaded(NULL))
      funcs.initialize_llvm();
}

int
clc_c_to_spir(const struct clc_compile_args *args, const struct clc_logger *logger,
              struct clc_binary *out_spir, struct set *dependencies)
{
   return ensure_loaded(logger) ? funcs.c_to_spir(args, logger, out_spir, dependencies) : -1;
}

int
clc_spir_to_spirv(const struct clc_binary *in_spir, const struct clc_logger *logger,
                  struct clc_binary *out_spirv)
{
   return ensure_loaded(logger) ? funcs.spir_to_spirv(in_spir, logger, out_spirv) : -1;
}

int
clc_c_to_spirv(const struct clc_compile_args *args, const struct clc_logger *logger,
               struct clc_binary *out_spirv, struct set *dependencies)
{
   return ensure_loaded(logger) ? funcs.c_to_spirv(args, logger, out_spirv, dependencies) : -1;
}

const char *
clc_llvm_cache_id(void)
{
   return CLC_LLVM_ID;
}
