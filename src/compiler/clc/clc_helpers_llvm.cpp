//
// Copyright 2012-2016 Francisco Jerez
// Copyright 2012-2016 Advanced Micro Devices, Inc.
// Copyright 2014-2016 Jan Vesely
// Copyright 2014-2015 Serge Martin
// Copyright 2015 Zoltan Gilian
//
// Permission is hereby granted, free of charge, to any person obtaining a
// copy of this software and associated documentation files (the "Software"),
// to deal in the Software without restriction, including without limitation
// the rights to use, copy, modify, merge, publish, distribute, sublicense,
// and/or sell copies of the Software, and to permit persons to whom the
// Software is furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL
// THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR
// OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE,
// ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR
// OTHER DEALINGS IN THE SOFTWARE.


// OpenCL C -> LLVM -> SPIR-V (Clang + SPIRV-LLVM-Translator). Built into a separate
// library when clc-llvm-dlopen is set, see clc_llvm_dlopen.c.

#include <cstdlib>
#include <sstream>
#include <mutex>

#include <llvm/ADT/ArrayRef.h>
#include <llvm/IR/DiagnosticPrinter.h>
#include <llvm/IR/DiagnosticInfo.h>
#include <llvm/IR/LegacyPassManager.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Type.h>
#include <llvm/MC/TargetRegistry.h>
#include <llvm/Target/TargetMachine.h>
#include <llvm/Support/raw_ostream.h>
#include <llvm/Bitcode/BitcodeWriter.h>
#include <llvm/Bitcode/BitcodeReader.h>
#include <llvm-c/Core.h>
#include <llvm-c/Target.h>
#include <LLVMSPIRVLib/LLVMSPIRVLib.h>

#include <clang/Config/config.h>
#include <clang/Driver/Driver.h>
#include <clang/CodeGen/CodeGenAction.h>
#include <clang/Lex/PreprocessorOptions.h>
#include <clang/Frontend/CompilerInstance.h>
#include <clang/Frontend/TextDiagnosticBuffer.h>
#include <clang/Frontend/TextDiagnosticPrinter.h>
#include <clang/Frontend/Utils.h>
#include <clang/Basic/TargetInfo.h>

#include <spirv-tools/libspirv.h>
#include <spirv-tools/libspirv.hpp>
#include <spirv-tools/linker.hpp>
#include <spirv-tools/optimizer.hpp>

#if LLVM_VERSION_MAJOR >= 16
#include <llvm/TargetParser/Triple.h>
#endif

#if LLVM_VERSION_MAJOR >= 20
#include <llvm/Support/VirtualFileSystem.h>
#endif

#if LLVM_VERSION_MAJOR >= 22
#include <clang/Options/OptionUtils.h>
#endif

/* We have to include our own headers after LLVM/clang as they seem to use
 * `UNUSED` within enum definitions:
 * https://github.com/llvm/llvm-project/blob/ea443eeb2ab8ed49ffb783c2025fed6629a36f10/clang/include/clang/Basic/OffloadArch.h#L19
 */
#include "util/macros.h"
#include "util/ralloc.h"
#include "util/set.h"
#include "util/u_dl.h"

#include "spirv.h"

#if DETECT_OS_POSIX
#include <dlfcn.h>
#endif

#ifdef USE_STATIC_OPENCL_C_H
#include "opencl-c-base.h.h"
#include "opencl-c.h.h"
#endif

#ifdef CLC_LLVM_DLOPEN
/* the public names belong to the loader stubs in clc_llvm_dlopen.c */
#define clc_initialize_llvm clc_llvm_initialize_llvm
#define clc_c_to_spir clc_llvm_c_to_spir
#define clc_spir_to_spirv clc_llvm_spir_to_spirv
#define clc_c_to_spirv clc_llvm_c_to_spirv
#endif

#include "clc_helpers.h"

#ifdef CLC_LLVM_DLOPEN
/* clc.c stays in the driver: the loader hands its debug flags over */
static uint64_t loader_debug_flags;
#define clc_debug_flags() loader_debug_flags
#endif

/* Use the highest version of SPIRV supported by SPIRV-Tools. */
constexpr spv_target_env spirv_target = SPV_ENV_UNIVERSAL_1_6;

constexpr SPIRV::VersionNumber invalid_spirv_trans_version = static_cast<SPIRV::VersionNumber>(0);

using ::llvm::Function;
using ::llvm::legacy::PassManager;
using ::llvm::LLVMContext;
using ::llvm::Module;
using ::llvm::raw_string_ostream;
using ::llvm::TargetRegistry;
using ::clang::driver::Driver;

static void
clc_dump_llvm(const llvm::Module *mod, FILE *f);

static void
#if LLVM_VERSION_MAJOR >= 19
llvm_log_handler(const ::llvm::DiagnosticInfo *di, void *data) {
#else
llvm_log_handler(const ::llvm::DiagnosticInfo &di, void *data) {
#endif
   const clc_logger *logger = static_cast<clc_logger *>(data);

   std::string log;
   raw_string_ostream os { log };
   ::llvm::DiagnosticPrinterRawOStream printer { os };
#if LLVM_VERSION_MAJOR >= 19
   di->print(printer);
#else
   di.print(printer);
#endif

   clc_error(logger, "%s", log.c_str());
}

static std::unique_ptr<::llvm::Module>
clc_compile_to_llvm_module(LLVMContext &llvm_ctx,
                           const struct clc_compile_args *args,
                           const struct clc_logger *logger,
                           struct set *dependencies)
{
   static_assert(std::has_unique_object_representations<clc_optional_features>(),
                 "no padding allowed inside clc_optional_features");

   std::string diag_log_str;
   raw_string_ostream diag_log_stream { diag_log_str };

   std::unique_ptr<clang::CompilerInstance> c { new clang::CompilerInstance };
   std::shared_ptr<clang::DependencyCollector> dep;
   if (dependencies != nullptr) {
      dep = std::make_shared<clang::DependencyCollector>();
      c->addDependencyCollector(dep);
   }

#if LLVM_VERSION_MAJOR >= 21
   auto diag_opts = c->getDiagnosticOpts();
#else
   auto diag_opts = &c->getDiagnosticOpts();
#endif

   clang::DiagnosticsEngine diag {
      new clang::DiagnosticIDs,
      diag_opts,
      new clang::TextDiagnosticPrinter(diag_log_stream,
                                       diag_opts)
   };

#if LLVM_VERSION_MAJOR >= 17
   const char *triple = args->address_bits == 32 ? "spir-unknown-unknown" : "spirv64-unknown-unknown";
#else
   const char *triple = args->address_bits == 32 ? "spir-unknown-unknown" : "spir64-unknown-unknown";
#endif

   std::vector<const char *> clang_opts = {
      args->source.name,
      "-triple", triple,
      // By default, clang prefers to use modules to pull in the default headers,
      // which doesn't work with our technique of embedding the headers in our binary
      "-fdeclare-opencl-builtins",
#if LLVM_VERSION_MAJOR < 17
      "-no-opaque-pointers",
#endif
      // Add a default CL compiler version. Clang will pick the last one specified
      // on the command line, so the app can override this one.
      "-cl-std=cl1.2",
      // The LLVM-SPIRV-Translator doesn't support memset with variable size
      "-fno-builtin-memset",
      // LLVM's optimizations can produce code that the translator can't translate
      "-O0",
      // Ensure inline functions are actually emitted
      "-fgnu89-inline",
   };

   // We assume there's appropriate defines for __OPENCL_VERSION__ and __IMAGE_SUPPORT__
   // being provided by the caller here.
   clang_opts.insert(clang_opts.end(), args->args, args->args + args->num_args);

   if (!clang::CompilerInvocation::CreateFromArgs(c->getInvocation(),
                                                  clang_opts,
                                                  diag)) {
      clc_error(logger, "Couldn't create Clang invocation.\n%s\n", diag_log_str.c_str());
      return {};
   }

   if (diag.hasErrorOccurred()) {
      clc_error(logger, "%sErrors occurred during Clang invocation.\n",
                diag_log_str.c_str());
      return {};
   }

   // This is a workaround for a Clang bug which causes the number
   // of warnings and errors to be printed to stderr.
   // http://www.llvm.org/bugs/show_bug.cgi?id=19735
   c->getDiagnosticOpts().ShowCarets = false;

   c->createDiagnostics(
#if LLVM_VERSION_MAJOR >= 20 && LLVM_VERSION_MAJOR < 22
                   *llvm::vfs::getRealFileSystem(),
#endif
                   new clang::TextDiagnosticPrinter(
                           diag_log_stream,
                           diag_opts));

   c->setTarget(clang::TargetInfo::CreateTargetInfo(
#if LLVM_VERSION_MAJOR >= 21
                   c->getDiagnostics(), c->getInvocation().getTargetOpts()));
#else
                   c->getDiagnostics(), c->getInvocation().TargetOpts));
#endif

   c->getFrontendOpts().ProgramAction = clang::frontend::EmitLLVMOnly;

#ifdef USE_STATIC_OPENCL_C_H
   c->getHeaderSearchOpts().UseBuiltinIncludes = false;
   c->getHeaderSearchOpts().UseStandardSystemIncludes = false;

   // Add opencl-c generic search path
   {
      ::llvm::SmallString<128> system_header_path;
      ::llvm::sys::path::system_temp_directory(true, system_header_path);
      ::llvm::sys::path::append(system_header_path, "openclon12");
      c->getHeaderSearchOpts().AddPath(system_header_path.str(),
                                       clang::frontend::Angled,
                                       false, false);

      ::llvm::sys::path::append(system_header_path, "opencl-c-base.h");
      c->getPreprocessorOpts().addRemappedFile(system_header_path.str(),
         ::llvm::MemoryBuffer::getMemBuffer(llvm::StringRef(opencl_c_base_source, ARRAY_SIZE(opencl_c_base_source) - 1)).release());
      // this line is actually important to make it include `opencl-c.h`
      ::llvm::sys::path::remove_filename(system_header_path);
      ::llvm::sys::path::append(system_header_path, "opencl-c.h");
      c->getPreprocessorOpts().addRemappedFile(system_header_path.str(),
         ::llvm::MemoryBuffer::getMemBuffer(llvm::StringRef(opencl_c_source, ARRAY_SIZE(opencl_c_source) - 1)).release());
   }
#else
   char *clang_path = util_dl_get_path_from_proc((const void *)clang::CompilerInvocation::CreateFromArgs);
   if (clang_path == nullptr) {
      clc_error(logger, "Couldn't find libclang path.\n");
      return {};
   }

   // GetResourcePath is a way to retrieve the actual libclang resource dir based on a given binary
   // or library.
   auto tmp_res_path =
#if LLVM_VERSION_MAJOR >= 22
      clang::GetResourcesPath(std::string(clang_path));
#elif LLVM_VERSION_MAJOR >= 20
      Driver::GetResourcesPath(std::string(clang_path));
#else
      Driver::GetResourcesPath(std::string(clang_path), CLANG_RESOURCE_DIR);
#endif
   auto clang_res_path = tmp_res_path + "/include";

   free(clang_path);

   c->getHeaderSearchOpts().UseBuiltinIncludes = true;
   c->getHeaderSearchOpts().UseStandardSystemIncludes = true;
   c->getHeaderSearchOpts().ResourceDir = clang_res_path;

   // Add opencl-c generic search path
   c->getHeaderSearchOpts().AddPath(clang_res_path,
                                    clang::frontend::Angled,
                                    false, false);

   auto clang_install_res_path =
      std::string(LLVM_LIB_DIR) + "/clang/" + std::to_string(LLVM_VERSION_MAJOR) + "/include";
   c->getHeaderSearchOpts().AddPath(clang_install_res_path,
                                    clang::frontend::Angled,
                                    false, false);
#endif

   // Enable/Disable optional OpenCL C features. Some can be toggled via `OpenCLExtensionsAsWritten`
   // others we have to (un)define via macros ourselves.

   // Undefine clang added SPIR(V) defines so we don't magically enable extensions
   c->getPreprocessorOpts().addMacroUndef("__SPIR__");
   c->getPreprocessorOpts().addMacroUndef("__SPIRV__");

   c->getTargetOpts().OpenCLExtensionsAsWritten.push_back("-all");
   c->getTargetOpts().OpenCLExtensionsAsWritten.push_back("+cl_khr_byte_addressable_store");
   c->getTargetOpts().OpenCLExtensionsAsWritten.push_back("+cl_khr_global_int32_base_atomics");
   c->getTargetOpts().OpenCLExtensionsAsWritten.push_back("+cl_khr_global_int32_extended_atomics");
   c->getTargetOpts().OpenCLExtensionsAsWritten.push_back("+cl_khr_local_int32_base_atomics");
   c->getTargetOpts().OpenCLExtensionsAsWritten.push_back("+cl_khr_local_int32_extended_atomics");
   if (args->c_compatible) {
      c->getTargetOpts().OpenCLExtensionsAsWritten.push_back("+__cl_clang_bitfields");
   }
   c->getPreprocessorOpts().addMacroDef("cl_khr_expect_assume=1");

   bool needs_opencl_c_h = false;
   if (args->features.atomic_order_seq_cst) {
      c->getTargetOpts().OpenCLExtensionsAsWritten.push_back("+__opencl_c_atomic_order_seq_cst");
   }
   if (args->features.atomic_scope_device) {
      c->getTargetOpts().OpenCLExtensionsAsWritten.push_back("+__opencl_c_atomic_scope_device");
   }
   if (args->features.atomic_fp32_add || args->features.atomic_fp32_minmax) {
      // TODO: something inside clang unconditionally enables this and min_max?
      c->getPreprocessorOpts().addMacroDef("cl_ext_float_atomics=1");
      if (args->features.atomic_fp32_add) {
         c->getPreprocessorOpts().addMacroDef("__opencl_c_ext_fp32_global_atomic_add=1");
         c->getPreprocessorOpts().addMacroDef("__opencl_c_ext_fp32_local_atomic_add=1");
      }
      if (args->features.atomic_fp32_minmax) {
         c->getPreprocessorOpts().addMacroDef("__opencl_c_ext_fp32_global_atomic_min_max=1");
         c->getPreprocessorOpts().addMacroDef("__opencl_c_ext_fp32_local_atomic_min_max=1");
      }
   }
   if (args->features.extended_bit_ops) {
      c->getPreprocessorOpts().addMacroDef("cl_khr_extended_bit_ops=1");
   }
   if (args->features.fp16) {
      c->getTargetOpts().OpenCLExtensionsAsWritten.push_back("+cl_khr_fp16");
   }
   if (args->features.fp64) {
      c->getTargetOpts().OpenCLExtensionsAsWritten.push_back("+cl_khr_fp64");
      c->getTargetOpts().OpenCLExtensionsAsWritten.push_back("+__opencl_c_fp64");
   }
   if (args->features.generic_address_space) {
      c->getTargetOpts().OpenCLExtensionsAsWritten.push_back("+__opencl_c_generic_address_space");
   }
   if (args->features.int64) {
      c->getTargetOpts().OpenCLExtensionsAsWritten.push_back("+cles_khr_int64");
      c->getTargetOpts().OpenCLExtensionsAsWritten.push_back("+__opencl_c_int64");
   } else {
      // clang defines this unconditionally, we need to fix that.
      c->getPreprocessorOpts().addMacroUndef("__opencl_c_int64");
   }
   if (args->features.images) {
      c->getTargetOpts().OpenCLExtensionsAsWritten.push_back("+__opencl_c_images");
   } else {
      // clang defines this unconditionally, we need to fix that.
      c->getPreprocessorOpts().addMacroUndef("__IMAGE_SUPPORT__");
   }
   if (args->features.images_read_write) {
      c->getTargetOpts().OpenCLExtensionsAsWritten.push_back("+__opencl_c_read_write_images");
   }
   if (args->features.images_write_3d) {
      c->getTargetOpts().OpenCLExtensionsAsWritten.push_back("+cl_khr_3d_image_writes");
      c->getTargetOpts().OpenCLExtensionsAsWritten.push_back("+__opencl_c_3d_image_writes");
   }
   if (args->features.images_depth) {
      c->getTargetOpts().OpenCLExtensionsAsWritten.push_back("+cl_khr_depth_images");
   }
   if (args->features.images_gl_depth) {
      c->getPreprocessorOpts().addMacroDef("cl_khr_gl_depth_images=1");
   }
   if (args->features.images_mipmap) {
      c->getTargetOpts().OpenCLExtensionsAsWritten.push_back("+cl_khr_mipmap_image");
   }
   if (args->features.images_mipmap_writes) {
      c->getTargetOpts().OpenCLExtensionsAsWritten.push_back("+cl_khr_mipmap_image_writes");
   }
   if (args->features.images_gl_msaa) {
      c->getTargetOpts().OpenCLExtensionsAsWritten.push_back("+cl_khr_gl_msaa_sharing");
   }
   if (args->features.images_unorm_int_2_101010) {
      c->getPreprocessorOpts().addMacroDef("__opencl_c_ext_image_unorm_int_2_101010=1");
      if (LLVM_VERSION_MAJOR < 20 || (LLVM_VERSION_MAJOR == 20 && LLVM_VERSION_MINOR < 1)) {
         /* This feature doesn't really need any compiler support, but it does define a CLK_
          * macro for the type, which is only available with llvm-20.1 or newer.
          */
         c->getPreprocessorOpts().addMacroDef("CLK_UNORM_INT_2_101010_EXT=0x10E5");
      }
   }
   if (args->features.intel_subgroups) {
      c->getTargetOpts().OpenCLExtensionsAsWritten.push_back("+cl_intel_subgroups");
      needs_opencl_c_h = true;
   }
   if (args->features.kernel_clock && LLVM_VERSION_MAJOR >= 19) {
      c->getPreprocessorOpts().addMacroDef("cl_khr_kernel_clock=1");
      c->getPreprocessorOpts().addMacroDef("__opencl_c_kernel_clock_scope_device=1");
      c->getPreprocessorOpts().addMacroDef("__opencl_c_kernel_clock_scope_sub_group=1");
   }
   if (args->features.subgroups) {
      c->getTargetOpts().OpenCLExtensionsAsWritten.push_back("+__opencl_c_subgroups");
      if (args->features.subgroups_ballot) {
         c->getPreprocessorOpts().addMacroDef("cl_khr_subgroup_ballot=1");
      }
      if (args->features.subgroups_clustered) {
         c->getPreprocessorOpts().addMacroDef("cl_khr_subgroup_clustered_reduce=1");
      }
      if (args->features.subgroups_extended_types) {
         c->getPreprocessorOpts().addMacroDef("cl_khr_subgroup_extended_types=1");
      }
      if (args->features.subgroups_named_barrier) {
         c->getPreprocessorOpts().addMacroDef("cl_khr_subgroup_named_barrier=1");
      }
      if (args->features.subgroups_non_uniform_arithmetic) {
         c->getPreprocessorOpts().addMacroDef("cl_khr_subgroup_non_uniform_arithmetic=1");
      }
      if (args->features.subgroups_non_uniform_vote) {
         c->getPreprocessorOpts().addMacroDef("cl_khr_subgroup_non_uniform_vote=1");
      }
      if (args->features.subgroups_rotate) {
         c->getPreprocessorOpts().addMacroDef("cl_khr_subgroup_rotate=1");
      }
      if (args->features.subgroups_shuffle) {
         c->getPreprocessorOpts().addMacroDef("cl_khr_subgroup_shuffle=1");
      }
      if (args->features.subgroups_shuffle_relative) {
         c->getPreprocessorOpts().addMacroDef("cl_khr_subgroup_shuffle_relative=1");
      }
   }
   if (args->features.subgroups_ifp) {
      assert(args->features.subgroups);
      c->getTargetOpts().OpenCLExtensionsAsWritten.push_back("+cl_khr_subgroups");
   }
   if (args->features.integer_dot_product) {
      c->getPreprocessorOpts().addMacroDef("cl_khr_integer_dot_product=1");
      c->getPreprocessorOpts().addMacroDef("__opencl_c_integer_dot_product_input_4x8bit_packed=1");
      c->getPreprocessorOpts().addMacroDef("__opencl_c_integer_dot_product_input_4x8bit=1");
   }

   // Add opencl include
   c->getPreprocessorOpts().Includes.push_back("opencl-c-base.h");
   if (needs_opencl_c_h) {
      c->getPreprocessorOpts().Includes.push_back("opencl-c.h");
   }

   if (args->num_headers) {
      ::llvm::SmallString<128> tmp_header_path;
      ::llvm::sys::path::system_temp_directory(true, tmp_header_path);
      ::llvm::sys::path::append(tmp_header_path, "openclon12");

      c->getHeaderSearchOpts().AddPath(tmp_header_path.str(),
                                       clang::frontend::Quoted,
                                       false, false);

      for (size_t i = 0; i < args->num_headers; i++) {
         auto path_copy = tmp_header_path;
         ::llvm::sys::path::append(path_copy, ::llvm::sys::path::convert_to_slash(args->headers[i].name));
         c->getPreprocessorOpts().addRemappedFile(path_copy.str(),
            ::llvm::MemoryBuffer::getMemBufferCopy(args->headers[i].value).release());
      }
   }

   c->getPreprocessorOpts().addRemappedFile(
           args->source.name,
           ::llvm::MemoryBuffer::getMemBufferCopy(std::string(args->source.value)).release());

   // Compile the code
   clang::EmitLLVMOnlyAction act(&llvm_ctx);
   if (!c->ExecuteAction(act)) {
      clc_error(logger, "%sError executing LLVM compilation action.\n",
                diag_log_str.c_str());
      return {};
   }

   if (dependencies != nullptr) {
      for (auto dep : dep->getDependencies()) {
         _mesa_set_add(dependencies, ralloc_strdup(dependencies, dep.c_str()));
      }
   }

   auto mod = act.takeModule();

   if (clc_debug_flags() & CLC_DEBUG_DUMP_LLVM)
      clc_dump_llvm(mod.get(), stdout);

   return mod;
}

static SPIRV::VersionNumber
spirv_version_to_llvm_spirv_translator_version(enum clc_spirv_version version)
{
   switch (version) {
   case CLC_SPIRV_VERSION_MAX: return SPIRV::VersionNumber::MaximumVersion;
   case CLC_SPIRV_VERSION_1_0: return SPIRV::VersionNumber::SPIRV_1_0;
   case CLC_SPIRV_VERSION_1_1: return SPIRV::VersionNumber::SPIRV_1_1;
   case CLC_SPIRV_VERSION_1_2: return SPIRV::VersionNumber::SPIRV_1_2;
   case CLC_SPIRV_VERSION_1_3: return SPIRV::VersionNumber::SPIRV_1_3;
   case CLC_SPIRV_VERSION_1_4: return SPIRV::VersionNumber::SPIRV_1_4;
   default:      return invalid_spirv_trans_version;
   }
}

static int
llvm_mod_to_spirv(std::unique_ptr<::llvm::Module> mod,
                  LLVMContext &context,
                  const struct clc_compile_args *args,
                  const struct clc_logger *logger,
                  struct clc_binary *out_spirv)
{
   std::string log;

   SPIRV::VersionNumber version =
      spirv_version_to_llvm_spirv_translator_version(args->spirv_version);
   if (version == invalid_spirv_trans_version) {
      clc_error(logger, "Invalid/unsupported SPIRV specified.\n");
      return -1;
   }

   const char *const *extensions = args->allowed_spirv_extensions;
   if (!extensions) {
      /* The SPIR-V parser doesn't handle all extensions */
      static const char *default_extensions[] = {
         "SPV_EXT_shader_atomic_float_add",
         "SPV_EXT_shader_atomic_float_min_max",
         "SPV_KHR_float_controls",
         NULL,
      };
      extensions = default_extensions;
   }

   SPIRV::TranslatorOpts::ExtensionsStatusMap ext_map;
   for (int i = 0; extensions[i]; i++) {
#define EXT(X) \
      if (strcmp(#X, extensions[i]) == 0) \
         ext_map.insert(std::make_pair(SPIRV::ExtensionID::X, true));
#include "LLVMSPIRVLib/LLVMSPIRVExtensions.inc"
#undef EXT
   }
   SPIRV::TranslatorOpts spirv_opts = SPIRV::TranslatorOpts(version, ext_map);

   /* This was the default in 12.0 and older, but currently we'll fail to parse without this */
   spirv_opts.setPreserveOCLKernelArgTypeMetadataThroughString(true);

#if LLVM_VERSION_MAJOR >= 17
   if (args->use_llvm_spirv_target) {
      const char *triple = args->address_bits == 32 ? "spirv-unknown-unknown" : "spirv64-unknown-unknown";
      std::string error_msg("");
#if LLVM_VERSION_MAJOR >= 21
      auto temp_triple = llvm::Triple(triple);
#else
      auto temp_triple = triple;
#endif
      auto target = TargetRegistry::lookupTarget(temp_triple, error_msg);
      if (target) {
         auto TM = target->createTargetMachine(temp_triple, "", "", {}, std::nullopt, std::nullopt,
#if LLVM_VERSION_MAJOR >= 18
            ::llvm::CodeGenOptLevel::None
#else
            ::llvm::CodeGenOpt::None
#endif
         );

         auto PM = PassManager();
         ::llvm::SmallVector<char> buf;
         auto OS = ::llvm::raw_svector_ostream(buf);
         TM->addPassesToEmitFile(
            PM, OS, nullptr,
#if LLVM_VERSION_MAJOR >= 18
            ::llvm::CodeGenFileType::ObjectFile
#else
            ::llvm::CGFT_ObjectFile
#endif
         );

         PM.run(*mod);

         out_spirv->size = buf.size_in_bytes();
         out_spirv->data = malloc(out_spirv->size);
         memcpy(out_spirv->data, buf.data(), out_spirv->size);
         return 0;
      } else {
         clc_error(logger, "LLVM SPIR-V target not found.\n");
         return -1;
      }
   }
#endif

   std::ostringstream spv_stream;
   if (!::llvm::writeSpirv(mod.get(), spirv_opts, spv_stream, log)) {
      clc_error(logger, "%sTranslation from LLVM IR to SPIR-V failed.\n",
                log.c_str());
      return -1;
   }

   const std::string spv_out = spv_stream.str();
   out_spirv->size = spv_out.size();
   out_spirv->data = malloc(out_spirv->size);
   memcpy(out_spirv->data, spv_out.data(), out_spirv->size);

   return 0;
}

int
clc_c_to_spir(const struct clc_compile_args *args,
              const struct clc_logger *logger,
              struct clc_binary *out_spir,
              struct set *dependencies)
{
   clc_initialize_llvm();

   LLVMContext llvm_ctx;
   llvm_ctx.setDiagnosticHandlerCallBack(llvm_log_handler,
                                         const_cast<clc_logger *>(logger));

   auto mod = clc_compile_to_llvm_module(llvm_ctx, args, logger, dependencies);
   if (!mod)
      return -1;

   ::llvm::SmallVector<char, 0> buffer;
   ::llvm::BitcodeWriter writer(buffer);
   writer.writeModule(*mod);

   out_spir->size = buffer.size_in_bytes();
   out_spir->data = malloc(out_spir->size);
   memcpy(out_spir->data, buffer.data(), out_spir->size);

   return 0;
}

int
clc_c_to_spirv(const struct clc_compile_args *args,
               const struct clc_logger *logger,
               struct clc_binary *out_spirv,
               struct set *dependencies)
{
   clc_initialize_llvm();

   LLVMContext llvm_ctx;
   llvm_ctx.setDiagnosticHandlerCallBack(llvm_log_handler,
                                         const_cast<clc_logger *>(logger));

   auto mod = clc_compile_to_llvm_module(llvm_ctx, args, logger, dependencies);
   if (!mod)
      return -1;

   return llvm_mod_to_spirv(std::move(mod), llvm_ctx, args, logger, out_spirv);
}

int
clc_spir_to_spirv(const struct clc_binary *in_spir,
                  const struct clc_logger *logger,
                  struct clc_binary *out_spirv)
{
   clc_initialize_llvm();

   LLVMContext llvm_ctx;
   llvm_ctx.setDiagnosticHandlerCallBack(llvm_log_handler,
                                         const_cast<clc_logger *>(logger));

   ::llvm::StringRef spir_ref(static_cast<const char*>(in_spir->data), in_spir->size);
   auto mod = ::llvm::parseBitcodeFile(::llvm::MemoryBufferRef(spir_ref, "<spir>"), llvm_ctx);
   if (!mod)
      return -1;

   return llvm_mod_to_spirv(std::move(mod.get()), llvm_ctx, NULL, logger, out_spirv);
}


static void
clc_dump_llvm(const llvm::Module *mod, FILE *f)
{
   std::string out;
   raw_string_ostream os(out);

   mod->print(os, nullptr);
   os.flush();

   fwrite(out.c_str(), out.size(), 1, f);
}

void
initialize_llvm_once(void)
{
   LLVMInitializeAllTargets();
   LLVMInitializeAllTargetInfos();
   LLVMInitializeAllTargetMCs();
   LLVMInitializeAllAsmParsers();
   LLVMInitializeAllAsmPrinters();
}

std::once_flag initialize_llvm_once_flag;

void
clc_initialize_llvm(void)
{
   std::call_once(initialize_llvm_once_flag,
                  []() { initialize_llvm_once(); });
}

#ifdef CLC_LLVM_DLOPEN
extern "C" PUBLIC bool
clc_llvm_load(struct clc_llvm_funcs *funcs, uint64_t debug_flags)
{
   loader_debug_flags = debug_flags;
   funcs->initialize_llvm = clc_llvm_initialize_llvm;
   funcs->c_to_spir = clc_llvm_c_to_spir;
   funcs->spir_to_spirv = clc_llvm_spir_to_spirv;
   funcs->c_to_spirv = clc_llvm_c_to_spirv;
   return true;
}
#endif
