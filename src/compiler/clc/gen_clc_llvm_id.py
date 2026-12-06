# Copyright 2026 raphael-6-12
# SPDX-License-Identifier: MIT
"""Writes clc_llvm_id.h: a hash of libclc_llvm.so, so caches of its output
change with the compiler build without loading it."""
import hashlib
import sys

with open(sys.argv[1], 'rb') as f:
    digest = hashlib.blake2b(f.read(), digest_size=20).hexdigest()
with open(sys.argv[2], 'w') as f:
    f.write('#define CLC_LLVM_ID "%s"\n' % digest)
