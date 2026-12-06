# Copyright 2026 raphael-6-12
# SPDX-License-Identifier: MIT
"""Writes clc_llvm_id.h: the GNU build id of libclc_llvm.so (or a hash of the
file when it has none), so caches of its output change with the compiler build
without loading it, and the loader can check that the library it maps is the
one the driver was built with."""
import hashlib
import struct
import sys


def gnu_build_id(data):
    if data[:4] != b'\x7fELF':
        return None
    is64 = data[4] == 2
    end = '<' if data[5] == 1 else '>'
    if is64:
        shoff, = struct.unpack_from(end + 'Q', data, 0x28)
        shentsize, shnum = struct.unpack_from(end + 'HH', data, 0x3a)
    else:
        shoff, = struct.unpack_from(end + 'I', data, 0x20)
        shentsize, shnum = struct.unpack_from(end + 'HH', data, 0x2e)
    for i in range(shnum):
        sh = shoff + i * shentsize
        if is64:
            sh_type, = struct.unpack_from(end + 'I', data, sh + 4)
            off, size = struct.unpack_from(end + 'QQ', data, sh + 0x18)
        else:
            sh_type, = struct.unpack_from(end + 'I', data, sh + 4)
            off, size = struct.unpack_from(end + 'II', data, sh + 0x10)
        if sh_type != 7:  # SHT_NOTE
            continue
        pos = off
        while pos + 12 <= off + size:
            namesz, descsz, ntype = struct.unpack_from(end + 'III', data, pos)
            name = data[pos + 12:pos + 12 + namesz]
            desc_off = pos + 12 + ((namesz + 3) & ~3)
            if ntype == 3 and name.rstrip(b'\0') == b'GNU':  # NT_GNU_BUILD_ID
                return data[desc_off:desc_off + descsz].hex()
            pos = desc_off + ((descsz + 3) & ~3)
    return None


with open(sys.argv[1], 'rb') as f:
    data = f.read()
build_id = gnu_build_id(data)
with open(sys.argv[2], 'w') as f:
    if build_id:
        f.write('#define CLC_LLVM_ID "%s"\n' % build_id)
        f.write('#define CLC_LLVM_ID_IS_BUILD_ID 1\n')
    else:
        f.write('#define CLC_LLVM_ID "%s"\n' % hashlib.blake2b(data, digest_size=20).hexdigest())
        f.write('#define CLC_LLVM_ID_IS_BUILD_ID 0\n')
