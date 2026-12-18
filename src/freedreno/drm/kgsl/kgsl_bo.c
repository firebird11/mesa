#include <inttypes.h>
#include <errno.h>
#include <sys/ioctl.h>
#include <linux/dma-buf.h>

#include "kgsl_priv.h"
#include "util/os_file.h"
#include "util/os_mman.h"

#include <linux/dma-heap.h>

static uint64_t
kgsl_bo_iova(struct fd_bo *bo)
{
    struct kgsl_bo *kgsl_bo = to_kgsl_bo(bo);
    return kgsl_bo->iova;
}

static void
kgsl_bo_set_name(struct fd_bo *bo, const char *fmt, va_list ap)
{
    /* This function is a no op for KGSL */
    return;
}

static int
kgsl_bo_offset(struct fd_bo *bo, uint64_t *offset)
{
    /* from tu_kgsl.c - offset for mmap needs to be */
    /* the returned alloc id shifted over 12 */
    *offset = bo->handle << 12;
    return 0;
}

static int
kgsl_bo_madvise(struct fd_bo *bo, int willneed)
{
    /* KGSL does not support this, so simply return willneed */
    return willneed;
}

/* Imported dma-bufs (camera ION buffers, dma-buf heaps) are usually
 * CPU-cached and shared with CPU mappings, and the GPU is not IO-coherent:
 * maintain the CPU caches like the vendor driver does.
 */
static void
kgsl_bo_dmabuf_sync(struct fd_bo *bo, uint64_t flags)
{
    struct kgsl_bo *kgsl_bo = to_kgsl_bo(bo);
    /* protected buffers: no CPU access, so nothing to maintain; cache
     * maintenance on them can fault depending on the heap */
    if (kgsl_bo->bo_type != KGSL_BO_IMPORT || kgsl_bo->import_fd < 0 ||
        kgsl_bo->secure)
        return;
    struct dma_buf_sync sync = { .flags = flags };
    while (ioctl(kgsl_bo->import_fd, DMA_BUF_IOCTL_SYNC, &sync) == -1 &&
           (errno == EINTR || errno == EAGAIN))
        ;
}

/* Before the GPU uses an imported buffer: write back CPU writes (clean),
 * then drop the CPU's lines so later CPU reads see what the GPU wrote.
 */
void
kgsl_bo_sync_for_gpu(struct fd_bo *bo)
{
    kgsl_bo_dmabuf_sync(bo, DMA_BUF_SYNC_END | DMA_BUF_SYNC_RW);
    kgsl_bo_dmabuf_sync(bo, DMA_BUF_SYNC_START | DMA_BUF_SYNC_RW);
}

static int
kgsl_bo_cpu_prep(struct fd_bo *bo, struct fd_pipe *pipe, uint32_t op)
{
    /* implicit sync is a NOP for KGSL; CPU access to an imported buffer
     * must not see stale cache lines
     */
    kgsl_bo_dmabuf_sync(bo, DMA_BUF_SYNC_START |
                        ((op & FD_BO_PREP_WRITE) ? DMA_BUF_SYNC_RW : DMA_BUF_SYNC_READ));
    return 0;
}

static void
kgsl_bo_cpu_sync(struct fd_bo *bo, uint32_t offset, uint32_t size, bool to_gpu)
{
    struct kgsl_gpuobj_sync_obj obj = {
        .offset = offset,
        .length = size,
        .id = bo->handle,
        .op = KGSL_GPUMEM_CACHE_RANGE |
              (to_gpu ? KGSL_GPUMEM_CACHE_TO_GPU : KGSL_GPUMEM_CACHE_FROM_GPU),
    };
    struct kgsl_gpuobj_sync req = {
        .objs = (uintptr_t)&obj,
        .obj_len = sizeof(obj),
        .count = 1,
    };

    if (kgsl_pipe_safe_ioctl(bo->dev->fd, IOCTL_KGSL_GPUOBJ_SYNC, &req))
        ERROR_MSG("GPUOBJ_SYNC failed (%s)", strerror(errno));
}

/* Give back a KGSL id that never made it into an fd_bo. */
static void
kgsl_free_id(struct fd_device *dev, uint32_t id)
{
    struct kgsl_gpumem_free_id req = {
        .id = id,
    };

    kgsl_pipe_safe_ioctl(dev->fd, IOCTL_KGSL_GPUMEM_FREE_ID, &req);
}

void
kgsl_bo_close_handle(struct fd_bo *bo)
{
    struct kgsl_bo *kgsl_bo = to_kgsl_bo(bo);
    if (kgsl_bo->bo_type == KGSL_BO_IMPORT) {
       close(kgsl_bo->import_fd);
    }

    struct kgsl_gpumem_free_id req = {
        .id = bo->handle
    };

    kgsl_pipe_safe_ioctl(bo->dev->fd, IOCTL_KGSL_GPUMEM_FREE_ID, &req);
}

static void
kgsl_bo_destroy(struct fd_bo *bo)
{
    /* KGSL will immediately delete the BO when we close
     * the handle, so wait on all fences to ensure
     * the GPU is done using it before we destory it
     */
    for (uint32_t i = 0; i < bo->nr_fences; i++) {
        struct fd_pipe *pipe = bo->fences[i]->pipe;
        pipe->funcs->wait(pipe, bo->fences[i], ~0);
    }

    /* SVM: the frontend owns (and unmaps, then may reuse) the CPU range; KGSL
     * keeps the object alive while that mapping exists. */
    if (to_kgsl_bo(bo)->svm)
        bo->map = NULL;

    fd_bo_fini_common(bo);
}

static void *
kgsl_bo_map(struct fd_bo *bo)
{
    struct kgsl_bo *kgsl_bo = to_kgsl_bo(bo);

    /* CPU access to protected memory is a security violation (SoC reset) */
    if (kgsl_bo->secure)
        return NULL;

    if (!bo->map) {
        if (kgsl_bo->bo_type == KGSL_BO_IMPORT) {
            /* in `fd_bo_map` if it tries to mmap this BO. mmap logic is copied from
             * https://android.googlesource.com/platform/hardware/libhardware/+/master/modules/gralloc/mapper.cpp#44
             */
            bo->map = os_mmap(0, bo->size, PROT_READ | PROT_WRITE, MAP_SHARED, kgsl_bo->import_fd, 0);
        } else {
            uint64_t offset;
            int ret;

            ret = bo->funcs->offset(bo, &offset);
            if (ret) {
                return NULL;
            }

            bo->map = os_mmap(0, bo->size, PROT_READ | PROT_WRITE, MAP_SHARED,
                    bo->dev->fd, offset);
            if (bo->map == MAP_FAILED) {
                ERROR_MSG("mmap failed: %s", strerror(errno));
                bo->map = NULL;
            }
        }

        if (bo->map == MAP_FAILED) {
            ERROR_MSG("mmap failed: %s", strerror(errno));
            bo->map = NULL;
        }
    }
    return bo->map;
}

/* FD_BO_NOMAP buffers (shader code) are only written once.  Unmap them again:
 * a mapping per shader variant runs a game's shader preload into
 * vm.max_map_count.
 */
static void
kgsl_bo_upload(struct fd_bo *bo, void *src, unsigned off, unsigned len)
{
    bool was_mapped = bo->map;
    uint8_t *map = kgsl_bo_map(bo);

    if (!map)
        return;

    memcpy(map + off, src, len);

    if (!was_mapped && (bo->alloc_flags & FD_BO_NOMAP)) {
        if (bo->alloc_flags & FD_BO_CACHED)
            kgsl_bo_cpu_sync(bo, off, len, true);
        os_munmap(bo->map, bo->size);
        bo->map = NULL;
    }
}

static int kgsl_bo_dmabuf(struct fd_bo *bo) {
    struct kgsl_bo *kgsl_bo = to_kgsl_bo(bo);
    if (kgsl_bo->bo_type != KGSL_BO_IMPORT)
        return -1; /* KGSL-native allocation: no dma-buf behind it */
    return os_dupfd_cloexec(kgsl_bo->import_fd);
}

static const struct fd_bo_funcs bo_funcs = {
    .iova = kgsl_bo_iova,
    .set_name = kgsl_bo_set_name,
    .offset = kgsl_bo_offset,
    .map = kgsl_bo_map,
    .upload = kgsl_bo_upload,
    .madvise = kgsl_bo_madvise,
    .cpu_prep = kgsl_bo_cpu_prep,
    .cpu_sync = kgsl_bo_cpu_sync,
    .destroy = kgsl_bo_destroy,
    .dmabuf = kgsl_bo_dmabuf,
};

/* Size is not used by KGSL */
struct fd_bo *
kgsl_bo_from_handle(struct fd_device *dev, uint32_t size, uint32_t handle)
{
    struct fd_bo *bo;
    int ret;
    struct kgsl_gpuobj_info req = {
        .id = handle,
    };

    ret = kgsl_pipe_safe_ioctl(dev->fd,
            IOCTL_KGSL_GPUOBJ_INFO, &req);

    if (ret) {
        ERROR_MSG("Failed to get handle info (%s)", strerror(errno));
        return NULL;
    }

    struct kgsl_bo *kgsl_bo = calloc(1, sizeof(*kgsl_bo));
    if (!kgsl_bo)
        return NULL;

    bo = &kgsl_bo->base;
    bo->dev = dev;
    bo->size = req.size;
    bo->handle = req.id;
    bo->funcs = &bo_funcs;

    kgsl_bo->iova = req.gpuaddr;
    kgsl_bo->secure = !!(req.flags & KGSL_MEMFLAGS_SECURE);

    fd_bo_init_common(bo, dev);

    return bo;
}

static struct fd_bo *
kgsl_bo_import_dmabuf(struct fd_device *dev, int fd, bool secure)
{
    struct fd_bo *bo;
    struct kgsl_gpuobj_import_dma_buf import_dmabuf = {
        .fd = fd,
    };
    struct kgsl_gpuobj_import req = {
        .priv = (uintptr_t)&import_dmabuf,
        .priv_len = sizeof(import_dmabuf),
        .flags = secure ? KGSL_MEMFLAGS_SECURE : 0,
        .type = KGSL_USER_MEM_TYPE_DMABUF,
    };
    int ret;

    ret = kgsl_pipe_safe_ioctl(dev->fd,
            IOCTL_KGSL_GPUOBJ_IMPORT, &req);

    if (ret) {
        ERROR_MSG("Failed to import dma-buf (%s)", strerror(errno));
        return NULL;
    }

    bo = fd_bo_from_handle(dev, req.id, 0);
    if (!bo) {
        kgsl_free_id(dev, req.id);
        return NULL;
    }

    struct kgsl_bo *kgsl_bo = to_kgsl_bo(bo);
    kgsl_bo->bo_type = KGSL_BO_IMPORT;
    kgsl_bo->import_fd = os_dupfd_cloexec(fd);

    return bo;
}

struct fd_bo *
kgsl_bo_from_dmabuf(struct fd_device *dev, int fd)
{
    return kgsl_bo_import_dmabuf(dev, fd, false);
}

/* Protected buffers must be mapped through the secure pagetable: GPU writes
 * from secure mode to a non-secure mapping are blocked (TSB write error).
 * KGSL can't always tell (no VM permission info), so the caller says so.
 */
struct fd_bo *
kgsl_bo_from_dmabuf_secure(struct fd_device *dev, int fd)
{
    return kgsl_bo_import_dmabuf(dev, fd, true);
}

static int
dma_heap_alloc(uint64_t size)
{
   int ret;
   int dma_heap = open("/dev/dma_heap/system", O_RDONLY);

   if (dma_heap < 0) {
      int ion_heap = open("/dev/ion", O_RDONLY);

      if (ion_heap < 0)
         return -1;

      struct ion_allocation_data {
         __u64 len;
         __u32 heap_id_mask;
         __u32 flags;
         __u32 fd;
         __u32 unused;
      } alloc_data = {
         .len = size,
         /* ION_HEAP_SYSTEM | ION_SYSTEM_HEAP_ID */
         .heap_id_mask = (1U << 0) | (1U << 25),
         .flags = 0, /* uncached */
      };

      ret = kgsl_pipe_safe_ioctl(ion_heap, _IOWR('I', 0, struct ion_allocation_data),
                      &alloc_data);

      close(ion_heap);

      if (ret)
         return -1;

      return alloc_data.fd;
   } else {
      struct dma_heap_allocation_data alloc_data = {
         .len = size,
         .fd_flags = O_RDWR | O_CLOEXEC,
      };

      ret = kgsl_pipe_safe_ioctl(dma_heap, DMA_HEAP_IOCTL_ALLOC, &alloc_data);

      close(dma_heap);

      if (ret)
         return -1;

      return alloc_data.fd;
   }
}

static struct fd_bo *
kgsl_bo_new_dmabuf(struct fd_device *dev, uint32_t size)
{
   int fd;
   struct fd_bo *bo;

   fd = dma_heap_alloc(size);
   if (fd < 0) {
      ERROR_MSG("Failed to allocate dma-buf (%s)", strerror(errno));
      return NULL;
   }

   bo = kgsl_bo_from_dmabuf(dev, fd);

   close(fd);
   return bo;
}

struct fd_bo *
kgsl_bo_new(struct fd_device *dev, uint32_t size, uint32_t flags)
{
    /* shared protected buffers come from gralloc, not from us */
    if ((flags & FD_BO_SECURE) && (flags & (FD_BO_SHARED | FD_BO_SCANOUT)))
        return NULL;

    if (flags & (FD_BO_SHARED | FD_BO_SCANOUT)) {
       return kgsl_bo_new_dmabuf(dev, size);
    }

    int ret;
    struct fd_bo *bo;
    struct kgsl_gpumem_alloc_id req = {
        .size = size,
    };

    if (flags & FD_BO_GPUREADONLY)
        req.flags |= KGSL_MEMFLAGS_GPUREADONLY;
    if (flags & FD_BO_SECURE)
        req.flags |= KGSL_MEMFLAGS_SECURE;
    if (flags & FD_BO_CACHED)
        req.flags |= KGSL_CACHEMODE_WRITEBACK << KGSL_CACHEMODE_SHIFT;

    ret = kgsl_pipe_safe_ioctl(dev->fd, IOCTL_KGSL_GPUMEM_ALLOC_ID, &req);

    if (ret) {
        ERROR_MSG("GPUMEM_ALLOC_ID failed (%s)", strerror(errno));
        return NULL;
    }

    bo = kgsl_bo_from_handle(dev, size, req.id);
    if (!bo) {
        ERROR_MSG("Failed to allocate buffer object");
        kgsl_free_id(dev, req.id);
        return NULL;
    }

    to_kgsl_bo(bo)->bo_type = KGSL_BO_NATIVE;

    return bo;
}

/* Shared virtual memory as the vendor OpenCL driver does it: with
 * KGSL_MEMFLAGS_USE_CPU_MAP the GPU address is set by mmap(), so mapping the
 * object at iova (MAP_FIXED, inside KGSL's SVM window) gives GPU address ==
 * CPU address == iova. Any previous mapping there (e.g. the frontend's
 * reservation) is replaced by the object.
 */
struct fd_bo *
kgsl_bo_new_at(struct fd_device *dev, uint32_t size, uint64_t iova)
{
    struct kgsl_gpumem_alloc_id req = {
        .size = size,
        .flags = KGSL_MEMFLAGS_USE_CPU_MAP,
    };

    if (kgsl_pipe_safe_ioctl(dev->fd, IOCTL_KGSL_GPUMEM_ALLOC_ID, &req)) {
        ERROR_MSG("GPUMEM_ALLOC_ID (USE_CPU_MAP) failed (%s)", strerror(errno));
        return NULL;
    }

    void *map = os_mmap((void *)(uintptr_t)iova, req.mmapsize ? req.mmapsize : size,
                        PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, dev->fd,
                        (off_t)req.id << 12);
    if (map == MAP_FAILED || (uintptr_t)map != iova) {
        ERROR_MSG("SVM mmap at 0x%" PRIx64 " failed (%s)", iova, strerror(errno));
        struct kgsl_gpumem_free_id free_req = { .id = req.id };
        kgsl_pipe_safe_ioctl(dev->fd, IOCTL_KGSL_GPUMEM_FREE_ID, &free_req);
        return NULL;
    }

    struct fd_bo *bo = kgsl_bo_from_handle(dev, size, req.id);
    if (!bo || to_kgsl_bo(bo)->iova != iova) {
        ERROR_MSG("SVM object not at 0x%" PRIx64, iova);
        os_munmap(map, req.mmapsize ? req.mmapsize : size);
        if (bo) {
            kgsl_bo_close_handle(bo);
            free(to_kgsl_bo(bo));
        } else {
            struct kgsl_gpumem_free_id free_req = { .id = req.id };
            kgsl_pipe_safe_ioctl(dev->fd, IOCTL_KGSL_GPUMEM_FREE_ID, &free_req);
        }
        return NULL;
    }

    bo->map = map;
    to_kgsl_bo(bo)->bo_type = KGSL_BO_NATIVE;
    to_kgsl_bo(bo)->svm = true;
    return bo;
}
