#include <stdio.h>
#include <time.h>

#include "kgsl_priv.h"
#include "freedreno_ringbuffer_sp.h"
#include "util/os_mman.h"
#include "util/os_time.h"

/* TODO this function is borrowed from turnip, can it be shared in some way? */
int
kgsl_pipe_safe_ioctl(int fd, unsigned long request, void *arg)
{
   int ret;

   do {
      ret = ioctl(fd, request, arg);
   } while (ret == -1 && (errno == EINTR || errno == EAGAIN));

   return ret;
}

#define KGSL_PIPE_CTX_FLAGS \
   (KGSL_CONTEXT_SAVE_GMEM | KGSL_CONTEXT_NO_GMEM_ALLOC | KGSL_CONTEXT_PREAMBLE)

/* Protected content needs secure contexts and secure memory, both of which
 * KGSL provides exactly when its MMU has a secure context bank, which is
 * what KGSL_PROP_SECURE_CTXT_SUPPORT reports.  Read once per device.
 */
static bool
kgsl_protected_supported(struct fd_device *dev)
{
   struct kgsl_device *kgsl_dev = to_kgsl_device(dev);

   if (!kgsl_dev->protected_support) {
      uint32_t secure = 0;
      if (kgsl_get_prop(dev->fd, KGSL_PROP_SECURE_CTXT_SUPPORT, &secure,
                        sizeof(secure)))
         secure = 0;
      kgsl_dev->protected_support = secure ? 2 : 1;
   }

   return kgsl_dev->protected_support == 2;
}

/* TODO this function is borrowed from turnip, can it be shared in some way?
 * safe_ioctl is not enough as restarted waits would not adjust the timeout
 * which could lead to waiting substantially longer than requested
 */
static int
wait_timestamp_safe(int fd,
                    unsigned int context_id,
                    unsigned int timestamp,
                    int64_t timeout_ms)
{
   int64_t start_time = os_time_get_nano();
   struct kgsl_device_waittimestamp_ctxtid wait = {
      .context_id = context_id,
      .timestamp = timestamp,
      .timeout = timeout_ms,
   };

   while (true) {
      int ret = kgsl_pipe_safe_ioctl(fd, IOCTL_KGSL_DEVICE_WAITTIMESTAMP_CTXTID, &wait);

      if (ret == -1 && (errno == EINTR || errno == EAGAIN)) {
         int64_t current_time = os_time_get_nano();

         /* update timeout to consider time that has passed since the start */
         timeout_ms -= (current_time - start_time) / 1000000;
         if (timeout_ms <= 0) {
            errno = ETIME;
            return -1;
         }

         wait.timeout = (unsigned int) timeout_ms;
         start_time = current_time;
      } else {
         return ret;
      }
   }
}

int
kgsl_get_prop(int fd, unsigned int type, void *value, size_t size)
{
   struct kgsl_device_getproperty getprop = {
      .type = type,
      .value = value,
      .sizebytes = size,
   };

   return kgsl_pipe_safe_ioctl(fd, IOCTL_KGSL_DEVICE_GETPROPERTY, &getprop);
}

static int kgsl_reset_status(struct fd_pipe *pipe, enum fd_reset_status *status);

/*
 * FD_TIMESTAMP: GL_TIMESTAMP (glGetInteger64v) has to be in the same time
 * domain as the timestamps the GPU writes for timer queries, the 19.2 MHz
 * always-on counter (msm returns it through MSM_PARAM_TIMESTAMP).  KGSL lets
 * unprivileged clients read that counter only through perfcounters, which
 * stay off (reading them needs counter zapping across contexts disabled).
 * What KGSL does give every client is a profiling buffer per submit: when the
 * submit is queued to the ringbuffer it stores the always-on counter and the
 * realtime clock, sampled together with interrupts off.  Attach one to a real
 * submit at most once a second, and answer FD_TIMESTAMP from CLOCK_MONOTONIC
 * plus the measured offset.  Until the first sample arrives the offset is 0,
 * i.e. plain CPU time as before.
 */
#define KGSL_TS_CALIB_INTERVAL_NS 1000000000ll
#define KGSL_TS_BUF_SIZE 4096

static int64_t
clock_ns(clockid_t clock)
{
   struct timespec ts;
   clock_gettime(clock, &ts);
   return (int64_t)ts.tv_sec * 1000000000ll + ts.tv_nsec;
}

/* with ts_lock held */
static void
kgsl_ts_calib_collect(struct kgsl_device *kdev)
{
   if (kdev->ts_state != KGSL_TS_CALIB_PENDING)
      return;

   volatile struct kgsl_cmdbatch_profiling_buffer *buf = kdev->ts_buf;
   uint64_t ticks = buf->gpu_ticks_queued;
   if (!ticks) {
      /* not queued to the ringbuffer yet; give up on a sample KGSL never
       * fills (e.g. the submit was dropped) */
      if (os_time_get_nano() - kdev->ts_armed_at >= KGSL_TS_CALIB_INTERVAL_NS)
         kdev->ts_state = KGSL_TS_CALIB_IDLE;
      return;
   }
   /* KGSL stores the wall clock before the ticks */
   __sync_synchronize();

   int64_t rt = (int64_t)buf->wall_clock_s * 1000000000ll + (int64_t)buf->wall_clock_ns;
   int64_t mono = rt - kdev->ts_rt_minus_mono;

   kdev->ts_gpu_minus_mono = (int64_t)fd_ticks_to_ns(ticks) - mono;
   kdev->ts_last_calib = mono;
   kdev->ts_calibrated = true;
   kdev->ts_state = KGSL_TS_CALIB_IDLE;
}

static bool
kgsl_ts_buf_alloc(struct fd_device *dev)
{
   struct kgsl_device *kdev = to_kgsl_device(dev);
   struct kgsl_gpumem_alloc_id req = {
      .size = KGSL_TS_BUF_SIZE,
   };

   if (kgsl_pipe_safe_ioctl(dev->fd, IOCTL_KGSL_GPUMEM_ALLOC_ID, &req))
      return false;

   void *map = os_mmap(0, KGSL_TS_BUF_SIZE, PROT_READ | PROT_WRITE, MAP_SHARED,
                       dev->fd, (uint64_t)req.id << 12);
   if (map == MAP_FAILED) {
      struct kgsl_gpumem_free_id free_req = { .id = req.id };
      kgsl_pipe_safe_ioctl(dev->fd, IOCTL_KGSL_GPUMEM_FREE_ID, &free_req);
      return false;
   }

   kdev->ts_buf_id = req.id;
   kdev->ts_buf_iova = req.gpuaddr;
   kdev->ts_buf = map;
   return true;
}

/* Called before a submit: fills *obj and returns true if this submit should
 * carry the profiling buffer.
 */
bool
kgsl_ts_calib_arm(struct fd_pipe *pipe, struct kgsl_command_object *obj)
{
   struct kgsl_device *kdev = to_kgsl_device(pipe->dev);
   bool arm = false;

   /* CP writes from a secure context to this non-secure buffer would be
    * blocked (and fault): calibrate on normal contexts only.
    */
   if (to_kgsl_pipe(pipe)->secure)
      return false;

   simple_mtx_lock(&kdev->ts_lock);
   kgsl_ts_calib_collect(kdev);
   if (kdev->ts_state == KGSL_TS_CALIB_IDLE &&
       (!kdev->ts_calibrated ||
        os_time_get_nano() - kdev->ts_last_calib >= KGSL_TS_CALIB_INTERVAL_NS)) {
      if (!kdev->ts_buf && !kgsl_ts_buf_alloc(pipe->dev)) {
         kdev->ts_state = KGSL_TS_CALIB_DISABLED;
      } else {
         memset((void *)kdev->ts_buf, 0, sizeof(*kdev->ts_buf));
         *obj = (struct kgsl_command_object) {
            .offset = 0,
            .gpuaddr = kdev->ts_buf_iova,
            .size = sizeof(struct kgsl_cmdbatch_profiling_buffer),
            .flags = KGSL_OBJLIST_MEMOBJ | KGSL_OBJLIST_PROFILE,
            .id = kdev->ts_buf_id,
         };
         kdev->ts_state = KGSL_TS_CALIB_ARMED;
         arm = true;
      }
   }
   simple_mtx_unlock(&kdev->ts_lock);

   return arm;
}

/* Called after a submit that carried the profiling buffer. */
void
kgsl_ts_calib_submitted(struct fd_pipe *pipe, bool ok, int error)
{
   struct kgsl_device *kdev = to_kgsl_device(pipe->dev);

   simple_mtx_lock(&kdev->ts_lock);
   assert(kdev->ts_state == KGSL_TS_CALIB_ARMED);
   if (ok) {
      int64_t mono = clock_ns(CLOCK_MONOTONIC);
      int64_t rt = clock_ns(CLOCK_REALTIME);
      kdev->ts_rt_minus_mono = rt - mono;
      kdev->ts_armed_at = mono;
      kdev->ts_state = KGSL_TS_CALIB_PENDING;
   } else {
      /* a KGSL that rejects the profiling buffer: stop asking */
      kdev->ts_state = error == EINVAL ? KGSL_TS_CALIB_DISABLED : KGSL_TS_CALIB_IDLE;
   }
   simple_mtx_unlock(&kdev->ts_lock);
}

void
kgsl_ts_calib_fini(struct fd_device *dev)
{
   struct kgsl_device *kdev = to_kgsl_device(dev);

   if (!kdev->ts_buf)
      return;

   /* KGSL holds its own reference while a profiled submit is in flight */
   os_munmap((void *)kdev->ts_buf, KGSL_TS_BUF_SIZE);
   struct kgsl_gpumem_free_id req = { .id = kdev->ts_buf_id };
   kgsl_pipe_safe_ioctl(dev->fd, IOCTL_KGSL_GPUMEM_FREE_ID, &req);
   kdev->ts_buf = NULL;
}

static uint64_t
kgsl_ns_to_ticks(uint64_t ns)
{
   /* 19.2 MHz: 12 ticks per 625 ns, without overflowing */
   return (ns / 625) * 12 + (ns % 625) * 12 / 625;
}

static uint64_t
kgsl_gpu_timestamp(struct fd_pipe *pipe)
{
   struct kgsl_device *kdev = to_kgsl_device(pipe->dev);

   simple_mtx_lock(&kdev->ts_lock);
   kgsl_ts_calib_collect(kdev);
   int64_t offset = kdev->ts_calibrated ? kdev->ts_gpu_minus_mono : 0;
   simple_mtx_unlock(&kdev->ts_lock);

   int64_t ns = os_time_get_nano() + offset;
   return kgsl_ns_to_ticks(ns > 0 ? ns : 0);
}

/* KGSL has no "read the GPU clock" call, and on a6xx its always-on counter is
 * not the CPU timer and restarts at 0 whenever the GPU powers up. A tiny
 * profiled submission gets the always-on tick and CLOCK_REALTIME sampled
 * together (IRQs off) when KGSL queues it (KGSL_CMDBATCH_PROFILING_KTIME would
 * give local_clock(), not a userspace clock); extrapolate that pair to now
 * (both count the 19.2 MHz XO, and the GPU stays powered across this).
 * Uses its own context so the pipe's context and fences are untouched.
 */
static int
kgsl_pipe_timestamp_sync(struct kgsl_pipe *kgsl_pipe, uint64_t *value)
{
    struct fd_device *dev = kgsl_pipe->base.dev;
    int ret = -1;

    simple_mtx_lock(&kgsl_pipe->sync_lock);

    if (kgsl_pipe->sync_broken)
        goto out;

    if (!kgsl_pipe->sync_bo) {
        struct kgsl_drawctxt_create req = { .flags = KGSL_PIPE_CTX_FLAGS };
        if (kgsl_pipe_safe_ioctl(dev->fd, IOCTL_KGSL_DRAWCTXT_CREATE, &req)) {
            kgsl_pipe->sync_broken = true;
            goto out;
        }
        kgsl_pipe->sync_ctx_id = req.drawctxt_id;
        /* NOSYNC keeps it out of the BO cache: the pipe can be destroyed with the cache lock held */
        kgsl_pipe->sync_bo = fd_bo_new(dev, 4096, FD_BO_CACHED_COHERENT | _FD_BO_NOSYNC, "kgsl-ts");
        if (!kgsl_pipe->sync_bo || !fd_bo_map(kgsl_pipe->sync_bo)) {
            struct kgsl_drawctxt_destroy destroy = { .drawctxt_id = req.drawctxt_id };
            kgsl_pipe_safe_ioctl(dev->fd, IOCTL_KGSL_DRAWCTXT_DESTROY, &destroy);
            if (kgsl_pipe->sync_bo)
                fd_bo_del(kgsl_pipe->sync_bo);
            kgsl_pipe->sync_bo = NULL;
            kgsl_pipe->sync_broken = true;
            goto out;
        }
        /* pkt7 CP_NOP, no payload */
        ((uint32_t *)fd_bo_map(kgsl_pipe->sync_bo))[0] = 0x70108000;
    }

    /* An earlier submit that timed out may still write the profiling buffer:
     * don't reuse it until that one has retired.
     */
    if (kgsl_pipe->sync_pending_ts) {
        struct kgsl_device_waittimestamp_ctxtid wait = {
            .context_id = kgsl_pipe->sync_ctx_id,
            .timestamp = kgsl_pipe->sync_pending_ts,
            .timeout = 0,
        };
        if (kgsl_pipe_safe_ioctl(dev->fd, IOCTL_KGSL_DEVICE_WAITTIMESTAMP_CTXTID, &wait))
            goto out;
        kgsl_pipe->sync_pending_ts = 0;
    }

    struct fd_bo *bo = kgsl_pipe->sync_bo;
    const uint32_t prof_off = 64;
    struct kgsl_cmdbatch_profiling_buffer *prof =
        (struct kgsl_cmdbatch_profiling_buffer *)((char *)fd_bo_map(bo) + prof_off);
    memset(prof, 0, sizeof(*prof));

    struct kgsl_command_object cmd = {
        .gpuaddr = bo->iova,
        .size = 4,
        .flags = KGSL_CMDLIST_IB,
        .id = bo->handle,
    };
    struct kgsl_command_object obj = {
        .offset = prof_off,
        .gpuaddr = bo->iova,
        .size = sizeof(*prof),
        .flags = KGSL_OBJLIST_MEMOBJ | KGSL_OBJLIST_PROFILE,
        .id = bo->handle,
    };
    struct kgsl_gpu_command submit = {
        .flags = KGSL_CMDBATCH_PROFILING,
        .cmdlist = (uintptr_t)&cmd,
        .cmdsize = sizeof(cmd),
        .numcmds = 1,
        .objlist = (uintptr_t)&obj,
        .objsize = sizeof(obj),
        .numobjs = 1,
        .context_id = kgsl_pipe->sync_ctx_id,
    };
    if (kgsl_pipe_safe_ioctl(dev->fd, IOCTL_KGSL_GPU_COMMAND, &submit)) {
        ERROR_MSG("timestamp submit failed: %s", strerror(errno));
        if (errno == EINVAL)
            kgsl_pipe->sync_broken = true;
        goto out;
    }
    kgsl_pipe->sync_pending_ts = submit.timestamp;

    struct kgsl_device_waittimestamp_ctxtid wait = {
        .context_id = kgsl_pipe->sync_ctx_id,
        .timestamp = submit.timestamp,
        .timeout = 1000,
    };
    if (kgsl_pipe_safe_ioctl(dev->fd, IOCTL_KGSL_DEVICE_WAITTIMESTAMP_CTXTID, &wait)) {
        ERROR_MSG("timestamp wait failed: %s", strerror(errno));
        goto out;
    }
    kgsl_pipe->sync_pending_ts = 0;
    if (!prof->gpu_ticks_queued) {
        ERROR_MSG("timestamp submit has no profiling data");
        goto out;
    }

    /* shortcut: a CLOCK_REALTIME step (network time) between KGSL's sample
     * and this read shifts one sync by the step; rare, and the next sync
     * corrects it.
     */
    struct timespec now;
    clock_gettime(CLOCK_REALTIME, &now);
    int64_t since_ns = (now.tv_sec - (int64_t)prof->wall_clock_s) * 1000000000ll +
                       (now.tv_nsec - (int64_t)prof->wall_clock_ns);
    /* ns -> 19.2 MHz ticks */
    *value = prof->gpu_ticks_queued + since_ns * 192 / 10000;
    ret = 0;

out:
    simple_mtx_unlock(&kgsl_pipe->sync_lock);
    return ret;
}

static int
kgsl_pipe_get_param(struct fd_pipe *pipe, enum fd_param_id param,
                    uint64_t *value)
{
   struct kgsl_pipe *kgsl_pipe = to_kgsl_pipe(pipe);
   switch (param) {
   case FD_DEVICE_ID:
   case FD_GPU_ID:
      *value = kgsl_pipe->dev_id.gpu_id;
      return 0;
   case FD_GMEM_SIZE:
      *value = kgsl_pipe->gmem_size;
      return 0;
   case FD_GMEM_BASE:
      *value = kgsl_pipe->gmem_base;
      return 0;
   case FD_CHIP_ID:
      *value = kgsl_pipe->dev_id.chip_id;
      return 0;
   case FD_NR_PRIORITIES:
      /* Take from kgsl kmd source code, if device is a4xx or newer
       * it has KGSL_PRIORITY_MAX_RB_LEVELS=4 priorities otherwise it just has one.
       * https://android.googlesource.com/kernel/msm/+/refs/tags/android-13.0.0_r0.21/drivers/gpu/msm/kgsl.h#56
       */
      *value = kgsl_pipe->dev_id.gpu_id >= 400 ? 4 : 1;
      return 0;
   case FD_MAX_FREQ: {
      /* freedreno only needs this to be non-zero to expose timer queries
       * (GPU-side timestamps come from CP_ALWAYS_ON_COUNTER, converted at the
       * fixed always-on rate), plus the informational max clock. KGSL has no
       * property for it; apps cannot read the sysfs node under SELinux.
       */
      FILE *f = fopen("/sys/class/kgsl/kgsl-3d0/max_gpuclk", "r");
      unsigned long long hz = 0;
      if (f) {
         if (fscanf(f, "%llu", &hz) != 1)
            hz = 0;
         fclose(f);
      }
      /* shortcut: unknown clock reported as 1 Hz when sysfs is unreadable,
       * replace with a KGSL query if one becomes available */
      *value = hz ? hz : 1;
      return 0;
   }
   case FD_TIMESTAMP:
      *value = kgsl_gpu_timestamp(pipe);
      return 0;
   case FD_TIMESTAMP_SYNC:
      return kgsl_pipe_timestamp_sync(kgsl_pipe, value);
   case FD_CTX_FAULTS: {
      enum fd_reset_status st;
      if (!kgsl_reset_status(pipe, &st)) {
         if (st == FD_RESET_GUILTY) {
            kgsl_pipe->ctx_faults++;
            kgsl_pipe->global_faults++;
         } else if (st == FD_RESET_INNOCENT || st == FD_RESET_UNKNOWN) {
            kgsl_pipe->global_faults++;
         }
      }
      *value = kgsl_pipe->ctx_faults;
      return 0;
   }
   case FD_GLOBAL_FAULTS:
      *value = kgsl_pipe->global_faults;
      return 0;
   case FD_PROTECTED:
      *value = kgsl_protected_supported(pipe->dev);
      return 0;
   default:
      ERROR_MSG("invalid param id: %d", param);
      return -1;
   }
}

static int
kgsl_pipe_set_param(struct fd_pipe *pipe, uint32_t param, uint64_t value)
{
    struct kgsl_pipe *kgsl_pipe = to_kgsl_pipe(pipe);

    if (param == FD_PROTECTED && value && !kgsl_pipe->secure) {
        /* Swap the context for a secure one: only valid before any submit,
         * KGSL switches the GPU to secure mode for its command batches. */
        struct kgsl_drawctxt_create req = {
            .flags = KGSL_PIPE_CTX_FLAGS | KGSL_CONTEXT_SECURE,
        };
        if (kgsl_pipe_safe_ioctl(pipe->dev->fd, IOCTL_KGSL_DRAWCTXT_CREATE, &req))
            return -1;

        struct kgsl_drawctxt_destroy destroy = {
            .drawctxt_id = kgsl_pipe->queue_id,
        };
        kgsl_pipe_safe_ioctl(pipe->dev->fd, IOCTL_KGSL_DRAWCTXT_DESTROY, &destroy);

        kgsl_pipe->queue_id = req.drawctxt_id;
        kgsl_pipe->secure = true;
        return 0;
    }

    if (param == FD_PERF_MAX && value) {
        /* As the vendor OpenCL driver does: a context flagged PWR_CONSTRAINT
         * with a "max power level" constraint, so KGSL raises the GPU (and
         * bus) to the top level while this context's submits are in flight
         * instead of waiting for DCVS to ramp up on short compute bursts.
         * Only valid before any submit (replaces the context). */
        struct kgsl_drawctxt_create req = {
            .flags = KGSL_PIPE_CTX_FLAGS | KGSL_CONTEXT_PWR_CONSTRAINT |
                     (kgsl_pipe->secure ? KGSL_CONTEXT_SECURE : 0),
        };
        if (kgsl_pipe_safe_ioctl(pipe->dev->fd, IOCTL_KGSL_DRAWCTXT_CREATE, &req))
            return -1;

        struct kgsl_device_constraint_pwrlevel level = {
            .level = KGSL_CONSTRAINT_PWR_MAX,
        };
        struct kgsl_device_constraint constraint = {
            .type = KGSL_CONSTRAINT_PWRLEVEL,
            .context_id = req.drawctxt_id,
            .data = &level,
            .size = sizeof(level),
        };
        struct kgsl_device_getproperty prop = {
            .type = KGSL_PROP_PWR_CONSTRAINT,
            .value = &constraint,
            .sizebytes = sizeof(constraint),
        };
        if (kgsl_pipe_safe_ioctl(pipe->dev->fd, IOCTL_KGSL_SETPROPERTY, &prop)) {
            struct kgsl_drawctxt_destroy destroy = { .drawctxt_id = req.drawctxt_id };
            kgsl_pipe_safe_ioctl(pipe->dev->fd, IOCTL_KGSL_DRAWCTXT_DESTROY, &destroy);
            return -1;
        }

        struct kgsl_drawctxt_destroy destroy = {
            .drawctxt_id = kgsl_pipe->queue_id,
        };
        kgsl_pipe_safe_ioctl(pipe->dev->fd, IOCTL_KGSL_DRAWCTXT_DESTROY, &destroy);
        kgsl_pipe->queue_id = req.drawctxt_id;
        return 0;
    }

    ERROR_MSG("kgsl_pipe_set_param: unsupported param %u", param);
    return -1;
}

static int
kgsl_pipe_wait(struct fd_pipe *pipe, const struct fd_fence *fence, uint64_t timeout)
{
    struct kgsl_pipe *kgsl_pipe = to_kgsl_pipe(pipe);
    /* fd_pipe_wait_timeout() is in ns, KGSL takes ms (UINT32_MAX ~ forever) */
    /* DIV_ROUND_UP would wrap for the ~0 "wait forever" timeout */
    uint64_t timeout_ms = timeout >= (uint64_t)UINT32_MAX * 1000000 ?
                          UINT32_MAX : DIV_ROUND_UP(timeout, 1000000);
    return wait_timestamp_safe(pipe->dev->fd, kgsl_pipe->queue_id, fence->kfence, timeout_ms);
}

static void
kgsl_pipe_destroy(struct fd_pipe *pipe)
{
    struct kgsl_pipe *kgsl_pipe = to_kgsl_pipe(pipe);
    struct kgsl_drawctxt_destroy req = {
        .drawctxt_id = kgsl_pipe->queue_id,
    };

    fd_pipe_sp_ringpool_fini(pipe);
    kgsl_pipe_safe_ioctl(pipe->dev->fd, IOCTL_KGSL_DRAWCTXT_DESTROY, &req);
    if (kgsl_pipe->sync_bo) {
        if (kgsl_pipe->sync_pending_ts) {
            struct kgsl_device_waittimestamp_ctxtid wait = {
                .context_id = kgsl_pipe->sync_ctx_id,
                .timestamp = kgsl_pipe->sync_pending_ts,
                .timeout = 1000,
            };
            kgsl_pipe_safe_ioctl(pipe->dev->fd, IOCTL_KGSL_DEVICE_WAITTIMESTAMP_CTXTID, &wait);
        }
        struct kgsl_drawctxt_destroy ts_req = { .drawctxt_id = kgsl_pipe->sync_ctx_id };
        kgsl_pipe_safe_ioctl(pipe->dev->fd, IOCTL_KGSL_DRAWCTXT_DESTROY, &ts_req);
        fd_bo_del(kgsl_pipe->sync_bo);
    }
    simple_mtx_destroy(&kgsl_pipe->sync_lock);
    free(kgsl_pipe);
}

static int
kgsl_reset_status(struct fd_pipe *pipe, enum fd_reset_status *status)
{
    struct kgsl_pipe *kgsl_pipe = to_kgsl_pipe(pipe);
    uint32_t value = kgsl_pipe->queue_id;
    int ret = kgsl_get_prop(pipe->dev->fd, KGSL_PROP_GPU_RESET_STAT, &value, sizeof(value));

    if (!ret) {
        switch (value) {
        case KGSL_CTX_STAT_NO_ERROR:
            *status = FD_RESET_NO_ERROR;
            break;
        case KGSL_CTX_STAT_GUILTY_CONTEXT_RESET_EXT:
            *status = FD_RESET_GUILTY;
            break;
        case KGSL_CTX_STAT_INNOCENT_CONTEXT_RESET_EXT:
            *status = FD_RESET_INNOCENT;
            break;
        case KGSL_CTX_STAT_UNKNOWN_CONTEXT_RESET_EXT:
        default:
            *status = FD_RESET_UNKNOWN;
            break;
        }
    }

    return ret;
}

static const struct fd_pipe_funcs pipe_funcs = {
    .ringbuffer_new_object = fd_ringbuffer_sp_new_object,
    .submit_new = kgsl_submit_sp_new,
    .reset_status = kgsl_reset_status,
    .flush = fd_pipe_sp_flush,
    .wait = kgsl_pipe_wait,
    .get_param = kgsl_pipe_get_param,
    .set_param = kgsl_pipe_set_param,
    .destroy = kgsl_pipe_destroy,
};

struct fd_pipe *kgsl_pipe_new(struct fd_device *dev, enum fd_pipe_id id,
                              uint32_t prio)
{
    struct kgsl_pipe *kgsl_pipe = NULL;
    struct fd_pipe *pipe = NULL;
    kgsl_pipe = calloc(1, sizeof(*kgsl_pipe));
    if (!kgsl_pipe) {
        ERROR_MSG("allocation failed");
        goto fail;
    }

    pipe = &kgsl_pipe->base;
    pipe->dev = dev;
    pipe->funcs = &pipe_funcs;
    simple_mtx_init(&kgsl_pipe->sync_lock, mtx_plain);

    struct kgsl_devinfo info;
    if(kgsl_get_prop(dev->fd, KGSL_PROP_DEVICE_INFO, &info, sizeof(info)))
        goto fail;

    uint64_t gmem_iova;
    if(kgsl_get_prop(dev->fd, KGSL_PROP_UCHE_GMEM_VADDR, &gmem_iova, sizeof(gmem_iova)))
        goto fail;

    kgsl_pipe->dev_id.gpu_id =
        ((info.chip_id >> 24) & 0xff) * 100 +
        ((info.chip_id >> 16) & 0xff) * 10 +
        ((info.chip_id >>  8) & 0xff);

    kgsl_pipe->dev_id.chip_id = info.chip_id;
    kgsl_pipe->gmem_size = info.gmem_sizebytes;
    kgsl_pipe->gmem_base = gmem_iova;

    struct kgsl_drawctxt_create req = {
        .flags = KGSL_PIPE_CTX_FLAGS,
    };

    int ret = kgsl_pipe_safe_ioctl(dev->fd, IOCTL_KGSL_DRAWCTXT_CREATE, &req);
    if(ret)
        goto fail;

    kgsl_pipe->queue_id = req.drawctxt_id;

    fd_pipe_sp_ringpool_init(pipe);

    return pipe;
fail:
    if (pipe)
        fd_pipe_del(pipe);
    return NULL;
}
