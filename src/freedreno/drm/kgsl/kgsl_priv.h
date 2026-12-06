#ifndef KGSL_PRIV_H
#define KGSL_PRIV_H

#ifndef __user
#define __user
#endif

#include "freedreno_priv.h"

/* TODO the KGSL kernel interface should probably be moved */
/* into someplace common that both turnip and freedreno can use */
#include "../../vulkan/msm_kgsl.h"

int kgsl_get_prop(int fd, unsigned int type, void *value, size_t size);

/* Calibration of CPU time against the GPU's always-on counter, see
 * kgsl_ts_calib_*() in kgsl_pipe.c.
 */
enum kgsl_ts_calib_state {
    KGSL_TS_CALIB_IDLE,
    KGSL_TS_CALIB_ARMED,    /* attached to a submit being issued */
    KGSL_TS_CALIB_PENDING,  /* submitted, KGSL fills the buffer when queued */
    KGSL_TS_CALIB_DISABLED,
};

struct kgsl_device {
    struct fd_device base;
    int protected_support; /* 0 = not probed, 1 = no, 2 = yes */

    simple_mtx_t ts_lock;
    enum kgsl_ts_calib_state ts_state;
    uint32_t ts_buf_id;     /* KGSL id of the profiling buffer, 0: none yet */
    uint64_t ts_buf_iova;
    struct kgsl_cmdbatch_profiling_buffer *ts_buf;
    int64_t ts_rt_minus_mono;   /* CLOCK_REALTIME - CLOCK_MONOTONIC at submit */
    int64_t ts_armed_at;        /* CLOCK_MONOTONIC ns of the pending submit */
    int64_t ts_last_calib;      /* CLOCK_MONOTONIC ns of the last sample */
    int64_t ts_gpu_minus_mono;  /* always-on counter (ns) - CLOCK_MONOTONIC */
    bool ts_calibrated;
};
FD_DEFINE_CAST(fd_device, kgsl_device);

struct fd_device *kgsl_device_new(int fd);
static void kgsl_device_destroy(struct fd_device *dev);

struct kgsl_pipe {
    struct fd_pipe base;

    struct fd_dev_id dev_id;

    uint32_t gmem_size;
    uint64_t gmem_base;
    uint32_t queue_id;
    bool secure; /* queue_id is a KGSL_CONTEXT_SECURE context */
    /* KGSL only reports the worst reset since the last query; keep counts for
     * FD_CTX_FAULTS / FD_GLOBAL_FAULTS. */
    uint64_t ctx_faults, global_faults;
    /* FD_TIMESTAMP_SYNC: own context + NOP IB / profiling buffer, made on first use */
    simple_mtx_t sync_lock;
    uint32_t sync_ctx_id;
    struct fd_bo *sync_bo;
    uint32_t sync_pending_ts; /* last sync submit, 0 once retired */
    bool sync_broken;         /* KGSL refused the context or profiling: stop asking */
};
FD_DEFINE_CAST(fd_pipe, kgsl_pipe);

struct fd_pipe *kgsl_pipe_new(struct fd_device *dev, enum fd_pipe_id id,
                              uint32_t prio);
int kgsl_pipe_safe_ioctl(int fd, unsigned long request, void *arg);
struct fd_submit *kgsl_submit_sp_new(struct fd_pipe *pipe);

bool kgsl_ts_calib_arm(struct fd_pipe *pipe, struct kgsl_command_object *obj);
void kgsl_ts_calib_submitted(struct fd_pipe *pipe, bool ok, int error);
void kgsl_ts_calib_fini(struct fd_device *dev);

struct kgsl_bo {
    struct fd_bo base;
    const char *name;
    uint64_t iova;
    uint32_t queue_id;
    int import_fd; // fd for imported buffers
    bool secure; // KGSL_MEMFLAGS_SECURE: never CPU mapped
    bool svm; // kgsl_bo_new_at: the CPU range at iova belongs to the frontend, never unmapped here

    enum {
        KGSL_BO_NATIVE,
        KGSL_BO_IMPORT,
    } bo_type;
};
FD_DEFINE_CAST(fd_bo, kgsl_bo);

struct fd_bo *kgsl_bo_new(struct fd_device *dev, uint32_t size, uint32_t flags);
struct fd_bo *kgsl_bo_new_at(struct fd_device *dev, uint32_t size, uint64_t iova);
struct fd_bo *kgsl_bo_from_dmabuf(struct fd_device *dev, int fd);
void kgsl_bo_sync_for_gpu(struct fd_bo *bo);
struct fd_bo *kgsl_bo_from_dmabuf_secure(struct fd_device *dev, int fd);
struct fd_bo *kgsl_bo_from_handle(struct fd_device *dev, uint32_t size, uint32_t handle);
void kgsl_bo_close_handle(struct fd_bo *bo);

#endif
