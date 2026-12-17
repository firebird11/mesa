/*
 * Copyright © 2018 Rob Clark <robclark@freedesktop.org>
 * Copyright © 2018 Google, Inc.
 * SPDX-License-Identifier: MIT
 *
 * Authors:
 *    Rob Clark <robclark@freedesktop.org>
 */

#ifndef FD6_RESOURCE_H_
#define FD6_RESOURCE_H_

#include "freedreno_resource.h"

enum fd6_format_status {
   FORMAT_OK,
   DEMOTE_TO_LINEAR,
   DEMOTE_TO_TILED,
};

enum fd6_format_status fd6_check_valid_format(struct fd_resource *rsc,
                                              enum pipe_format format);
void fd6_validate_format(struct fd_context *ctx, struct fd_resource *rsc,
                         enum pipe_format format) assert_dt;

static inline void
fd6_assert_valid_format(struct fd_resource *rsc, enum pipe_format format)
{
   assert(fd6_check_valid_format(rsc, format) == FORMAT_OK);
}

/* The LRZ layout depends on the sample count we render with.  With
 * EXT_multisampled_render_to_texture that is not the sample count of the depth
 * texture, and it can change from pass to pass.  LRZ written with another
 * sample count is not usable, and the hw could write past the end of it.  The
 * same goes for a buffer that another batch has replaced since.
 */
static inline bool
fd6_lrz_usable(const struct fd_batch *batch)
{
   const struct pipe_framebuffer_state *pfb = &batch->framebuffer;
   const struct fd_resource *rsc = fd_resource(pfb->zsbuf.texture);

   return rsc->lrz_samples == MAX2(pfb->samples, 1) &&
          batch->subpass->lrz == rsc->lrz;
}

template <chip CHIP>
bool fd6_lrz_set_samples(struct fd_resource *rsc, unsigned samples);

template <chip CHIP>
void fd6_resource_screen_init(struct pipe_screen *pscreen);

#endif /* FD6_RESOURCE_H_ */
