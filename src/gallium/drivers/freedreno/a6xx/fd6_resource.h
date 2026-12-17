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

/* The LRZ buffer is sized for the sample count of the depth texture, but with
 * EXT_multisampled_render_to_texture we render with more samples than that and
 * the hw would write past the end of it.
 *
 * shortcut: no LRZ for such passes, size LRZ by pfb->samples if it costs fps.
 */
static inline bool
fd6_lrz_samples_match(const struct pipe_framebuffer_state *pfb)
{
   return MAX2(pfb->zsbuf.texture->nr_samples, 1) == MAX2(pfb->samples, 1);
}

template <chip CHIP>
void fd6_resource_screen_init(struct pipe_screen *pscreen);

#endif /* FD6_RESOURCE_H_ */
