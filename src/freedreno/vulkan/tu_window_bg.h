/*
 * SPDX-License-Identifier: MIT
 */

#ifndef TU_WINDOW_BG_H
#define TU_WINDOW_BG_H

#include "tu_common.h"

#define TU_WINDOW_BG_MAX_ATTACHMENTS 4
#define TU_WINDOW_BG_MAX_IMAGES 4

/* Device state: the window background that was kept last. */
struct tu_window_bg
{
   mtx_t mutex;
   /* One per window size/format. Freed with the device, because command buffers
    * that use an old one can still be pending.
    */
   VkImage images[TU_WINDOW_BG_MAX_IMAGES];
   VkDeviceMemory memory[TU_WINDOW_BG_MAX_IMAGES];
   unsigned image_count;
   VkImage valid;
};

/* Command buffer state: a render pass whose background can be kept. */
struct tu_window_bg_pass
{
   VkRenderPass keep_pass; /* VK_NULL_HANDLE if there is nothing to do */
   VkFramebuffer framebuffer;
   VkRect2D render_area;
   uint32_t view_count; /* 0 if the framebuffer has the views */
   VkImageView views[TU_WINDOW_BG_MAX_ATTACHMENTS];
   VkImage window;
};

void
tu_window_bg_init(struct tu_device *dev);

void
tu_window_bg_finish(struct tu_device *dev);

void
tu_window_bg_create_pass(struct tu_device *dev,
                         const VkRenderPassCreateInfo2 *info,
                         const VkAllocationCallbacks *alloc,
                         struct tu_render_pass *pass);

bool
tu_window_bg_begin(struct tu_cmd_buffer *cmd,
                   const VkRenderPassBeginInfo *begin);

void
tu_window_bg_save(struct tu_cmd_buffer *cmd,
                  uint32_t attachment_count,
                  const VkClearAttachment *attachments,
                  uint32_t rect_count,
                  const VkClearRect *rects);

#endif
