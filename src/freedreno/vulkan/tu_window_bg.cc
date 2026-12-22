/*
 * SPDX-License-Identifier: MIT
 *
 * CODM draws a menu background once and expects it to stay in the window, but
 * starts the following frames with LOAD_OP_DONT_CARE. With anti-aliasing on it
 * keeps the background in an image of its own; do the same for it here:
 * - color clear, a few draws, depth/stencil clear (the UI follows): end the
 *   render pass, keep a copy of the window, go on in a pass that loads color
 * - LOAD_OP_DONT_CARE: put the copy back and load it
 *
 * Without a copy the window is cleared to black (tu_dont_care_as_clear). The
 * OpenGL version of this is update_window_background() in st_cb_clear.c.
 */

#include "tu_window_bg.h"

#include "tu_cmd_buffer.h"
#include "tu_device.h"
#include "tu_image.h"
#include "tu_pass.h"
#include "tu_util.h"

/* shortcut: 3D scenes (many draws) are not kept, the copy would cost time in
 * every frame of a match. Raise the limit if such a page turns black.
 */
#define MAX_BACKGROUND_DRAWS 16

void
tu_window_bg_init(struct tu_device *dev)
{
   mtx_init(&dev->window_bg.mutex, mtx_plain);
}

void
tu_window_bg_finish(struct tu_device *dev)
{
   const struct vk_device_dispatch_table *disp = &dev->vk.dispatch_table;
   struct tu_window_bg *bg = &dev->window_bg;

   for (unsigned i = 0; i < bg->image_count; i++) {
      disp->DestroyImage(tu_device_to_handle(dev), bg->images[i], NULL);
      disp->FreeMemory(tu_device_to_handle(dev), bg->memory[i], NULL);
   }
   mtx_destroy(&bg->mutex);
}

/* Adds pass->keep_pass: the same pass, but it loads the window color. */
void
tu_window_bg_create_pass(struct tu_device *dev,
                         const VkRenderPassCreateInfo2 *info,
                         const VkAllocationCallbacks *alloc,
                         struct tu_render_pass *pass)
{
   if (info->flags || info->subpassCount != 1 ||
       info->attachmentCount > TU_WINDOW_BG_MAX_ATTACHMENTS)
      return;

   const VkSubpassDescription2 *subpass = &info->pSubpasses[0];
   if (subpass->viewMask || subpass->colorAttachmentCount != 1 ||
       subpass->pResolveAttachments ||
       subpass->pColorAttachments[0].attachment == VK_ATTACHMENT_UNUSED ||
       vk_find_struct_const(subpass->pNext, MULTISAMPLED_RENDER_TO_SINGLE_SAMPLED_INFO_EXT) ||
       vk_find_struct_const(subpass->pNext, SUBPASS_DESCRIPTION_DEPTH_STENCIL_RESOLVE))
      return;

   const uint32_t color = subpass->pColorAttachments[0].attachment;
   const VkAttachmentDescription2 *desc = &info->pAttachments[color];
   const bool clear = desc->loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR;
   if (desc->samples != VK_SAMPLE_COUNT_1_BIT ||
       desc->storeOp != VK_ATTACHMENT_STORE_OP_STORE ||
       (!clear && desc->loadOp != VK_ATTACHMENT_LOAD_OP_DONT_CARE))
      return;

   VkAttachmentDescription2 atts[TU_WINDOW_BG_MAX_ATTACHMENTS];
   for (uint32_t i = 0; i < info->attachmentCount; i++) {
      atts[i] = info->pAttachments[i];
      if (i == color) {
         atts[i].loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
         atts[i].initialLayout = subpass->pColorAttachments[0].layout;
      } else if (clear) {
         /* the pass goes on with a clear of all depth and stencil */
         atts[i].loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
         atts[i].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
      }
   }

   VkRenderPassCreateInfo2 keep = *info;
   keep.pAttachments = atts;
   if (dev->vk.dispatch_table.CreateRenderPass2(
          tu_device_to_handle(dev), &keep, alloc, &pass->keep_pass) != VK_SUCCESS)
      pass->keep_pass = VK_NULL_HANDLE;
   pass->keep_after_clear = clear;
}

static bool
same_size(const struct tu_image *a, const struct tu_image *b)
{
   return a->vk.format == b->vk.format &&
          a->vk.extent.width == b->vk.extent.width &&
          a->vk.extent.height == b->vk.extent.height;
}

static void
copy_image(struct tu_cmd_buffer *cmd, VkImage src, VkImage dst, bool init_dst)
{
   const struct vk_device_dispatch_table *disp = &cmd->device->vk.dispatch_table;
   VkCommandBuffer handle = tu_cmd_buffer_to_handle(cmd);
   VK_FROM_HANDLE(tu_image, image, src);

   const VkMemoryBarrier2 memory = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
      .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
      .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
   };
   const VkImageMemoryBarrier2 init = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
      .dstAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
      .newLayout = VK_IMAGE_LAYOUT_GENERAL,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .image = dst,
      .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
   };
   VkDependencyInfo dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &memory,
      .imageMemoryBarrierCount = init_dst ? 1u : 0u,
      .pImageMemoryBarriers = &init,
   };
   disp->CmdPipelineBarrier2(handle, &dep);

   const VkImageCopy2 region = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_COPY_2,
      .srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
      .dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
      .extent = image->vk.extent,
   };
   /* Turnip ignores the layouts here. */
   const VkCopyImageInfo2 copy = {
      .sType = VK_STRUCTURE_TYPE_COPY_IMAGE_INFO_2,
      .srcImage = src,
      .srcImageLayout = VK_IMAGE_LAYOUT_GENERAL,
      .dstImage = dst,
      .dstImageLayout = VK_IMAGE_LAYOUT_GENERAL,
      .regionCount = 1,
      .pRegions = &region,
   };
   disp->CmdCopyImage2(handle, &copy);

   dep.imageMemoryBarrierCount = 0;
   disp->CmdPipelineBarrier2(handle, &dep);
}

/* Returns true if the pass has to be replaced by its keep_pass. */
bool
tu_window_bg_begin(struct tu_cmd_buffer *cmd,
                   const VkRenderPassBeginInfo *begin)
{
   VK_FROM_HANDLE(tu_render_pass, pass, begin->renderPass);
   VK_FROM_HANDLE(tu_framebuffer, fb, begin->framebuffer);
   struct tu_window_bg *bg = &cmd->device->window_bg;
   struct tu_window_bg_pass *state = &cmd->state.window_bg;

   state->keep_pass = VK_NULL_HANDLE;
   if (!pass->keep_pass || cmd->vk.level != VK_COMMAND_BUFFER_LEVEL_PRIMARY)
      return false;

   const VkRenderPassAttachmentBeginInfo *views = NULL;
   vk_foreach_struct_const(sType, ext, begin->pNext) {
      if (sType != VK_STRUCTURE_TYPE_RENDER_PASS_ATTACHMENT_BEGIN_INFO)
         return false;
      views = (const VkRenderPassAttachmentBeginInfo *) ext;
   }

   const uint32_t color = pass->subpasses[0].color_attachments[0].attachment;
   const struct tu_image_view *view =
      views ? tu_image_view_from_handle(views->pAttachments[color])
            : fb->attachments[color];
   struct tu_image *window = view->image;
   if (!vk_image_is_android_native_buffer(&window->vk) &&
       !vk_image_is_android_native_buffer_alias(&window->vk))
      return false;

   const VkRect2D *area = &begin->renderArea;
   if (area->offset.x || area->offset.y ||
       area->extent.width != window->vk.extent.width ||
       area->extent.height != window->vk.extent.height)
      return false;

   if (pass->keep_after_clear) {
      mtx_lock(&bg->mutex);
      bg->valid = VK_NULL_HANDLE;
      mtx_unlock(&bg->mutex);

      state->keep_pass = pass->keep_pass;
      state->framebuffer = begin->framebuffer;
      state->render_area = *area;
      state->view_count = views ? views->attachmentCount : 0;
      for (uint32_t i = 0; i < state->view_count; i++)
         state->views[i] = views->pAttachments[i];
      state->window = tu_image_to_handle(window);
      return false;
   }

   mtx_lock(&bg->mutex);
   VkImage kept = bg->valid;
   mtx_unlock(&bg->mutex);
   if (!kept || !same_size(tu_image_from_handle(kept), window))
      return false;

   tu_dbg_log("WINDOW_BG restore cmd=%p window=%p", cmd, window);
   copy_image(cmd, kept, tu_image_to_handle(window), false);
   return true;
}

static VkImage
get_copy(struct tu_device *dev, const struct tu_image *window)
{
   const struct vk_device_dispatch_table *disp = &dev->vk.dispatch_table;
   VkDevice handle = tu_device_to_handle(dev);
   struct tu_window_bg *bg = &dev->window_bg;

   for (unsigned i = 0; i < bg->image_count; i++) {
      if (same_size(tu_image_from_handle(bg->images[i]), window))
         return bg->images[i];
   }
   if (bg->image_count == TU_WINDOW_BG_MAX_IMAGES)
      return VK_NULL_HANDLE;

   const VkImageCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = window->vk.format,
      .extent = window->vk.extent,
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
   };
   VkImage image;
   if (disp->CreateImage(handle, &info, NULL, &image) != VK_SUCCESS)
      return VK_NULL_HANDLE;

   const VkImageMemoryRequirementsInfo2 req_info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_REQUIREMENTS_INFO_2,
      .image = image,
   };
   VkMemoryRequirements2 req = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2,
   };
   disp->GetImageMemoryRequirements2(handle, &req_info, &req);

   const VkMemoryAllocateInfo alloc = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = req.memoryRequirements.size,
      .memoryTypeIndex = (uint32_t) ffs(req.memoryRequirements.memoryTypeBits) - 1,
   };
   VkDeviceMemory memory;
   if (disp->AllocateMemory(handle, &alloc, NULL, &memory) != VK_SUCCESS) {
      disp->DestroyImage(handle, image, NULL);
      return VK_NULL_HANDLE;
   }

   const VkBindImageMemoryInfo bind = {
      .sType = VK_STRUCTURE_TYPE_BIND_IMAGE_MEMORY_INFO,
      .image = image,
      .memory = memory,
   };
   if (disp->BindImageMemory2(handle, 1, &bind) != VK_SUCCESS) {
      disp->DestroyImage(handle, image, NULL);
      disp->FreeMemory(handle, memory, NULL);
      return VK_NULL_HANDLE;
   }

   bg->images[bg->image_count] = image;
   bg->memory[bg->image_count++] = memory;
   return image;
}

/* Called for the first vkCmdClearAttachments() of a pass that cleared the
 * window. The clear itself is recorded by the caller afterwards.
 */
void
tu_window_bg_save(struct tu_cmd_buffer *cmd,
                  uint32_t attachment_count,
                  const VkClearAttachment *attachments,
                  uint32_t rect_count,
                  const VkClearRect *rects)
{
   const struct vk_device_dispatch_table *disp = &cmd->device->vk.dispatch_table;
   struct tu_window_bg *bg = &cmd->device->window_bg;
   const struct tu_window_bg_pass state = cmd->state.window_bg;

   VkImageAspectFlags aspects = 0;
   for (uint32_t i = 0; i < attachment_count; i++)
      aspects |= attachments[i].aspectMask;
   if (aspects & VK_IMAGE_ASPECT_COLOR_BIT)
      return;

   cmd->state.window_bg.keep_pass = VK_NULL_HANDLE;

   /* depth and stencil are lost between the passes: all must be cleared */
   const uint32_t ds = cmd->state.subpass->depth_stencil_attachment.attachment;
   const VkRect2D *area = &state.render_area;
   if (ds == VK_ATTACHMENT_UNUSED ||
       vk_format_aspects(cmd->state.pass->attachments[ds].format) & ~aspects ||
       rect_count != 1 || rects[0].rect.offset.x > 0 || rects[0].rect.offset.y > 0 ||
       rects[0].rect.offset.x + rects[0].rect.extent.width < area->extent.width ||
       rects[0].rect.offset.y + rects[0].rect.extent.height < area->extent.height)
      return;

   /* a query cannot span two passes */
   if (cmd->state.rp.drawcall_count > MAX_BACKGROUND_DRAWS ||
       cmd->state.occlusion_query_may_be_running ||
       cmd->state.prim_counters_running || cmd->state.predication_active)
      return;

   mtx_lock(&bg->mutex);
   VkImage copy = get_copy(cmd->device, tu_image_from_handle(state.window));
   bg->valid = copy;
   mtx_unlock(&bg->mutex);
   tu_dbg_log("WINDOW_BG save cmd=%p window=%p draws=%u %s", cmd,
              tu_image_from_handle(state.window), cmd->state.rp.drawcall_count,
              copy ? "ok" : "FAILED");
   if (!copy)
      return;

   VkCommandBuffer handle = tu_cmd_buffer_to_handle(cmd);
   const VkSubpassEndInfo end = { .sType = VK_STRUCTURE_TYPE_SUBPASS_END_INFO };
   disp->CmdEndRenderPass2(handle, &end);

   copy_image(cmd, state.window, copy, true);

   const VkRenderPassAttachmentBeginInfo views = {
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_ATTACHMENT_BEGIN_INFO,
      .attachmentCount = state.view_count,
      .pAttachments = state.views,
   };
   const VkRenderPassBeginInfo begin = {
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
      .pNext = state.view_count ? &views : NULL,
      .renderPass = state.keep_pass,
      .framebuffer = state.framebuffer,
      .renderArea = state.render_area,
   };
   const VkSubpassBeginInfo contents = {
      .sType = VK_STRUCTURE_TYPE_SUBPASS_BEGIN_INFO,
      .contents = VK_SUBPASS_CONTENTS_INLINE,
   };
   disp->CmdBeginRenderPass2(handle, &begin, &contents);
}
