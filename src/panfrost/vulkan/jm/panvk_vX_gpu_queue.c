/*
 * Copyright © 2021 Collabora Ltd.
 *
 * Derived from tu_device.c which is:
 * Copyright © 2016 Red Hat.
 * Copyright © 2016 Bas Nieuwenhuizen
 * Copyright © 2015 Intel Corporation
 *
 * SPDX-License-Identifier: MIT
 */

#include <errno.h>

#include "genxml/gen_macros.h"

#include "decode.h"

#include "panvk_cmd_buffer.h"
#include "panvk_device.h"
#include "panvk_entrypoints.h"
#include "panvk_event.h"
#include "panvk_image.h"
#include "panvk_image_view.h"
#include "panvk_instance.h"
#include "panvk_physical_device.h"
#include "panvk_priv_bo.h"
#include "panvk_queue.h"

#include "vk_drm_syncobj.h"
#include "vk_framebuffer.h"

#include "util/stack_array.h"

#include "kmod/pan_kmod.h"

#include "drm-uapi/panfrost_drm.h"

static inline struct drm_panfrost_sync_op
panvk_sync_op_from_vk_sync(struct vk_sync *sync, uint64_t value,
                           bool is_signal)
{
   assert(vk_sync_type_is_drm_syncobj(sync->type));
   const struct vk_drm_syncobj *sobj = vk_sync_as_drm_syncobj(sync);
   const bool is_tl = (sync->flags & VK_SYNC_IS_TIMELINE) != 0;

   return (struct drm_panfrost_sync_op){
      .flags = (is_signal ? DRM_PANFROST_SYNC_OP_SIGNAL
                          : DRM_PANFROST_SYNC_OP_WAIT) |
               (is_tl ? DRM_PANFROST_SYNC_OP_HANDLE_TYPE_TIMELINE_SYNCOBJ
                      : DRM_PANFROST_SYNC_OP_HANDLE_TYPE_SYNCOBJ),
      .handle = sobj->syncobj,
      .timeline_value = is_tl ? value : 0,
   };
}

static VkResult
panvk_queue_submit_jc(struct panvk_gpu_queue *queue,
                      struct panvk_cmd_buffer *cmdbuf, uint64_t jc,
                      uint32_t requirements, const uint32_t *bos,
                      unsigned nr_bos, const uint32_t *in_fences,
                      unsigned nr_in_fences,
                      const struct drm_panfrost_sync_op *sync_ops,
                      uint32_t nr_sync_ops)
{
   struct panvk_device *dev = to_panvk_device(queue->vk.base.device);
   struct panvk_physical_device *phys_dev =
      to_panvk_physical_device(dev->vk.physical);
   int ret;

   struct drm_panfrost_submit submit = {
      .bo_handles = (uintptr_t)bos,
      .bo_handle_count = nr_bos,
      .jc = jc,
      .requirements = requirements,
      .jm_ctx_handle = queue->jm_ctx_handle,
   };

   if (sync_ops) {
      submit.syncs = (uintptr_t)sync_ops;
      submit.sync_count = nr_sync_ops;
      submit.sync_stride = sizeof(*sync_ops);
   } else {
      submit.in_syncs = (uintptr_t)in_fences;
      submit.in_sync_count = nr_in_fences;
      submit.out_sync = queue->sync;
   }

   ret = pan_kmod_ioctl(dev->drm_fd, DRM_IOCTL_PANFROST_SUBMIT, &submit);
   if (ret)
      return vk_queue_set_lost(&queue->vk,
                               "DRM_IOCTL_PANFROST_SUBMIT failed: %m");

   if (PANVK_DEBUG(TRACE) || PANVK_DEBUG(SYNC)) {
      ret = pan_kmod_sync_wait(dev->kmod.dev, &queue->sync, 1,
                               INT64_MAX, 0, NULL);
      if (ret)
         return vk_queue_set_lost(&queue->vk,
                                  "pan_kmod_sync_wait failed: %m");

      /* If we want to read the descriptors back, we need to invalidate the
       * whole desc pool, otherwise we might end up with stale data. */
      panvk_pool_invalidate_maps(&cmdbuf->desc_pool);
      pan_kmod_flush_bo_map_syncs(dev->kmod.dev);
   }

   if (PANVK_DEBUG(TRACE)) {
      pandecode_jc(dev->debug.decode_ctx, jc,
                   phys_dev->kmod.dev->props.gpu_id);
   }

   if (PANVK_DEBUG(DUMP))
      pandecode_dump_mappings(dev->debug.decode_ctx);

   if (PANVK_DEBUG(SYNC))
      pandecode_abort_on_fault(dev->debug.decode_ctx, submit.jc,
                               phys_dev->kmod.dev->props.gpu_id);

   return VK_SUCCESS;
}

static VkResult
panvk_queue_query_completed_seq(struct panvk_gpu_queue *queue)
{
   struct panvk_device *dev = to_panvk_device(queue->vk.base.device);
   uint64_t point = 0;

   if (!queue->timeline_sync)
      return VK_SUCCESS;

   int ret = dev->kmod.dev->sync_ops->query(dev->kmod.dev->sync_ops,
                                            &queue->timeline_sync, &point, 1,
                                            0);
   if (ret)
      return vk_queue_set_lost(&queue->vk,
                               "DRM_IOCTL_SYNCOBJ_QUERY failed: %m");

   if (point > queue->completed_seq)
      queue->completed_seq = point;

   return VK_SUCCESS;
}

static VkResult
panvk_queue_wait_seq(struct panvk_gpu_queue *queue, uint64_t seq)
{
   struct panvk_device *dev = to_panvk_device(queue->vk.base.device);

   if (seq <= queue->completed_seq)
      return VK_SUCCESS;

   int ret = pan_kmod_sync_timeline_wait(dev->kmod.dev, &queue->timeline_sync,
                                         &seq, 1, INT64_MAX,
                                         DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL, NULL);
   if (ret)
      return vk_queue_set_lost(&queue->vk,
                               "pan_kmod_sync_timeline_wait failed: %m");

   if (seq > queue->completed_seq)
      queue->completed_seq = seq;

   return VK_SUCCESS;
}

static VkResult
panvk_queue_reclaim_reset_ring(struct panvk_gpu_queue *queue, bool wait_one)
{
   VkResult result = panvk_queue_query_completed_seq(queue);
   if (result != VK_SUCCESS)
      return result;

   while (queue->reset_ring.inflight_head != queue->reset_ring.inflight_tail) {
      const struct panvk_jm_reset_inflight *entry =
         &queue->reset_ring.inflight[queue->reset_ring.inflight_head %
                                     PANVK_JM_RESET_RING_INFLIGHT];
      if (entry->seq > queue->completed_seq) {
         if (!wait_one)
            break;
         result = panvk_queue_wait_seq(queue, entry->seq);
         if (result != VK_SUCCESS)
            return result;
         wait_one = false;
      }

      queue->reset_ring.read_pos = entry->end_pos;
      queue->reset_ring.inflight_head++;
   }

   if (queue->reset_ring.inflight_head == queue->reset_ring.inflight_tail) {
      queue->reset_ring.read_pos = 0;
      queue->reset_ring.write_pos = 0;
   }

   return VK_SUCCESS;
}

static VkResult
panvk_queue_alloc_reset_ring(struct panvk_gpu_queue *queue, uint32_t needed,
                             uint32_t *out_offset)
{
   struct panvk_device *dev = to_panvk_device(queue->vk.base.device);
   VkResult result;

   if (!queue->reset_ring.bo) {
      result = panvk_priv_bo_create(dev, PANVK_JM_RESET_RING_SIZE,
                                    PAN_KMOD_BO_FLAG_WB_MMAP,
                                    VK_SYSTEM_ALLOCATION_SCOPE_DEVICE,
                                    "JM batch reset ring",
                                    &queue->reset_ring.bo);
      if (result != VK_SUCCESS)
         return result;
   }

   result = panvk_queue_reclaim_reset_ring(queue, false);
   if (result != VK_SUCCESS)
      return result;

   while ((queue->reset_ring.inflight_tail - queue->reset_ring.inflight_head) >=
          PANVK_JM_RESET_RING_INFLIGHT) {
      result = panvk_queue_reclaim_reset_ring(queue, true);
      if (result != VK_SUCCESS)
         return result;
   }

   uint32_t offset = 0;

   for (;;) {
      if (queue->reset_ring.inflight_head == queue->reset_ring.inflight_tail) {
         queue->reset_ring.read_pos = 0;
         queue->reset_ring.write_pos = 0;
         offset = 0;
         break;
      }

      if (queue->reset_ring.write_pos >= queue->reset_ring.read_pos) {
         if (PANVK_JM_RESET_RING_SIZE - queue->reset_ring.write_pos >= needed) {
            offset = queue->reset_ring.write_pos;
            break;
         }
         if (queue->reset_ring.read_pos > needed) {
            offset = 0;
            break;
         }
      } else if (queue->reset_ring.read_pos - queue->reset_ring.write_pos >
                 needed) {
         offset = queue->reset_ring.write_pos;
         break;
      }

      result = panvk_queue_reclaim_reset_ring(queue, true);
      if (result != VK_SUCCESS)
         return result;
   }

   *out_offset = offset;
   return VK_SUCCESS;
}

struct panvk_jm_batch_exec {
   uint64_t vtc_jc;
   uint64_t frag_jc;
   uint32_t ring_end_pos;
   bool uses_ring;
};

static uint64_t
panvk_lookup_cloned_job_gpu(const struct panvk_batch_job *jobs,
                            const uint64_t *new_gpus, uint32_t nr_jobs,
                            uint32_t hint_idx, uint64_t old_gpu)
{
   if (hint_idx < nr_jobs && jobs[hint_idx].ptr.gpu == old_gpu)
      return new_gpus[hint_idx];

   for (uint32_t i = 0; i < nr_jobs; i++) {
      if (jobs[i].ptr.gpu == old_gpu)
         return new_gpus[i];
   }

   return 0;
}

/* Clone mutable JM job descriptors (and tiler heap/context + framebuffer
 * descriptors when present) into queue->reset_ring so an in-flight
 * SIMULTANEOUS_USE_BIT batch can be submitted immediately with zero CPU stall
 * and zero extra DRM_IOCTL_PANFROST_SUBMIT calls.
 */
static VkResult
panvk_queue_clone_batch_to_ring(struct panvk_gpu_queue *queue,
                                const struct panvk_batch *batch,
                                struct panvk_jm_batch_exec *exec)
{
   struct panvk_device *dev = to_panvk_device(queue->vk.base.device);
   const uint32_t nr_jobs =
      util_dynarray_num_elements(&batch->jobs, struct panvk_batch_job);

   if (nr_jobs == 0 || batch->has_indirect_job)
      return VK_SUCCESS;

   const struct panvk_batch_job *jobs =
      util_dynarray_begin(&batch->jobs);
   const uint32_t align = MAX2(64u, (uint32_t)pan_alignment(WRITE_VALUE_JOB));

   uint32_t jobs_bytes = 0;
   for (uint32_t i = 0; i < nr_jobs; i++)
      jobs_bytes += ALIGN_POT((uint32_t)jobs[i].size, align);

   const bool has_tiler = batch->tiler.ctx_descs.gpu != 0;
   const bool has_fbd = has_tiler && batch->fb.desc.gpu != 0;
   uint32_t heap_off = 0, ctxs_off = 0, fbd_off = 0;
   uint32_t needed = jobs_bytes;

   if (has_tiler) {
      heap_off = needed;
      needed += ALIGN_POT((uint32_t)sizeof(batch->tiler.heap_templ), align);
      ctxs_off = needed;
      needed += ALIGN_POT(batch->fb.layer_count *
                             (uint32_t)sizeof(batch->tiler.ctx_templ),
                          align);
      if (has_fbd) {
         fbd_off = needed;
         needed += ALIGN_POT(batch->fb.layer_count * batch->fb.desc_stride,
                             align);
      }
   }

   if (needed == 0 || needed > PANVK_JM_RESET_RING_SIZE / 2)
      return VK_SUCCESS;

   uint32_t slot_offset = 0;
   VkResult result = panvk_queue_alloc_reset_ring(queue, needed, &slot_offset);
   if (result != VK_SUCCESS)
      return result;

   uint8_t *slot_cpu = (uint8_t *)queue->reset_ring.bo->addr.host + slot_offset;
   uint64_t slot_gpu = queue->reset_ring.bo->addr.dev + slot_offset;

   const uint64_t orig_ctxs_gpu = batch->tiler.ctx_descs.gpu;
   const uint64_t orig_ctxs_size =
      (uint64_t)batch->fb.layer_count * sizeof(batch->tiler.ctx_templ);
   const uint64_t orig_fbd_gpu = batch->fb.desc.gpu;
   const uint64_t orig_fbd_size =
      (uint64_t)batch->fb.layer_count * batch->fb.desc_stride;

   uint64_t ring_ctxs_gpu = 0;
   uint64_t ring_fbd_gpu = 0;

   if (has_tiler) {
      const uint64_t ring_heap_gpu = slot_gpu + heap_off;
      ring_ctxs_gpu = slot_gpu + ctxs_off;

      memcpy(slot_cpu + heap_off, &batch->tiler.heap_templ,
             sizeof(batch->tiler.heap_templ));

      struct mali_tiler_context_packed ctx_copy;
      pan_unpack(&batch->tiler.ctx_templ, TILER_CONTEXT, ctx_unpacked);
      pan_pack(&ctx_copy, TILER_CONTEXT, cfg) {
         cfg = ctx_unpacked;
         cfg.heap = ring_heap_gpu;
      }

      struct mali_tiler_context_packed *ring_ctxs =
         (struct mali_tiler_context_packed *)(slot_cpu + ctxs_off);
      for (uint32_t i = 0; i < batch->fb.layer_count; i++)
         memcpy(&ring_ctxs[i], &ctx_copy, sizeof(ctx_copy));

      if (has_fbd) {
         ring_fbd_gpu = slot_gpu + fbd_off;
         memcpy(slot_cpu + fbd_off, batch->fb.desc.cpu, orig_fbd_size);

         for (uint32_t i = 0; i < batch->fb.layer_count; i++) {
            uint8_t *fbd_layer = slot_cpu + fbd_off + i * batch->fb.desc_stride;
            pan_section_unpack(fbd_layer, FRAMEBUFFER, PARAMETERS, fb_params);
            if (fb_params.tiler >= orig_ctxs_gpu &&
                fb_params.tiler < orig_ctxs_gpu + orig_ctxs_size) {
               uint64_t new_tiler =
                  ring_ctxs_gpu + (fb_params.tiler - orig_ctxs_gpu);
               pan_section_pack(fbd_layer, FRAMEBUFFER, PARAMETERS, cfg) {
                  cfg = fb_params;
                  cfg.tiler = new_tiler;
               }
            }
         }
      }
   }

   STACK_ARRAY(uint64_t, new_gpus, nr_jobs);
   STACK_ARRAY(uint32_t, job_offs, nr_jobs);
   uint32_t cur_off = 0;

   for (uint32_t i = 0; i < nr_jobs; i++) {
      uint8_t *dst_cpu = slot_cpu + cur_off;
      job_offs[i] = cur_off;
      new_gpus[i] = slot_gpu + cur_off;

      memcpy(dst_cpu, jobs[i].ptr.cpu, jobs[i].size);
      memset(dst_cpu, 0, 4 * 4);

      if (has_tiler && jobs[i].type == MALI_JOB_TYPE_TILER) {
         pan_section_unpack(dst_cpu, TILER_JOB, TILER, tiler_ptr);
         if (tiler_ptr.address >= orig_ctxs_gpu &&
             tiler_ptr.address < orig_ctxs_gpu + orig_ctxs_size) {
            uint64_t new_tiler =
               ring_ctxs_gpu + (tiler_ptr.address - orig_ctxs_gpu);
            pan_section_pack(dst_cpu, TILER_JOB, TILER, cfg) {
               cfg.address = new_tiler;
            }
         }
      } else if (has_tiler && jobs[i].type == MALI_JOB_TYPE_INDEXED_VERTEX) {
         pan_section_unpack(dst_cpu, INDEXED_VERTEX_JOB, TILER, tiler_ptr);
         if (tiler_ptr.address >= orig_ctxs_gpu &&
             tiler_ptr.address < orig_ctxs_gpu + orig_ctxs_size) {
            uint64_t new_tiler =
               ring_ctxs_gpu + (tiler_ptr.address - orig_ctxs_gpu);
            pan_section_pack(dst_cpu, INDEXED_VERTEX_JOB, TILER, cfg) {
               cfg.address = new_tiler;
            }
         }
      } else if (has_fbd && jobs[i].type == MALI_JOB_TYPE_FRAGMENT) {
         pan_section_unpack(dst_cpu, FRAGMENT_JOB, PAYLOAD, frag_payload);
         uint64_t fbd_tag = frag_payload.framebuffer & 0x3fULL;
         uint64_t old_fbd = frag_payload.framebuffer & ~0x3fULL;
         if (old_fbd >= orig_fbd_gpu &&
             old_fbd < orig_fbd_gpu + orig_fbd_size) {
            uint64_t new_fbd_tagged =
               (ring_fbd_gpu + (old_fbd - orig_fbd_gpu)) | fbd_tag;
            pan_section_pack(dst_cpu, FRAGMENT_JOB, PAYLOAD, cfg) {
               cfg = frag_payload;
               cfg.framebuffer = new_fbd_tagged;
            }
         }
      }

      cur_off += ALIGN_POT((uint32_t)jobs[i].size, align);
   }

   bool ok = true;
   for (uint32_t i = 0; i < nr_jobs; i++) {
      struct mali_job_header_packed *hdr =
         (struct mali_job_header_packed *)(slot_cpu + job_offs[i]);
      pan_unpack(hdr, JOB_HEADER, job_hdr);
      if (job_hdr.next) {
         uint64_t new_next =
            panvk_lookup_cloned_job_gpu(jobs, new_gpus, nr_jobs, i + 1,
                                        job_hdr.next);
         if (!new_next) {
            ok = false;
            break;
         }
         pan_pack(hdr, JOB_HEADER, cfg) {
            cfg = job_hdr;
            cfg.next = new_next;
         }
      }
   }

   uint64_t new_vtc = 0, new_frag = 0;
   if (ok && batch->vtc_jc.first_job) {
      new_vtc = panvk_lookup_cloned_job_gpu(jobs, new_gpus, nr_jobs, 0,
                                            batch->vtc_jc.first_job);
      if (!new_vtc)
         ok = false;
   }
   if (ok && batch->frag_jc.first_job) {
      new_frag = panvk_lookup_cloned_job_gpu(jobs, new_gpus, nr_jobs,
                                             nr_jobs - 1,
                                             batch->frag_jc.first_job);
      if (!new_frag)
         ok = false;
   }

   STACK_ARRAY_FINISH(job_offs);
   STACK_ARRAY_FINISH(new_gpus);

   if (!ok)
      return VK_SUCCESS;

   panvk_priv_bo_flush(queue->reset_ring.bo, slot_offset, needed);
   pan_kmod_flush_bo_map_syncs(dev->kmod.dev);

   exec->vtc_jc = new_vtc;
   exec->frag_jc = new_frag;
   exec->ring_end_pos = slot_offset + needed;
   exec->uses_ring = true;
   return VK_SUCCESS;
}

static VkResult
panvk_queue_prepare_batch(struct panvk_gpu_queue *queue,
                          struct panvk_cmd_buffer *cmdbuf,
                          struct panvk_batch *batch,
                          struct panvk_jm_batch_exec *exec)
{
   struct panvk_device *dev = to_panvk_device(queue->vk.base.device);

   *exec = (struct panvk_jm_batch_exec){
      .vtc_jc = batch->vtc_jc.first_job,
      .frag_jc = batch->frag_jc.first_job,
      .uses_ring = false,
   };

   /* Reset the batch if it's already been issued */
   if (batch->issued) {
      bool needs_cpu_reset = true;

      if (queue->timeline_sync && batch->last_submit_seq > 0) {
         if (batch->last_submit_seq > queue->completed_seq) {
            VkResult result = panvk_queue_query_completed_seq(queue);
            if (result != VK_SUCCESS)
               return result;
         }

         if (batch->last_submit_seq > queue->completed_seq) {
            /* Original batch descriptors are still in flight on the GPU
             * (e.g. SIMULTANEOUS_USE_BIT pipelined reuse). Clone mutable
             * descriptors into queue->reset_ring so we submit directly with
             * zero CPU stall and zero extra PANFROST_SUBMIT ioctls.
             */
            if (!PANVK_DEBUG(TRACE) && !PANVK_DEBUG(SYNC)) {
               VkResult result =
                  panvk_queue_clone_batch_to_ring(queue, batch, exec);
               if (result != VK_SUCCESS)
                  return result;
            }

            if (exec->uses_ring) {
               needs_cpu_reset = false;
            } else {
               VkResult result =
                  panvk_queue_wait_seq(queue, batch->last_submit_seq);
               if (result != VK_SUCCESS)
                  return result;
            }
         }
      } else {
         int ret = pan_kmod_sync_wait(dev->kmod.dev, &queue->sync, 1,
                                      INT64_MAX,
                                      DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL, NULL);
         if (ret)
            return vk_queue_set_lost(&queue->vk,
                                     "pan_kmod_sync_wait failed: %m");
      }

      if (needs_cpu_reset) {
         util_dynarray_foreach(&batch->jobs, struct panvk_batch_job, job)
            memset(job->ptr.cpu, 0, 4 * 4);

         /* Reset the tiler before re-issuing the batch */
         if (batch->tiler.ctx_descs.cpu) {
            memcpy(batch->tiler.heap_desc.cpu, &batch->tiler.heap_templ,
                   sizeof(batch->tiler.heap_templ));

            struct mali_tiler_context_packed *ctxs = batch->tiler.ctx_descs.cpu;

            for (uint32_t i = 0; i < batch->fb.layer_count; i++)
               memcpy(&ctxs[i], &batch->tiler.ctx_templ, sizeof(*ctxs));
         }

         /* We don't keep track of BO <-> job relationship, so let's just flush
          * the whole desc pool for now. */
         panvk_pool_flush_maps(&cmdbuf->desc_pool);
      }
   }

   /* Flush pending synchronization requests before submitting the job, to
    * make sure things are GPU-visible. */
   pan_kmod_flush_bo_map_syncs(dev->kmod.dev);
   return VK_SUCCESS;
}

static VkResult
panvk_queue_submit_batch(struct panvk_gpu_queue *queue,
                         struct panvk_cmd_buffer *cmdbuf,
                         struct panvk_batch *batch, uint32_t *bos,
                         unsigned nr_bos, uint32_t *in_fences,
                         unsigned nr_in_fences)
{
   struct panvk_device *dev = to_panvk_device(queue->vk.base.device);
   const uint32_t extra_reqs =
      (batch->needs_cycle_count && dev->kmod.dev->props.gpu_can_query_timestamp)
         ? PANFROST_JD_REQ_CYCLE_COUNT
         : 0;
   struct panvk_jm_batch_exec exec;
   VkResult result;

   result = panvk_queue_prepare_batch(queue, cmdbuf, batch, &exec);
   if (result != VK_SUCCESS)
      return result;

   if (exec.vtc_jc) {
      result = panvk_queue_submit_jc(queue, cmdbuf, exec.vtc_jc, extra_reqs,
                                     bos, nr_bos, in_fences, nr_in_fences, NULL,
                                     0);
      if (result != VK_SUCCESS)
         return result;
   }

   if (exec.frag_jc) {
      const uint32_t *frag_in = exec.vtc_jc ? &queue->sync : in_fences;
      unsigned nr_frag_in = exec.vtc_jc ? 1 : nr_in_fences;

      result = panvk_queue_submit_jc(queue, cmdbuf, exec.frag_jc,
                                     PANFROST_JD_REQ_FS | extra_reqs, bos,
                                     nr_bos, frag_in, nr_frag_in, NULL, 0);
      if (result != VK_SUCCESS)
         return result;
   }

   if (PANVK_DEBUG(TRACE))
      pandecode_next_frame(dev->debug.decode_ctx);

   batch->issued = true;
   return VK_SUCCESS;
}

static VkResult
panvk_queue_submit_batch_sync_ops(struct panvk_gpu_queue *queue,
                                  struct panvk_cmd_buffer *cmdbuf,
                                  struct panvk_batch *batch,
                                  const struct vk_queue_submit *submit,
                                  uint32_t *bos, unsigned nr_bos,
                                  uint32_t *jc_idx, uint32_t total_jcs,
                                  bool *waits_consumed,
                                  bool signal_on_last_jc)
{
   struct panvk_device *dev = to_panvk_device(queue->vk.base.device);
   const uint32_t max_event_ops =
      util_dynarray_num_elements(&batch->event_ops, struct panvk_cmd_event_op);
   struct panvk_jm_batch_exec exec;
   VkResult result;

   result = panvk_queue_prepare_batch(queue, cmdbuf, batch, &exec);
   if (result != VK_SUCCESS)
      return result;

   if (exec.uses_ring)
      bos[nr_bos++] = pan_kmod_bo_handle(queue->reset_ring.bo->bo);

   const uint32_t extra_reqs =
      (batch->needs_cycle_count && dev->kmod.dev->props.gpu_can_query_timestamp)
         ? PANFROST_JD_REQ_CYCLE_COUNT
         : 0;
   const uint64_t jcs[2] = {
      exec.vtc_jc,
      exec.frag_jc,
   };
   const uint32_t reqs[2] = {
      extra_reqs,
      PANFROST_JD_REQ_FS | extra_reqs,
   };
   bool first_in_batch = true;
   uint64_t batch_seq = 0;

   for (unsigned k = 0; k < 2; k++) {
      if (!jcs[k])
         continue;

      const bool attach_waits = !(*waits_consumed);
      const bool is_last_in_batch = (k == 1 || !jcs[1]);
      const bool is_last_jc = (*jc_idx == total_jcs - 1);
      const bool attach_signals = is_last_jc && signal_on_last_jc;
      const bool attach_batch_seq = is_last_in_batch && queue->timeline_sync;
      const uint32_t max_sync_ops =
         2 + (attach_batch_seq ? 1 : 0) +
         (attach_waits ? submit->wait_count : 0) +
         (first_in_batch ? max_event_ops : 0) +
         (attach_signals ? submit->signal_count : 0);

      STACK_ARRAY(struct drm_panfrost_sync_op, sync_ops, max_sync_ops);
      uint32_t nr_sync_ops = 0;

      sync_ops[nr_sync_ops++] = (struct drm_panfrost_sync_op){
         .flags = DRM_PANFROST_SYNC_OP_WAIT |
                  DRM_PANFROST_SYNC_OP_HANDLE_TYPE_SYNCOBJ,
         .handle = queue->sync,
      };

      if (attach_waits) {
         for (uint32_t i = 0; i < submit->wait_count; i++) {
            sync_ops[nr_sync_ops++] = panvk_sync_op_from_vk_sync(
               submit->waits[i].sync, submit->waits[i].wait_value, false);
         }
         *waits_consumed = true;
      }

      if (first_in_batch) {
         util_dynarray_foreach(&batch->event_ops, struct panvk_cmd_event_op,
                               op) {
            if (op->type == PANVK_EVENT_OP_WAIT) {
               sync_ops[nr_sync_ops++] = (struct drm_panfrost_sync_op){
                  .flags = DRM_PANFROST_SYNC_OP_WAIT |
                           DRM_PANFROST_SYNC_OP_HANDLE_TYPE_SYNCOBJ,
                  .handle = op->event->syncobj,
               };
            }
         }
      }

      sync_ops[nr_sync_ops++] = (struct drm_panfrost_sync_op){
         .flags = DRM_PANFROST_SYNC_OP_SIGNAL |
                  DRM_PANFROST_SYNC_OP_HANDLE_TYPE_SYNCOBJ,
         .handle = queue->sync,
      };

      if (attach_batch_seq) {
         batch_seq = ++queue->next_seq;
         sync_ops[nr_sync_ops++] = (struct drm_panfrost_sync_op){
            .flags = DRM_PANFROST_SYNC_OP_SIGNAL |
                     DRM_PANFROST_SYNC_OP_HANDLE_TYPE_TIMELINE_SYNCOBJ,
            .handle = queue->timeline_sync,
            .timeline_value = batch_seq,
         };
      }

      if (attach_signals) {
         for (uint32_t i = 0; i < submit->signal_count; i++) {
            sync_ops[nr_sync_ops++] = panvk_sync_op_from_vk_sync(
               submit->signals[i].sync, submit->signals[i].signal_value, true);
         }
      }

      assert(nr_sync_ops <= max_sync_ops);
      result = panvk_queue_submit_jc(queue, cmdbuf, jcs[k], reqs[k], bos,
                                     nr_bos, NULL, 0, sync_ops, nr_sync_ops);
      STACK_ARRAY_FINISH(sync_ops);
      if (result != VK_SUCCESS)
         return result;

      first_in_batch = false;
      (*jc_idx)++;
   }

   if (PANVK_DEBUG(TRACE))
      pandecode_next_frame(dev->debug.decode_ctx);

   if (exec.uses_ring) {
      queue->reset_ring.write_pos = exec.ring_end_pos;
      queue->reset_ring.inflight[queue->reset_ring.inflight_tail %
                                 PANVK_JM_RESET_RING_INFLIGHT] =
         (struct panvk_jm_reset_inflight){
            .end_pos = exec.ring_end_pos,
            .seq = batch_seq,
         };
      queue->reset_ring.inflight_tail++;
   } else {
      batch->last_submit_seq = batch_seq;
   }
   batch->issued = true;
   return VK_SUCCESS;
}

static VkResult
panvk_queue_fold_event_waits(struct panvk_gpu_queue *queue,
                             struct panvk_batch *batch,
                             struct vk_drm_syncobj *q_sobj)
{
   struct panvk_device *dev = to_panvk_device(queue->vk.base.device);
   const uint32_t max_event_ops =
      util_dynarray_num_elements(&batch->event_ops, struct panvk_cmd_event_op);

   if (!max_event_ops)
      return VK_SUCCESS;

   STACK_ARRAY(struct vk_drm_syncobj, ev_sobjs, max_event_ops);
   STACK_ARRAY(struct vk_sync_wait, waits, 1 + max_event_ops);
   uint32_t nr_waits = 0;

   waits[nr_waits++] = (struct vk_sync_wait){
      .sync = &q_sobj->base,
   };

   uint32_t ev_idx = 0;
   util_dynarray_foreach(&batch->event_ops, struct panvk_cmd_event_op, op) {
      if (op->type != PANVK_EVENT_OP_WAIT)
         continue;

      ev_sobjs[ev_idx] = (struct vk_drm_syncobj){
         .base = {
            .type = q_sobj->base.type,
            .flags = VK_SYNC_IS_SHAREABLE,
         },
         .syncobj = op->event->syncobj,
      };
      waits[nr_waits++] = (struct vk_sync_wait){
         .sync = &ev_sobjs[ev_idx].base,
      };
      ev_idx++;
   }

   VkResult result = VK_SUCCESS;
   if (ev_idx > 0) {
      struct vk_sync_signal q_sig = {
         .sync = &q_sobj->base,
      };
      result = vk_drm_syncobj_copy_payloads(&dev->vk, nr_waits, waits, 1,
                                            &q_sig);
   }

   STACK_ARRAY_FINISH(waits);
   STACK_ARRAY_FINISH(ev_sobjs);
   return result;
}

static void
panvk_queue_transfer_sync(struct panvk_gpu_queue *queue, uint32_t syncobj)
{
   struct panvk_device *dev = to_panvk_device(queue->vk.base.device);
   ASSERTED int ret;

   struct drm_syncobj_handle handle = {
      .handle = queue->sync,
      .flags = DRM_SYNCOBJ_HANDLE_TO_FD_FLAGS_EXPORT_SYNC_FILE,
      .fd = -1,
   };

   ret = pan_kmod_ioctl(dev->drm_fd, DRM_IOCTL_SYNCOBJ_HANDLE_TO_FD, &handle);
   assert(!ret);
   assert(handle.fd >= 0);

   handle.handle = syncobj;
   ret = pan_kmod_ioctl(dev->drm_fd, DRM_IOCTL_SYNCOBJ_FD_TO_HANDLE, &handle);
   assert(!ret);

   close(handle.fd);
}

static void
panvk_add_wait_event_syncobjs(struct panvk_batch *batch, uint32_t *in_fences,
                              unsigned *nr_in_fences)
{
   util_dynarray_foreach(&batch->event_ops, struct panvk_cmd_event_op, op) {
      switch (op->type) {
      case PANVK_EVENT_OP_SET:
         /* Nothing to do yet */
         break;
      case PANVK_EVENT_OP_RESET:
         /* Nothing to do yet */
         break;
      case PANVK_EVENT_OP_WAIT:
         in_fences[(*nr_in_fences)++] = op->event->syncobj;
         break;
      default:
         UNREACHABLE("bad panvk_cmd_event_op type\n");
      }
   }
}

static void
panvk_signal_event_syncobjs(struct panvk_gpu_queue *queue,
                            struct panvk_batch *batch)
{
   struct panvk_device *dev = to_panvk_device(queue->vk.base.device);

   util_dynarray_foreach(&batch->event_ops, struct panvk_cmd_event_op, op) {
      switch (op->type) {
      case PANVK_EVENT_OP_SET: {
         panvk_queue_transfer_sync(queue, op->event->syncobj);
         break;
      }
      case PANVK_EVENT_OP_RESET: {
         struct panvk_event *event = op->event;

         struct drm_syncobj_array objs = {
            .handles = (uint64_t)(uintptr_t)&event->syncobj,
            .count_handles = 1};

         ASSERTED int ret = pan_kmod_ioctl(dev->drm_fd,
                                  DRM_IOCTL_SYNCOBJ_RESET, &objs);
         assert(!ret);
         break;
      }
      case PANVK_EVENT_OP_WAIT:
         /* Nothing left to do */
         break;
      default:
         UNREACHABLE("bad panvk_cmd_event_op type\n");
      }
   }
}

VkResult
panvk_per_arch(gpu_queue_submit)(struct vk_queue *vk_queue, struct vk_queue_submit *submit)
{
   struct panvk_gpu_queue *queue = container_of(vk_queue, struct panvk_gpu_queue, vk);
   struct panvk_device *dev = to_panvk_device(queue->vk.base.device);
   struct panvk_physical_device *phys_dev =
      to_panvk_physical_device(dev->vk.physical);
   const bool has_timeline_sync =
      pan_kmod_driver_version_at_least(&dev->kmod.dev->driver, 1, 7);

   struct vk_drm_syncobj q_sobj = {
      .base = {
         .type = &phys_dev->drm_syncobj_type,
         .flags = VK_SYNC_IS_SHAREABLE,
      },
      .syncobj = queue->sync,
   };

   uint32_t total_jcs = 0;
   bool trailing_event_wait = false;
   bool has_event_ops = false;

   for (uint32_t j = 0; j < submit->command_buffer_count; ++j) {
      struct panvk_cmd_buffer *cmdbuf =
         container_of(submit->command_buffers[j], struct panvk_cmd_buffer, vk);

      list_for_each_entry(struct panvk_batch, batch, &cmdbuf->batches, node) {
         const uint32_t batch_jcs =
            (batch->vtc_jc.first_job ? 1 : 0) +
            (batch->frag_jc.first_job ? 1 : 0);

         total_jcs += batch_jcs;
         if (batch_jcs > 0)
            trailing_event_wait = false;

         if (util_dynarray_num_elements(&batch->event_ops,
                                        struct panvk_cmd_event_op) > 0) {
            has_event_ops = true;
            if (batch_jcs == 0) {
               util_dynarray_foreach(&batch->event_ops,
                                     struct panvk_cmd_event_op, op) {
                  if (op->type == PANVK_EVENT_OP_WAIT) {
                     trailing_event_wait = true;
                     break;
                  }
               }
            }
         }
      }
   }

   /* Handle 0-JC submits (wait/signal-only or empty command buffers) without
    * issuing an empty GPU job (panfrost rejects jc == 0 with -EINVAL) and
    * without dropping wait dependencies.
    */
   if (total_jcs == 0) {
      VkResult result = VK_SUCCESS;

      if (!has_event_ops) {
         if (submit->wait_count == 0 && submit->signal_count == 0)
            return VK_SUCCESS;

         const uint32_t nr_waits = 1 + submit->wait_count;
         const uint32_t nr_signals =
            (submit->wait_count > 0 ? 1 : 0) + submit->signal_count;

         STACK_ARRAY(struct vk_sync_wait, waits, nr_waits);
         STACK_ARRAY(struct vk_sync_signal, signals, nr_signals);

         waits[0] = (struct vk_sync_wait){ .sync = &q_sobj.base };
         if (submit->wait_count > 0) {
            memcpy(&waits[1], submit->waits,
                   submit->wait_count * sizeof(*waits));
         }

         uint32_t sig_idx = 0;
         if (submit->wait_count > 0)
            signals[sig_idx++] = (struct vk_sync_signal){ .sync = &q_sobj.base };
         if (submit->signal_count > 0) {
            memcpy(&signals[sig_idx], submit->signals,
                   submit->signal_count * sizeof(*signals));
         }

         result = vk_drm_syncobj_copy_payloads(&dev->vk, nr_waits, waits,
                                               nr_signals, signals);
         STACK_ARRAY_FINISH(signals);
         STACK_ARRAY_FINISH(waits);
         return result;
      }

      if (submit->wait_count > 0) {
         const uint32_t nr_waits = 1 + submit->wait_count;
         STACK_ARRAY(struct vk_sync_wait, waits, nr_waits);

         waits[0] = (struct vk_sync_wait){ .sync = &q_sobj.base };
         memcpy(&waits[1], submit->waits, submit->wait_count * sizeof(*waits));

         struct vk_sync_signal q_sig = { .sync = &q_sobj.base };
         result = vk_drm_syncobj_copy_payloads(&dev->vk, nr_waits, waits, 1,
                                               &q_sig);
         STACK_ARRAY_FINISH(waits);
         if (result != VK_SUCCESS)
            return result;
      }

      for (uint32_t j = 0; j < submit->command_buffer_count; ++j) {
         struct panvk_cmd_buffer *cmdbuf =
            container_of(submit->command_buffers[j], struct panvk_cmd_buffer, vk);

         list_for_each_entry(struct panvk_batch, batch, &cmdbuf->batches, node) {
            result = panvk_queue_fold_event_waits(queue, batch, &q_sobj);
            if (result != VK_SUCCESS)
               return result;
            panvk_signal_event_syncobjs(queue, batch);
         }
      }

      if (submit->signal_count > 0) {
         struct vk_sync_wait q_wait = { .sync = &q_sobj.base };
         result = vk_drm_syncobj_copy_payloads(&dev->vk, 1, &q_wait,
                                               submit->signal_count,
                                               submit->signals);
      }

      return result;
   }

   const bool signal_on_last_jc = has_timeline_sync && !trailing_event_wait;
   bool waits_consumed = (submit->wait_count == 0);
   uint32_t jc_idx = 0;

   unsigned nr_semaphores = has_timeline_sync ? 0 : (submit->wait_count + 1);
   STACK_ARRAY(uint32_t, semaphores, MAX2(nr_semaphores, 1u));

   if (!has_timeline_sync) {
      semaphores[0] = queue->sync;
      for (unsigned i = 0; i < submit->wait_count; i++) {
         assert(vk_sync_type_is_drm_syncobj(submit->waits[i].sync->type));
         struct vk_drm_syncobj *syncobj =
            vk_sync_as_drm_syncobj(submit->waits[i].sync);

         semaphores[i + 1] = syncobj->syncobj;
      }
   }

   for (uint32_t j = 0; j < submit->command_buffer_count; ++j) {
      struct panvk_cmd_buffer *cmdbuf =
         container_of(submit->command_buffers[j], struct panvk_cmd_buffer, vk);

      list_for_each_entry(struct panvk_batch, batch, &cmdbuf->batches, node) {
         if (!batch->vtc_jc.first_job && !batch->frag_jc.first_job) {
            if (!waits_consumed &&
                util_dynarray_num_elements(&batch->event_ops,
                                           struct panvk_cmd_event_op) > 0) {
               const uint32_t nr_waits = 1 + submit->wait_count;
               STACK_ARRAY(struct vk_sync_wait, waits, nr_waits);

               waits[0] = (struct vk_sync_wait){ .sync = &q_sobj.base };
               memcpy(&waits[1], submit->waits,
                      submit->wait_count * sizeof(*waits));

               struct vk_sync_signal q_sig = { .sync = &q_sobj.base };
               VkResult w_res = vk_drm_syncobj_copy_payloads(&dev->vk, nr_waits,
                                                             waits, 1, &q_sig);
               STACK_ARRAY_FINISH(waits);
               if (w_res != VK_SUCCESS) {
                  STACK_ARRAY_FINISH(semaphores);
                  return w_res;
               }
               waits_consumed = true;
            }
            VkResult ev_res = panvk_queue_fold_event_waits(queue, batch, &q_sobj);
            if (ev_res != VK_SUCCESS) {
               STACK_ARRAY_FINISH(semaphores);
               return ev_res;
            }
            panvk_signal_event_syncobjs(queue, batch);
            continue;
         }

         /* FIXME: should be done at the batch level */
         unsigned nr_bos = panvk_pool_num_bos(&cmdbuf->desc_pool) +
                           panvk_pool_num_bos(&cmdbuf->varying_pool) +
                           panvk_pool_num_bos(&cmdbuf->tls_pool) +
                           batch->fb.bo_count + (batch->blit.src ? 1 : 0) +
                           (batch->blit.dst ? 1 : 0) +
                           (batch->vtc_jc.first_tiler ? 1 : 0) + 1;
         unsigned bo_idx = 0;
         uint32_t bos[nr_bos + 1];

         panvk_pool_get_bo_handles(&cmdbuf->desc_pool, &bos[bo_idx]);
         bo_idx += panvk_pool_num_bos(&cmdbuf->desc_pool);

         panvk_pool_get_bo_handles(&cmdbuf->varying_pool, &bos[bo_idx]);
         bo_idx += panvk_pool_num_bos(&cmdbuf->varying_pool);

         panvk_pool_get_bo_handles(&cmdbuf->tls_pool, &bos[bo_idx]);
         bo_idx += panvk_pool_num_bos(&cmdbuf->tls_pool);

         for (unsigned i = 0; i < batch->fb.bo_count; i++)
            bos[bo_idx++] = pan_kmod_bo_handle(batch->fb.bos[i]);

         if (batch->blit.src)
            bos[bo_idx++] = pan_kmod_bo_handle(batch->blit.src);

         if (batch->blit.dst)
            bos[bo_idx++] = pan_kmod_bo_handle(batch->blit.dst);

         if (batch->vtc_jc.first_tiler)
            bos[bo_idx++] = pan_kmod_bo_handle(dev->tiler_heap->bo);

         bos[bo_idx++] = pan_kmod_bo_handle(dev->sample_positions->bo);
         assert(bo_idx == nr_bos);

         /* Merge identical BO entries. */
         for (unsigned x = 0; x < nr_bos; x++) {
            for (unsigned y = x + 1; y < nr_bos;) {
               if (bos[x] == bos[y])
                  bos[y] = bos[--nr_bos];
               else
                  y++;
            }
         }

         VkResult batch_res;
         if (has_timeline_sync) {
            batch_res = panvk_queue_submit_batch_sync_ops(
               queue, cmdbuf, batch, submit, bos, nr_bos, &jc_idx, total_jcs,
               &waits_consumed, signal_on_last_jc);
         } else {
            unsigned nr_in_fences = 0;
            unsigned max_wait_event_syncobjs = util_dynarray_num_elements(
               &batch->event_ops, struct panvk_cmd_event_op);
            uint32_t in_fences[nr_semaphores + max_wait_event_syncobjs];
            memcpy(in_fences, semaphores, nr_semaphores * sizeof(*in_fences));
            nr_in_fences += nr_semaphores;

            panvk_add_wait_event_syncobjs(batch, in_fences, &nr_in_fences);

            batch_res = panvk_queue_submit_batch(queue, cmdbuf, batch, bos,
                                                 nr_bos, in_fences,
                                                 nr_in_fences);
         }
         if (batch_res != VK_SUCCESS) {
            STACK_ARRAY_FINISH(semaphores);
            return batch_res;
         }

         panvk_signal_event_syncobjs(queue, batch);
      }
   }

   STACK_ARRAY_FINISH(semaphores);

   if (has_timeline_sync) {
      assert(jc_idx == total_jcs);
      if (!signal_on_last_jc && submit->signal_count > 0) {
         struct vk_sync_wait q_wait = { .sync = &q_sobj.base };
         return vk_drm_syncobj_copy_payloads(&dev->vk, 1, &q_wait,
                                             submit->signal_count,
                                             submit->signals);
      }
      return VK_SUCCESS;
   }

   /* Transfer the out fence to signal semaphores */
   for (unsigned i = 0; i < submit->signal_count; i++) {
      assert(vk_sync_type_is_drm_syncobj(submit->signals[i].sync->type));
      struct vk_drm_syncobj *syncobj =
         vk_sync_as_drm_syncobj(submit->signals[i].sync);

      panvk_queue_transfer_sync(queue, syncobj->syncobj);
   }

   return VK_SUCCESS;
}

static enum drm_panfrost_jm_ctx_priority
global_priority_to_panfrost_priority(VkQueueGlobalPriorityKHR priority)
{
   switch (priority) {
   case VK_QUEUE_GLOBAL_PRIORITY_LOW_KHR:
      return PANFROST_JM_CTX_PRIORITY_LOW;
   case VK_QUEUE_GLOBAL_PRIORITY_MEDIUM_KHR:
      return PANFROST_JM_CTX_PRIORITY_MEDIUM;
   case VK_QUEUE_GLOBAL_PRIORITY_HIGH_KHR:
      return PANFROST_JM_CTX_PRIORITY_HIGH;
   default:
      UNREACHABLE("Invalid global priority");
   }
}

VkResult
panvk_per_arch(create_gpu_queue)(struct panvk_device *device,
                                 const VkDeviceQueueCreateInfo *create_info,
                                 uint32_t queue_idx,
                                 struct vk_queue **out_queue)
{
   const VkDeviceQueueGlobalPriorityCreateInfoKHR *priority_info =
      vk_find_struct_const(create_info->pNext,
                           DEVICE_QUEUE_GLOBAL_PRIORITY_CREATE_INFO_KHR);
   const VkQueueGlobalPriorityKHR priority =
      priority_info ? priority_info->globalPriority
                    : VK_QUEUE_GLOBAL_PRIORITY_MEDIUM_KHR;
   const bool has_jm_ctx =
      pan_kmod_driver_version_at_least(&device->kmod.dev->driver, 1, 5);

   if (!has_jm_ctx)
      assert(priority == VK_QUEUE_GLOBAL_PRIORITY_MEDIUM_KHR);

   struct panvk_gpu_queue *queue = vk_zalloc(&device->vk.alloc, sizeof(*queue), 8,
                                         VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   if (!queue)
      return panvk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   VkResult result =
      vk_queue_init(&queue->vk, &device->vk, create_info, queue_idx);
   if (result != VK_SUCCESS)
      goto err_free_queue;

   int ret = pan_kmod_sync_create(device->kmod.dev, DRM_SYNCOBJ_CREATE_SIGNALED,
                                  &queue->sync);
   if (ret) {
      result = panvk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
      goto err_finish_queue;
   }

   if (pan_kmod_driver_version_at_least(&device->kmod.dev->driver, 1, 7)) {
      ret = pan_kmod_sync_create(device->kmod.dev, 0, &queue->timeline_sync);
      if (ret) {
         result = panvk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
         goto err_destroy_sync;
      }
   }

   if (has_jm_ctx) {
      struct drm_panfrost_jm_ctx_create jm_ctx_create = {
         .priority = global_priority_to_panfrost_priority(priority),
      };

      ret = pan_kmod_ioctl(device->drm_fd, DRM_IOCTL_PANFROST_JM_CTX_CREATE,
                           &jm_ctx_create);
      if (ret) {
         if (errno == EPERM || errno == EACCES)
            result = panvk_error(device, VK_ERROR_NOT_PERMITTED_KHR);
         else
            result = panvk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
         goto err_destroy_timeline_sync;
      }

      queue->jm_ctx_handle = jm_ctx_create.handle;
   }

   queue->vk.driver_submit = panvk_per_arch(gpu_queue_submit);
   *out_queue = &queue->vk;
   return VK_SUCCESS;

err_destroy_timeline_sync:
   if (queue->timeline_sync)
      pan_kmod_sync_destroy(device->kmod.dev, queue->timeline_sync);

err_destroy_sync:
   pan_kmod_sync_destroy(device->kmod.dev, queue->sync);

err_finish_queue:
   vk_queue_finish(&queue->vk);

err_free_queue:
   vk_free(&device->vk.alloc, queue);
   return result;
}

void panvk_per_arch(destroy_gpu_queue)(struct vk_queue *vk_queue)
{
   struct panvk_gpu_queue *queue = container_of(vk_queue, struct panvk_gpu_queue, vk);
   struct panvk_device *dev = to_panvk_device(vk_queue->base.device);

   vk_queue_finish(&queue->vk);

   if (queue->jm_ctx_handle) {
      struct drm_panfrost_jm_ctx_destroy jm_ctx_destroy = {
         .handle = queue->jm_ctx_handle,
      };
      pan_kmod_ioctl(dev->drm_fd, DRM_IOCTL_PANFROST_JM_CTX_DESTROY,
                     &jm_ctx_destroy);
   }

   if (queue->reset_ring.bo)
      panvk_priv_bo_unref(queue->reset_ring.bo);
   if (queue->timeline_sync)
      pan_kmod_sync_destroy(dev->kmod.dev, queue->timeline_sync);
   pan_kmod_sync_destroy(dev->kmod.dev, queue->sync);
   vk_free(&dev->vk.alloc, queue);
}

VkResult
panvk_per_arch(gpu_queue_check_status)(struct vk_queue *vk_queue)
{
   return VK_SUCCESS;
}
