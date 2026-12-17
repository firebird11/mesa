/*
 * Copyright © 2016 Rob Clark <robclark@freedesktop.org>
 * Copyright © 2018 Google, Inc.
 * SPDX-License-Identifier: MIT
 *
 * Authors:
 *    Rob Clark <robclark@freedesktop.org>
 */

#ifndef FD6_QUERY_H_
#define FD6_QUERY_H_

#include "pipe/p_context.h"

template <chip CHIP>
void fd6_query_context_init(struct pipe_context *pctx);

/* The draw cs runs in the binning pass and again for every tile, but stream-out
 * and the queries that count geometry must only see the geometry once.  This
 * flags the one pass where they do.
 */
template <chip CHIP>
static inline uint32_t
fd6_geometry_pass_reg()
{
   return CHIP >= A8XX ? REG_A8XX_CP_SCRATCH_GLOBAL(0) : REG_A6XX_CP_SCRATCH(0);
}

template <chip CHIP>
static inline void
fd6_set_geometry_pass(fd_cs &cs, bool enable)
{
   fd_pkt4(cs, 1).add((fd_reg_pair){
      .reg = fd6_geometry_pass_reg<CHIP>(),
      .value = enable,
   });
   fd_pkt4(cs, 1).add(VPC_SO_OVERRIDE(CHIP, !enable));
}

/* Skip the next 'dwords' dwords in all other passes: */
template <chip CHIP>
static inline void
fd6_cond_geometry_pass(fd_cs &cs, uint32_t dwords)
{
   BEGIN_RING(cs, 5 + dwords); /* ensure conditional doesn't get split */

   fd_pkt7(cs, CP_REG_TEST, 1)
      .add(A6XX_CP_REG_TEST_0(.reg = fd6_geometry_pass_reg<CHIP>(), .bit = 0));

   fd_pkt7(cs, CP_COND_REG_EXEC, 2)
      .add(CP_COND_REG_EXEC_0_MODE(PRED_TEST))
      .add(PRED_TEST_CP_COND_REG_EXEC_1_DWORDS(dwords));
}

#endif /* FD6_QUERY_H_ */
