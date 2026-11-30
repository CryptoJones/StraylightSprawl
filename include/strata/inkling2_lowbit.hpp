// Host-side low-bit block dots. The HIP helper includes inkling2_lowbit.inl on its own,
// with __device__ lookup into the copied grids.
#pragma once

#include "strata/inkling2_quant_tables.hpp"
#include "strata/kernels/f16_bits.hpp"

#include <cstdint>
#include <cstring>

namespace strata::inkling2::lb {

#define STRATA_LB_QUAL inline
#define STRATA_LB_U64(name, i) (::strata::inkling2::quant::name[(i)])
#define STRATA_LB_U32(name, i) (::strata::inkling2::quant::name[(i)])
#include "strata/inkling2_lowbit.inl"
#undef STRATA_LB_U32
#undef STRATA_LB_U64
#undef STRATA_LB_QUAL

}  // namespace strata::inkling2::lb

namespace strata::inkling2::quant {

static_assert(iq2xxs_grid[0] == 0x0808080808080808ull, "iq2xxs grid[0]");
static_assert(iq2xxs_grid[1] == 0x080808080808082bull, "iq2xxs grid[1]");
static_assert(iq1s_grid[0] == 0xffffffffffffffffull, "iq1s grid[0] is eight -1 bytes");
static_assert(iq3xxs_grid[0] == 0x04040404u, "iq3xxs grid[0]");
static_assert(lb::lb_ksign(0) == 0, "ksigns[0]");
static_assert(lb::lb_ksign(1) == 129, "ksigns[1]");
static_assert(lb::lb_ksign(2) == 130, "ksigns[2]");
static_assert(lb::lb_ksign(3) == 3, "ksigns[3]");
static_assert(lb::lb_ksign(4) == 132, "ksigns[4]");
static_assert(lb::lb_ksign(7) == 135, "ksigns[7]");
static_assert(lb::lb_ksign(127) == 255, "ksigns[127]");

}  // namespace strata::inkling2::quant
