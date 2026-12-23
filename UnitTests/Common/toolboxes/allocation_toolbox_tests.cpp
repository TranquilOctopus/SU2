/*!
 * \file allocation_toolbox_tests.cpp
 * \brief Unit tests of the aligned host allocation, including the large arrays of a GPU build.
 * \author P. Gomes, D. Kavolis
 * \version 8.6.0 "Harrier"
 *
 * SU2 Project Website: https://su2code.github.io
 *
 * The SU2 Project is maintained by the SU2 Foundation
 * (http://su2foundation.org)
 *
 * Copyright 2012-2026, SU2 Contributors
 *
 * SU2 is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 *
 * SU2 is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU
 * Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with SU2. If not, see <http://www.gnu.org/licenses/>.
 */

#include "catch.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

#include "../../../Common/include/toolboxes/allocation_toolbox.hpp"

TEST_CASE("Aligned allocation", "[Toolboxes]") {
  /*--- Small, around the huge array threshold of a GPU build (4 MiB), and large; odd sizes on purpose. ---*/
  const std::vector<size_t> sizes = {1, 63, 4096, 100003, (size_t(4) << 20) - 8, (size_t(4) << 20), (size_t(4) << 20) + 8,
                                     (size_t(9) << 20) + 40, size_t(30000000)};

  for (const auto bytes : sizes) {
    const size_t n = (bytes + sizeof(double) - 1) / sizeof(double);

    /*--- Zero filled: every element, also the last one, is zero, and the array is as aligned as asked. ---*/
    auto* zeroed = MemoryAllocation::aligned_alloc<double, true>(64, n * sizeof(double));
    REQUIRE(zeroed != nullptr);
    CHECK(reinterpret_cast<uintptr_t>(zeroed) % 64 == 0);
    size_t nonZero = 0;
    for (size_t i = 0; i < n; ++i) nonZero += (zeroed[i] != 0.0);
    CHECK(nonZero == 0);

    /*--- Writable end to end, and not shared with the next allocation. ---*/
    auto* other = MemoryAllocation::aligned_alloc<double, true>(64, n * sizeof(double));
    REQUIRE(other != nullptr);
    for (size_t i = 0; i < n; ++i) zeroed[i] = static_cast<double>(i) + 1.0;
    nonZero = 0;
    for (size_t i = 0; i < n; ++i) nonZero += (other[i] != 0.0);
    CHECK(nonZero == 0);
    CHECK(zeroed[n - 1] == static_cast<double>(n));

    /*--- Not zero filled, writable. ---*/
    auto* raw = MemoryAllocation::aligned_alloc<double, false>(64, n * sizeof(double));
    REQUIRE(raw != nullptr);
    CHECK(reinterpret_cast<uintptr_t>(raw) % 64 == 0);
    for (size_t i = 0; i < n; ++i) raw[i] = 2.0;
    CHECK(raw[n - 1] == 2.0);

    /*--- Larger alignment than the default. ---*/
    auto* wide = MemoryAllocation::aligned_alloc<double, true>(4096, n * sizeof(double));
    REQUIRE(wide != nullptr);
    CHECK(reinterpret_cast<uintptr_t>(wide) % 4096 == 0);
    CHECK(wide[n - 1] == 0.0);

    MemoryAllocation::aligned_free(zeroed);
    MemoryAllocation::aligned_free(other);
    MemoryAllocation::aligned_free(raw);
    MemoryAllocation::aligned_free(wide);
  }

  /*--- Freeing a null pointer is fine, as with free(). ---*/
  MemoryAllocation::aligned_free(static_cast<double*>(nullptr));

  /*--- Allocate and free repeatedly, the way the vectors of the linear solvers are re-initialized. ---*/
  for (int rep = 0; rep < 20; ++rep) {
    auto* v = MemoryAllocation::aligned_alloc<double, true>(64, size_t(5000000) * sizeof(double));
    REQUIRE(v != nullptr);
    CHECK(v[4999999] == 0.0);
    v[0] = 1.0;
    MemoryAllocation::aligned_free(v);
  }
}

/*--- Without a visible GPU (a post-processing tool of a CUDA build) every call of the CUDA runtime fails, so freeing
 *    nothing must not make one. Run with CUDA_VISIBLE_DEVICES= to see it. ---*/
TEST_CASE("Freeing a null device or pinned pointer", "[Toolboxes]") {
  GPUMemoryAllocation::gpu_free(static_cast<double*>(nullptr));
  GPUMemoryAllocation::pinned_free(static_cast<double*>(nullptr));
}
