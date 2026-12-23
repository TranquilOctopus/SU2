/*!
 * \file block_diff.hpp
 * \brief Comparison of two arrays made of blocks, for the tests of the device edge loops.
 * \version 8.6.0 "Harrier"
 *
 * SU2 Project Website: https://su2code.github.io
 *
 * The SU2 Project is maintained by the SU2 Foundation
 * (http://su2foundation.org)
 *
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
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

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>

namespace ef_device {

/*!
 * \brief Difference between two arrays made of blocks (the rows of the residual, the blocks of the matrix).
 */
struct BlockDiff {
  double maxRelBlock = 0.0;   /*!< \brief Largest difference of a block relative to the largest entry of the block. */
  double maxRelGlobal = 0.0;  /*!< \brief Largest difference relative to the largest entry of the whole array. */
  double maxAbs = 0.0;        /*!< \brief Largest absolute difference. */
  size_t nBitwise = 0;        /*!< \brief Number of entries that are identical bit by bit. */
  size_t nTotal = 0;
  size_t nNonFinite = 0;      /*!< \brief Entries that are not finite in either array. */
};

inline BlockDiff CompareBlocks(const double* a, const double* b, size_t nBlocks, size_t blockSize) {
  BlockDiff d;
  double globalMax = 0.0;
  for (size_t k = 0; k < nBlocks * blockSize; ++k) globalMax = std::max(globalMax, std::max(std::abs(a[k]), std::abs(b[k])));
  for (size_t iBlock = 0; iBlock < nBlocks; ++iBlock) {
    double scale = 0.0, diff = 0.0;
    for (size_t k = 0; k < blockSize; ++k) {
      const double x = a[iBlock * blockSize + k], y = b[iBlock * blockSize + k];
      if (!std::isfinite(x) || !std::isfinite(y)) ++d.nNonFinite;
      scale = std::max(scale, std::max(std::abs(x), std::abs(y)));
      diff = std::max(diff, std::abs(x - y));
      d.nBitwise += (std::memcmp(&x, &y, sizeof(double)) == 0);
      ++d.nTotal;
    }
    d.maxAbs = std::max(d.maxAbs, diff);
    if (scale > 0.0) d.maxRelBlock = std::max(d.maxRelBlock, diff / scale);
  }
  if (globalMax > 0.0) d.maxRelGlobal = d.maxAbs / globalMax;
  return d;
}

}  // namespace ef_device
