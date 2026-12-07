/*!
 * \file graph_coloring_tests.cpp
 * \brief Unit tests of colorSparsePattern: the one-pass first-fit path against the general algorithm.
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

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <random>
#include <vector>

#include "../../../Common/include/toolboxes/graph_toolbox.hpp"

namespace {

/*--- The general algorithm of colorSparsePattern (one bit array per color, first fit, no balancing), as it was
 * before the one-pass path was added. Returns the indices of each color, empty if a color limit is hit. ---*/
std::vector<std::vector<unsigned long>> ReferenceColoring(const CCompressedSparsePatternUL& pattern, size_t groupSize,
                                                         bool includeOuterIdx, size_t maxColors) {
  const unsigned long nOuter = pattern.getOuterSize();
  const unsigned long minIdx = pattern.getMinInnerIdx();
  const unsigned long nInner = pattern.getMaxInnerIdx() + 1 - minIdx;
  std::vector<unsigned char> idxColor(nOuter);
  std::vector<std::vector<bool>> innerInColor(1, std::vector<bool>(nInner, false));
  size_t nColor = 1;
  const auto outerPtr = pattern.outerPtr();
  const auto innerIdx = pattern.innerIdx();

  for (unsigned long iOuter = 0; iOuter < nOuter; iOuter += groupSize) {
    const unsigned long grpEnd = std::min<unsigned long>(iOuter + groupSize, nOuter);
    size_t color = 0;
    for (; color < nColor; ++color) {
      bool free = true;
      if (includeOuterIdx) {
        for (auto k = iOuter; k < grpEnd && free; ++k) free = !innerInColor[color][k];
      }
      for (auto k = outerPtr[iOuter]; k < outerPtr[grpEnd] && free; ++k) free = !innerInColor[color][innerIdx[k] - minIdx];
      if (free) break;
    }
    if (color == nColor) {
      ++nColor;
      if (nColor == maxColors) return {};
      innerInColor.emplace_back(nInner, false);
    }
    for (auto k = iOuter; k < grpEnd; ++k) idxColor[k] = static_cast<unsigned char>(color);
    for (auto k = outerPtr[iOuter]; k < outerPtr[grpEnd]; ++k) innerInColor[color][innerIdx[k] - minIdx] = true;
  }

  std::vector<std::vector<unsigned long>> result(nColor);
  for (unsigned long i = 0; i < nOuter; ++i) result[idxColor[i]].push_back(i);
  return result;
}

/*--- Symmetric adjacency (diagonal not included) of a random graph with the given mean degree. ---*/
CCompressedSparsePatternUL RandomAdjacency(unsigned long n, double meanDegree, unsigned seed) {
  std::mt19937 gen(seed);
  std::vector<std::vector<su2uint>> adj(n);
  const auto nEdges = static_cast<unsigned long>(n * meanDegree / 2);
  std::uniform_int_distribution<unsigned long> pick(0, n - 1);
  for (unsigned long e = 0; e < nEdges; ++e) {
    /*--- Mostly local edges, as in a mesh, some long ones. ---*/
    const auto i = pick(gen);
    const auto j = (e % 5 == 0) ? pick(gen) : std::min(n - 1, i + 1 + pick(gen) % 12);
    if (i == j) continue;
    adj[i].push_back(j);
    adj[j].push_back(i);
  }
  std::vector<su2uint> ptr(1, 0), idx;
  for (auto& row : adj) {
    std::sort(row.begin(), row.end());
    row.erase(std::unique(row.begin(), row.end()), row.end());
    idx.insert(idx.end(), row.begin(), row.end());
    ptr.push_back(static_cast<su2uint>(idx.size()));
  }
  return CCompressedSparsePatternUL(ptr, idx);
}

template <size_t MaxColors = 255>
void CheckAgainstReference(const CCompressedSparsePatternUL& pattern, size_t groupSize, bool includeOuterIdx) {
  const auto ref = ReferenceColoring(pattern, groupSize, includeOuterIdx, MaxColors);
  const auto result = colorSparsePattern<unsigned char, MaxColors>(pattern, groupSize, includeOuterIdx, false);

  if (ref.empty()) {
    CHECK(result.getNumNonZeros() == 0);
    return;
  }
  REQUIRE(result.getOuterSize() == ref.size());
  for (size_t c = 0; c < ref.size(); ++c) {
    REQUIRE(static_cast<size_t>(result.getNumNonZeros(c)) == ref[c].size());
    for (size_t k = 0; k < ref[c].size(); ++k) {
      if (result.getInnerIdx(c, k) != ref[c][k]) {
        FAIL("The coloring differs from the general algorithm at color " << c << ", entry " << k);
      }
    }
  }
}

}  // namespace

TEST_CASE("Sparse pattern coloring, one-pass first fit equals the general algorithm", "[Coloring]") {
  SECTION("adjacency of random graphs, points as colored entities and as inner indices") {
    for (unsigned seed : {1u, 2u, 3u}) {
      const auto pattern = RandomAdjacency(5000, 7.0, seed);
      CheckAgainstReference(pattern, 1, true);
      CheckAgainstReference(pattern, 1, false);
    }
  }

  SECTION("groups of rows") {
    const auto pattern = RandomAdjacency(4001, 6.0, 11);
    for (size_t group : {2, 3, 4}) {
      CheckAgainstReference(pattern, group, false);
    }
  }

  SECTION("more than 64 colors falls back to the general algorithm") {
    /*--- A clique of 90 points needs 90 colors, with a random graph around it. ---*/
    const unsigned long n = 400, clique = 90;
    std::vector<su2uint> ptr(1, 0), idx;
    for (unsigned long i = 0; i < n; ++i) {
      for (unsigned long j = 0; j < n; ++j) {
        if (i == j) continue;
        const bool inClique = i < clique && j < clique;
        const bool nearby = (i >= clique || j >= clique) && (i + 1 == j || j + 1 == i);
        if (inClique || nearby) idx.push_back(j);
      }
      ptr.push_back(static_cast<su2uint>(idx.size()));
    }
    const CCompressedSparsePatternUL pattern(ptr, idx);
    CheckAgainstReference(pattern, 1, true);
    CheckAgainstReference(pattern, 1, false);
  }

  SECTION("the color limit gives an empty pattern, as before") {
    const unsigned long n = 120;
    std::vector<su2uint> ptr(1, 0), idx;
    for (unsigned long i = 0; i < n; ++i) {
      for (unsigned long j = 0; j < n; ++j) {
        if (i != j) idx.push_back(j);
      }
      ptr.push_back(static_cast<su2uint>(idx.size()));
    }
    const CCompressedSparsePatternUL pattern(ptr, idx);
    CheckAgainstReference<16>(pattern, 1, true);
    CheckAgainstReference<64>(pattern, 1, true);
  }

  SECTION("a coloring is valid: no two neighbors share a color") {
    const auto pattern = RandomAdjacency(3000, 8.0, 5);
    std::vector<unsigned char> idxColor;
    const auto colors = colorSparsePattern(pattern, 1, true, false, &idxColor);
    REQUIRE(colors.getNumNonZeros() == 3000);
    for (unsigned long i = 0; i < 3000; ++i) {
      for (const auto j : pattern.getInnerIter(i)) CHECK(idxColor[i] != idxColor[j]);
    }
  }
}
