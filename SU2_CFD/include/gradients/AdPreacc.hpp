/*!
 * \file AdPreacc.hpp
 * \brief Preaccumulation policy of the host code that is shared with the device.
 * \author P. Gomes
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

#include <utility>

#include "../../../Common/include/parallelization/omp_structure.hpp"
#include "../../../Common/include/basic_types/ad_structure.hpp"

namespace detail {

/*!
 * \brief Preaccumulation policy for the host: forwards to the AD:: functions (empty in non-AD builds).
 * \note The policy is used by gg::greenGaussPoint at the places where the original code made the calls.
 */
struct AdPreacc {
  /*--- Cannot preaccumulate if hybrid parallel due to shared reading. ---*/
  static void Start() {
    if (omp_get_num_threads() == 1) AD::StartPreacc();
  }
  template <class T>
  static void In(T&& data) {
    AD::SetPreaccIn(std::forward<T>(data));
  }
  template <class T>
  static void InArray(const T& data, size_t size) {
    AD::SetPreaccIn(data, size);
  }
  template <class T>
  static void Out(T&& data) {
    AD::SetPreaccOut(std::forward<T>(data));
  }
  /*--- Output given as a static container (e.g. VectorDbl), see setPreaccOut. ---*/
  template <class T>
  static void OutVector(T& data) {
    setPreaccOut(data, data.size());
  }
  /*--- Output given as a static container of which only the first "size" entries are used. ---*/
  template <class T>
  static void OutVector(T& data, size_t size) {
    setPreaccOut(data, size);
  }
  /*--- For the regions that were started unconditionally by the original code. ---*/
  static void StartUnguarded() { AD::StartPreacc(); }
  static void End() { AD::EndPreacc(); }
};

}  // namespace detail
