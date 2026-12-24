/*!
 * \file device_copy.hpp
 * \brief Device copy of host data for the unit tests of the kernels.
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
#include <vector>

#include "catch.hpp"

#include "../../Common/include/containers/CDeviceBuffer.hpp"

/*--- Array of n elements on the device (at least one is allocated, so that get() is never null). ---*/
template <class T>
class DeviceCopy {
  CDeviceBuffer<T> buffer_;
  size_t n_ = 0;

 public:
  explicit DeviceCopy(size_t n) : n_(n) {
    buffer_.Resize(std::max<size_t>(1, n));
    REQUIRE(buffer_.get() != nullptr);
  }
  explicit DeviceCopy(const std::vector<T>& host) : DeviceCopy(host.size()) { Up(host); }
  DeviceCopy(const T* host, size_t n) : DeviceCopy(std::vector<T>(host, host + n)) {}

  T* get() const { return buffer_.get(); }

  /*--- Copy of host data of the size of the array. ---*/
  void Up(const std::vector<T>& host) {
    buffer_.Upload(host.data(), n_);
    REQUIRE(cudaGetLastError() == cudaSuccess);
  }
  /*--- As Up, checking the size. ---*/
  void Set(const std::vector<T>& host) {
    REQUIRE(host.size() == n_);
    Up(host);
  }

  std::vector<T> Download() const {
    std::vector<T> host(n_);
    buffer_.Download(host.data(), n_);
    REQUIRE(cudaGetLastError() == cudaSuccess);
    return host;
  }
};
