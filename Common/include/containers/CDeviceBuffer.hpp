/*!
 * \file CDeviceBuffer.hpp
 * \brief Owners of device memory and of page-locked host memory.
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

#include <cstddef>
#include <utility>

#include "../toolboxes/allocation_toolbox.hpp"

#ifdef HAVE_CUDA

/*!
 * \class CDeviceBuffer
 * \brief Owned array in device memory, usable from host and CUDA sources. The elements are not initialized and are
 *        not kept when the size changes. The copies are synchronous.
 * \note Errors of cudaFree are ignored, the CUDA runtime may be shut down when static objects are destroyed.
 */
template <class T>
class CDeviceBuffer {
  T* ptr_ = nullptr;
  size_t size_ = 0;
  size_t uploaded_ = 0;

  void Free() noexcept {
    if (ptr_ != nullptr) (void)cudaFree(ptr_);
    ptr_ = nullptr;
    size_ = 0;
  }

 public:
  CDeviceBuffer() = default;
  ~CDeviceBuffer() { Free(); }
  CDeviceBuffer(CDeviceBuffer&& other) noexcept { *this = std::move(other); }
  CDeviceBuffer& operator=(CDeviceBuffer&& other) noexcept {
    std::swap(ptr_, other.ptr_);
    std::swap(size_, other.size_);
    std::swap(uploaded_, other.uploaded_);
    return *this;
  }

  /*! \brief Allocate exactly n elements. */
  void Resize(size_t n) {
    if (n == size_) return;
    Free();
    if (n > 0) gpuErrChk(cudaMalloc(&ptr_, n * sizeof(T)));
    size_ = n;
  }

  /*! \brief Allocate if there are fewer than n elements, a larger allocation is kept. */
  void Reserve(size_t n) {
    if (n > size_) Resize(n);
  }

  /*! \brief Set the bytes of the whole allocation to zero. */
  void Zero() {
    if (size_ > 0) gpuErrChk(cudaMemset(ptr_, 0, size_ * sizeof(T)));
  }

  /*! \brief Reserve(n) and copy n elements from the host. */
  T* Upload(const T* host, size_t n) {
    Reserve(n);
    if (n > 0) gpuErrChk(cudaMemcpy(ptr_, host, n * sizeof(T), cudaMemcpyHostToDevice));
    uploaded_ += n * sizeof(T);
    return ptr_;
  }

  /*! \brief Copy the first n elements to the host. */
  void Download(T* host, size_t n) const {
    if (n > 0) gpuErrChk(cudaMemcpy(host, ptr_, n * sizeof(T), cudaMemcpyDeviceToHost));
  }

  T* get() const { return ptr_; }
  size_t size() const { return size_; }
  /*! \brief Bytes copied to the device by Upload. */
  size_t Uploaded() const { return uploaded_; }
};

/*!
 * \class CPinnedBuffer
 * \brief Owned array in page-locked host memory (staging of copies). Same allocation rules as CDeviceBuffer.
 */
template <class T>
class CPinnedBuffer {
  T* ptr_ = nullptr;
  size_t size_ = 0;

  void Free() noexcept {
    if (ptr_ != nullptr) (void)cudaFreeHost(ptr_);
    ptr_ = nullptr;
    size_ = 0;
  }

 public:
  CPinnedBuffer() = default;
  ~CPinnedBuffer() { Free(); }
  CPinnedBuffer(CPinnedBuffer&& other) noexcept { *this = std::move(other); }
  CPinnedBuffer& operator=(CPinnedBuffer&& other) noexcept {
    std::swap(ptr_, other.ptr_);
    std::swap(size_, other.size_);
    return *this;
  }

  /*! \brief Allocate exactly n elements. */
  void Resize(size_t n) {
    if (n == size_) return;
    Free();
    if (n > 0) gpuErrChk(cudaMallocHost(&ptr_, n * sizeof(T)));
    size_ = n;
  }

  /*! \brief Allocate if there are fewer than n elements, a larger allocation is kept. */
  void Reserve(size_t n) {
    if (n > size_) Resize(n);
  }

  T* get() const { return ptr_; }
  size_t size() const { return size_; }
};

#endif  // HAVE_CUDA
