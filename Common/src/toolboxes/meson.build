common_src += files(['CLinearPartitioner.cpp',
                     'printing_toolbox.cpp',
                     'C1DInterpolation.cpp',
                     'CSquareMatrixCM.cpp',
                     'CSymmetricMatrix.cpp',
                     'SwapBytes.cpp'])

if get_option('enable-cuda')
  # Optional profile of the multigrid cycle (SU2_GPU_MG_PROF), needs the CUDA runtime and NVTX.
  common_cuda_src += files(['CMGProfile.cu'])
endif

subdir('MMS')
subdir('fem')
