/******************************************************************************
 * Copyright (c) 2023, Tri Dao.
 * Modified for MambaCAD-3D: fixed-order FP32 backward reductions.
 ******************************************************************************/
#include "selective_scan_bwd_kernel_oflex.cuh"

template void selective_scan_bwd_cuda<1, float, float, float>(SSMParamsBwd &params, cudaStream_t stream);
