# Third-party notices

The CUDA selective scan is derived from VMamba, revision `2ed52ead062a51a64521ed3871d52914bf532876`, including selective-scan code from Mamba. The MambaCAD-3D changes implement FP32 backward reduction in a fixed order and bind it to the original forward kernel. [VMamba source](https://github.com/MzeroMiko/VMamba/tree/2ed52ead062a51a64521ed3871d52914bf532876/kernels/selective_scan) · [VMamba MIT license](VMamba.txt)

Mamba is copyright 2023 Tri Dao and Albert Gu and is licensed under Apache 2.0. The NVIDIA copyright and redistribution terms for the CUB helper are preserved in its source file. [Mamba license](https://github.com/state-spaces/mamba/blob/main/LICENSE) · [Apache License 2.0](Apache-2.0.txt) · [NVIDIA notice](../mambacad/ops/csrc/uninitialized_copy.cuh)
