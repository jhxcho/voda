#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import os

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

HERE = os.path.dirname(os.path.abspath(__file__))

setup(
    name="voda_rasterization",
    packages=["voda_rasterization"],
    package_dir={"voda_rasterization": "python"},
    ext_modules=[
        CUDAExtension(
            name="voda_rasterization._C",
            sources=["csrc/gather.cu"],
            extra_compile_args={"nvcc": ["-I" + os.path.join(HERE, "third_party", "glm")]},
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
