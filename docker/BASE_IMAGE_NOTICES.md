<!-- SPDX-License-Identifier: MIT -->
# Container base and operating-system notices

The runtime image is built from `nvidia/cuda:12.8.1-cudnn-runtime-ubuntu24.04`.
That base image, the NVIDIA CUDA/cuDNN components, Ubuntu packages, RAPIDS,
cuVS, Python, and Python wheels retain their respective upstream licenses and
terms. The repository's Apache-2.0 and MIT licenses do not relicense them.

Before redistributing an image, inspect the license material installed under
`/usr/share/doc`, retain the NVIDIA container notices supplied by the base
image, and generate the Python package inventory described in
`docs/deployment.md`. The generated inventory is informational and does not
replace review of the corresponding upstream license texts.
