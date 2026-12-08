# Copyright 2024 Bloomberg Finance L.P.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# SPDX-License-Identifier: Apache-2.0

"""
Utility functions to manage multi-device training
"""

import os
import platform
import subprocess
import sys

import importlib.metadata
import gpustat
import torch.cuda
import torch.distributed
from loguru import logger


def world_size() -> int:
    """Returns the total number of processes in a distributed job (num_nodes x gpus_per_node).
    Returns 1 in a non-distributed job.
    """
    return int(os.environ.get("WORLD_SIZE", "1"))


def is_distributed() -> bool:
    """Returns True iff this is a distributed job (more than one process)."""
    return world_size() > 1


def local_rank() -> int:
    """Returns the local rank of the current process in a distributed job.
    Returns 0 (local primary) for non-distributed jobs.
    """
    return int(os.environ.get("LOCAL_RANK", "0"))


def global_rank() -> int:
    """Returns the global rank of the current process in a distributed job.
    Returns 0 (global primary) for non-distributed jobs.
    """
    return int(os.environ.get("RANK", local_rank()))


def barrier():
    """Synchronizes all processes. Set GPU with local_rank to perform barrier used by this process."""
    torch.distributed.barrier(device_ids=[local_rank()])


def get_cuda_version():
    """Get the installed CUDA version."""
    try:
        output = subprocess.check_output(["nvcc", "--version"]).decode("utf-8")
        version_line = output.strip().split("\n")[-1]
        version = version_line.split(" ")[-1]
        return version
    except Exception as e:
        logger.info(f"Cannot detect CUDA version. Exception occured: {e}")
        return "N/A"


def log_runtime_info():
    # Get Python runtime information
    python_version = sys.version
    python_implementation = platform.python_implementation()
    python_build = platform.python_build()

    # Get installed package versions
    installed_packages = [
         (d.metadata["Name"], d.version) for d in importlib.metadata.distributions()
    ]


    # logger.info diagnostics
    logger.info("Python Version: {}".format(python_version))
    logger.info("Python Implementation: {}".format(python_implementation))
    logger.info("Python Build: {}".format(python_build))

    logger.info(f"Installed Packages: {installed_packages}")

    logger.info(f"CUDA version: {get_cuda_version()}")
    logger.info(f"Is CUDA available for Torch?: {torch.cuda.is_available()}")

    logger.info(f"World size: {world_size()}")


def print_gpu_stats():
    gpustat.cli.main([])

def supports_flash_attention(device_id=0):
    """Check if a GPU supports FlashAttention."""
    major, _ = torch.cuda.get_device_capability(device_id)
    
    # Ampere (SM 8.x) or newer (Hopper SM 9.0, Blackwell SM 10.x/12.x).
    # DocPrune's CTP needs flash_attention_2: the attention importance it uses is computed only there.
    return major >= 8
