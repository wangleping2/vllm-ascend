# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Compatibility surface for the public device-neutral host backend."""

from vllm.distributed.lwd.host import (
    LwdHostTransferQueue,
    lwd_data_plane_comm,
    lwd_data_plane_is_host,
    lwd_destroy_host_channels,
    lwd_dp_endpoint_rank,
    lwd_get_host_io,
    lwd_host_channels,
    lwd_host_channels_initialized,
    lwd_init_host_channels,
    lwd_set_peer_restart_handler,
    lwd_warm_up_host_channels,
)

__all__ = [
    "LwdHostTransferQueue",
    "lwd_data_plane_comm",
    "lwd_data_plane_is_host",
    "lwd_destroy_host_channels",
    "lwd_dp_endpoint_rank",
    "lwd_get_host_io",
    "lwd_host_channels",
    "lwd_host_channels_initialized",
    "lwd_init_host_channels",
    "lwd_set_peer_restart_handler",
    "lwd_warm_up_host_channels",
]
