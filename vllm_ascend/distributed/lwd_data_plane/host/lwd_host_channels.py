# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Compatibility imports for the public LWD host channel registry."""

from vllm.distributed.lwd.host.lwd_host_channels import (
    LWD_SUBMIT_WAIT_READY_S,
    lwd_add_runtime_connection,
    lwd_data_plane_comm,
    lwd_data_plane_is_host,
    lwd_destroy_host_channels,
    lwd_dp_endpoint_rank,
    lwd_get_host_io,
    lwd_host_channels_initialized,
    lwd_host_has_io,
    lwd_init_host_channels,
    lwd_reset_peer_connection,
    lwd_set_peer_restart_handler,
    lwd_warm_up_host_channels,
)

__all__ = [
    "LWD_SUBMIT_WAIT_READY_S",
    "lwd_add_runtime_connection",
    "lwd_data_plane_comm",
    "lwd_data_plane_is_host",
    "lwd_destroy_host_channels",
    "lwd_dp_endpoint_rank",
    "lwd_get_host_io",
    "lwd_host_channels_initialized",
    "lwd_host_has_io",
    "lwd_init_host_channels",
    "lwd_reset_peer_connection",
    "lwd_set_peer_restart_handler",
    "lwd_warm_up_host_channels",
]
