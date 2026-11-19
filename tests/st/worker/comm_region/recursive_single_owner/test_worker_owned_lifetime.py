#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Worker-owned region lifetime across one orchestration run."""

from __future__ import annotations

import pytest
from simpler.comm_provider import RegionPartKind
from simpler.comm_region import RegionInstanceState
from simpler.worker import Worker

from ._helpers import (
    _RUNTIME,
    SUCCESS_PLATFORMS,
    _LifecycleEventKind,
    close_owned_workers,
    install_lifecycle_recorder,
)

_PAYLOAD_BYTES = 64
_COUNTER_BYTES = 128


def _event(kind: _LifecycleEventKind, resource_id: int, part: RegionPartKind) -> tuple[int, int, int]:
    return (int(kind), int(resource_id), int(part))


def _import_events(resource_id: int) -> list[tuple[int, int, int]]:
    return [
        _event(_LifecycleEventKind.IMPORT_PAYLOAD, resource_id, RegionPartKind.PAYLOAD),
        _event(_LifecycleEventKind.IMPORT_COUNTER, resource_id, RegionPartKind.COUNTER),
    ]


def _released_events(resource_id: int) -> list[tuple[int, int, int]]:
    return [
        *_import_events(resource_id),
        _event(_LifecycleEventKind.CLOSE_PAYLOAD, resource_id, RegionPartKind.PAYLOAD),
        _event(_LifecycleEventKind.CLOSE_COUNTER, resource_id, RegionPartKind.COUNTER),
        _event(_LifecycleEventKind.RELEASE_DISPATCH, resource_id, RegionPartKind.INVALID),
        _event(_LifecycleEventKind.RELEASE_ONCE_PAYLOAD, resource_id, RegionPartKind.PAYLOAD),
        _event(_LifecycleEventKind.RELEASE_ONCE_COUNTER, resource_id, RegionPartKind.COUNTER),
        _event(_LifecycleEventKind.RELEASE_RESULT, resource_id, RegionPartKind.INVALID),
    ]


def _assert_owned_region_live(worker: Worker, region, resource_id: int, events: list[tuple[int, int, int]]) -> None:
    instance = region._instance
    registry = worker._region_instance_registry
    assert events == _import_events(resource_id)
    assert instance.state is RegionInstanceState.LIVE
    assert region.expired is False
    assert id(instance) in registry._instances
    assert registry._run_scopes[id(instance)] is registry.worker_scope


@pytest.mark.platforms(SUCCESS_PLATFORMS)
@pytest.mark.device_count(1)
@pytest.mark.runtime(_RUNTIME)
def test_worker_owned_region_survives_one_run_until_close(st_platform, st_device_ids):
    worker = Worker(
        level=3,
        device_ids=[int(st_device_ids[0])],
        num_sub_workers=0,
        platform=st_platform,
        runtime=_RUNTIME,
    )
    recorder = None
    primary = None
    try:
        recorder = install_lifecycle_recorder(worker)
        worker.init()
        region = worker._create_owned_worker_chip_region(
            worker_id=0,
            payload_bytes=_PAYLOAD_BYTES,
            counter_bytes=_COUNTER_BYTES,
        )
        resource_id = int(region._instance.provider_resource_id)
        assert resource_id != 0
        created = recorder.events()
        _assert_owned_region_live(worker, region, resource_id, created)

        ran = False

        def orch(_handle, _args, _cfg):
            nonlocal ran
            ran = True

        worker.run(orch)
        assert ran
        after_run = recorder.events()
        _assert_owned_region_live(worker, region, resource_id, after_run)

        close_owned_workers(None, worker)
        after_close = recorder.events()
        assert after_close == _released_events(resource_id)
        assert worker._region_instance_registry._instances == {}
        assert region._instance.state is RegionInstanceState.CLOSED
    except BaseException as exc:
        primary = exc
        raise
    finally:
        try:
            close_owned_workers(primary, worker)
        finally:
            if recorder is not None and recorder.restore is not None:
                recorder.restore()
