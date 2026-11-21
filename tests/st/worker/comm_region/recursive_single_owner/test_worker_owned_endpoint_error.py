#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""An on-card endpoint error poisons one worker-owned region and leaves the worker usable.

The case verifies that a fatal error inside an on-card task, reported as
``L3-L2 endpoint error ... region=<id>``, poisons only that worker-owned region
and leaves the worker able to use a region the fault did not target.

The case is skipped. On a5 onboard, as observed so far, the host receives only
a numeric error code for that fatal, and the fatal resets the device, so every
resident region on the worker is no longer usable.
"""

from __future__ import annotations

import pytest
from simpler.comm_region import NotifyOp, RegionInstanceState, WaitCmp
from simpler.worker import Worker

from ._cross_run_helpers import (
    _CHANNEL_DATA,
    _CHANNEL_STOP,
    _COMPLETION_COUNTER,
    _COUNTER_BYTES,
    _DATA_READY_COUNTER,
    _HEADER_BYTES,
    _INPUT_OFFSET,
    _NBYTES,
    _OUTPUT_OFFSET,
    _PAYLOAD_BYTES,
    _RUNTIME,
    SUCCESS_PLATFORMS,
    _LifecycleEventKind,
    _stream_config,
    assert_payload_bytes_equal,
    build_cross_run_chip_callable,
    close_owned_workers,
    cross_run_task_args,
    expected_output_bytes,
    host_bytes,
    input_bytes,
    install_lifecycle_recorder,
    write_header,
)

# Bounds the wait for a completion value the device task publishes after a data round.
_COMPLETION_WAIT_S = 5.0
# One data round at sequence 1, then STOP at sequence 2, leaves data_ready at 2.
_RUN1_START_SEQ = 1
_RUN1_STOP_SEQ = 2
# The faulting task waits for the next sequence, then reads past the payload.
_FAULT_SEQ = _RUN1_STOP_SEQ + 1
# Starts past the end of the payload, so the device input read fails immediately.
_OUT_OF_RANGE_INPUT_OFFSET = _PAYLOAD_BYTES + 4096
# A fresh region's counters are still zero, so its first sequence is 1.
_FRESH_START_SEQ = 1
_DATA_ROUND = 1
_PROBE_BYTES = 64
_OUTPUT_PREFIX_BYTES = 16

_IMPORT_KINDS = (
    int(_LifecycleEventKind.IMPORT_PAYLOAD),
    int(_LifecycleEventKind.IMPORT_COUNTER),
)
_RELEASE_KINDS = (
    int(_LifecycleEventKind.CLOSE_PAYLOAD),
    int(_LifecycleEventKind.CLOSE_COUNTER),
    int(_LifecycleEventKind.RELEASE_DISPATCH),
    int(_LifecycleEventKind.RELEASE_ONCE_PAYLOAD),
    int(_LifecycleEventKind.RELEASE_ONCE_COUNTER),
    int(_LifecycleEventKind.RELEASE_RESULT),
)


def _exception_text(exc: BaseException) -> str:
    lines: list[str] = []
    seen: set[int] = set()
    pending: list[BaseException] = [exc]
    while pending:
        current = pending.pop(0)
        if id(current) in seen:
            continue
        seen.add(id(current))
        lines.append(f"{type(current).__name__}: {current}")
        for note in getattr(current, "__notes__", ()):
            lines.append(str(note))
        cause = current.__cause__
        context = current.__context__
        if cause is not None:
            pending.append(cause)
        if context is not None and context is not cause:
            pending.append(context)
    return "\n".join(lines)


def _events_for(events: list[tuple[int, int, int]], resource_id: int) -> list[tuple[int, int, int]]:
    return [event for event in events if event[1] == int(resource_id)]


def _assert_imports_only(events: list[tuple[int, int, int]], id_a: int, id_b: int) -> None:
    assert len(events) == 4
    assert {event[1] for event in events} == {id_a, id_b}
    for resource_id in (id_a, id_b):
        owned = _events_for(events, resource_id)
        assert [kind for kind, _resource, _part in owned] == list(_IMPORT_KINDS)
        assert not any(kind in _RELEASE_KINDS for kind, _resource, _part in owned)


def _assert_closed_once(events: list[tuple[int, int, int]], id_a: int, id_b: int) -> None:
    assert len(events) == 16
    assert {event[1] for event in events} == {id_a, id_b}
    expected = list(_IMPORT_KINDS) + list(_RELEASE_KINDS)
    for resource_id in (id_a, id_b):
        owned = _events_for(events, resource_id)
        counts = {kind: 0 for kind in expected}
        for kind, _resource, _part in owned:
            assert kind in counts
            counts[kind] += 1
        assert counts == {kind: 1 for kind in expected}
        assert len(owned) == len(expected)


def _submit_chip(orch_handle, chip_handle, region, cfg, *, input_offset: int, start_seq: int) -> None:
    orch_handle.submit_next_level(
        chip_handle,
        cross_run_task_args(
            region,
            input_offset=int(input_offset),
            output_offset=_OUTPUT_OFFSET,
            start_seq=int(start_seq),
        ),
        cfg,
        worker=0,
    )


def _write_header(region, seq: int, opcode: int) -> None:
    header = host_bytes(_HEADER_BYTES)
    write_header(header, seq, opcode)
    region.payload_write(0, header)


def _finish_data_round(region, seq: int, round_idx: int) -> bytes:
    region.payload_write(_INPUT_OFFSET, input_bytes(round_idx))
    _write_header(region, seq, _CHANNEL_DATA)
    region.counter(_DATA_READY_COUNTER).notify(seq, NotifyOp.Set)
    region.counter(_COMPLETION_COUNTER).wait(seq, WaitCmp.GE, timeout=_COMPLETION_WAIT_S)
    output = host_bytes(_NBYTES)
    region.payload_read(_OUTPUT_OFFSET, output)
    assert_payload_bytes_equal(output, expected_output_bytes(round_idx))
    return bytes(output)


def _send_stop(region, stop_seq: int) -> None:
    _write_header(region, stop_seq, _CHANNEL_STOP)
    region.counter(_DATA_READY_COUNTER).notify(stop_seq, NotifyOp.Set)


def _run_one_round(worker: Worker, chip_handle, region, *, start_seq: int, round_idx: int) -> bytes:
    captured: dict[str, bytes] = {}

    def orch(orch_handle, _args, cfg) -> None:
        _submit_chip(
            orch_handle,
            chip_handle,
            region,
            cfg,
            input_offset=_INPUT_OFFSET,
            start_seq=start_seq,
        )
        captured["output"] = _finish_data_round(region, start_seq, round_idx)
        _send_stop(region, start_seq + 1)

    worker.run(orch, args=None, config=_stream_config())
    return captured["output"]


def _run_out_of_range(worker: Worker, chip_handle, region, *, start_seq: int) -> str:
    def orch(orch_handle, _args, cfg) -> None:
        _submit_chip(
            orch_handle,
            chip_handle,
            region,
            cfg,
            input_offset=_OUT_OF_RANGE_INPUT_OFFSET,
            start_seq=start_seq,
        )
        _write_header(region, start_seq, _CHANNEL_DATA)
        region.counter(_DATA_READY_COUNTER).notify(start_seq, NotifyOp.Set)

    with pytest.raises(BaseException) as caught:  # noqa: PT011
        worker.run(orch, args=None, config=_stream_config())
    return _exception_text(caught.value)


def _poison_message(region, resource_id: int) -> str:
    with pytest.raises(RuntimeError) as caught:
        region.descriptor_scalars()
    message = str(caught.value)
    assert message == f"L3-L2 worker-owned region {resource_id} is poisoned"
    return message


def _host_payload_roundtrip(worker: Worker, region) -> None:
    # Non-zero bytes, so an unread buffer cannot compare equal.
    pattern = host_bytes(_PROBE_BYTES)
    for index in range(_PROBE_BYTES):
        pattern[index] = index + 1
    observed = host_bytes(_PROBE_BYTES)
    with worker._worker_chip_region_host_access():
        region.payload_write(0, pattern)
        region.payload_read(0, observed)
    assert_payload_bytes_equal(observed, bytes(pattern))


@pytest.mark.skip(
    reason=(
        "This test depends on on-card fatal-error text reaching the host. On a5 onboard, "
        "as observed so far, the host receives only a numeric error code, and that fatal "
        "error resets the device, invalidating every resident region on the worker."
    )
)
@pytest.mark.platforms(SUCCESS_PLATFORMS)
@pytest.mark.device_count(1)
@pytest.mark.runtime(_RUNTIME)
def test_worker_owned_endpoint_error_keeps_the_worker_usable(st_platform, st_device_ids):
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
        chip_handle = worker.register(build_cross_run_chip_callable(st_platform))
        worker.init()
        region_a = worker._create_owned_worker_chip_region(
            worker_id=0,
            payload_bytes=_PAYLOAD_BYTES,
            counter_bytes=_COUNTER_BYTES,
        )
        region_b = worker._create_owned_worker_chip_region(
            worker_id=0,
            payload_bytes=_PAYLOAD_BYTES,
            counter_bytes=_COUNTER_BYTES,
        )
        id_a = int(region_a._instance.provider_resource_id)
        id_b = int(region_b._instance.provider_resource_id)
        assert id_a != id_b
        desc_a = tuple(region_a.descriptor_scalars())
        desc_b = tuple(region_b.descriptor_scalars())
        created = recorder.events()
        _assert_imports_only(created, id_a, id_b)
        print(
            f"id_a={id_a} id_b={id_b} input_offset={_OUT_OF_RANGE_INPUT_OFFSET} "
            f"desc_a={desc_a!r} desc_b={desc_b!r} events_created={created!r}",
            flush=True,
        )

        _run_one_round(worker, chip_handle, region_a, start_seq=_RUN1_START_SEQ, round_idx=_DATA_ROUND)

        fault_text = _run_out_of_range(worker, chip_handle, region_a, start_seq=_FAULT_SEQ)
        print(fault_text, flush=True)
        assert "L3-L2 endpoint error" in fault_text
        assert f"region={id_a}" in fault_text

        assert region_a._instance.data_plane_error is not None
        poison_text = _poison_message(region_a, id_a)
        print(poison_text, flush=True)
        assert region_b._instance.data_plane_error is None
        _host_payload_roundtrip(worker, region_b)

        assert worker._ordered_cleanup_error is None

        bypass_output = _run_one_round(worker, chip_handle, region_b, start_seq=_FRESH_START_SEQ, round_idx=_DATA_ROUND)

        before_close = recorder.events()
        _assert_imports_only(before_close, id_a, id_b)

        close_owned_workers(None, worker)
        after_close = recorder.events()
        _assert_closed_once(after_close, id_a, id_b)
        assert worker._region_instance_registry._instances == {}
        assert region_a._instance.state is RegionInstanceState.CLOSED
        assert region_b._instance.state is RegionInstanceState.CLOSED
        print(
            f"poison_message={poison_text!r} events_before_close={before_close!r} "
            f"events_after_close={after_close!r} "
            f"bypass_output_prefix={bypass_output[:_OUTPUT_PREFIX_BYTES]!r}",
            flush=True,
        )
    except BaseException as exc:
        primary = exc
        raise
    finally:
        try:
            close_owned_workers(primary, worker)
        finally:
            if recorder is not None and recorder.restore is not None:
                recorder.restore()
