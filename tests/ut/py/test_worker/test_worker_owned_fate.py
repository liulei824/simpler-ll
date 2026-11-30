# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Worker-owned fate: sweep record, dead peer, and the three refusal messages."""

from __future__ import annotations

import ctypes
from types import SimpleNamespace
from typing import Any

import pytest
from simpler import comm_region
from simpler import worker as worker_module
from simpler.buffer import mint_owner_instance_id, wrap_fork_inherited
from simpler.comm_provider import ProviderReleaseResult, ProviderReleaseStatus
from simpler.comm_region import NotifyOp, RegionInstanceState, WaitCmp, WorkerOwnedRegionReason

from test_worker import test_worker_chip_orch_comm as _chip_tests
from test_worker.test_worker_chip_orch_comm import _make_started_sim_worker, _release_started_worker


@pytest.fixture(autouse=True)
def _fake_region_runtime_facts(monkeypatch):
    real_posix_object_size = worker_module._posix_object_size

    def _posix_object_size(token: str) -> int:
        recorded = _chip_tests._FAKE_POSIX_OBJECT_SIZES.get(str(token))
        if recorded is not None:
            return int(recorded)
        return real_posix_object_size(token)

    monkeypatch.setattr(worker_module, "_posix_object_size", _posix_object_size)
    monkeypatch.setattr(worker_module, "_region_vmm_granularity", lambda _device_id: 1)
    monkeypatch.setattr(worker_module, "_worker_host_mapped_region_import_sim", lambda *_args: 99)
    monkeypatch.setattr(comm_region, "_worker_host_mapped_region_mapped_base", lambda _handle: 0)


_CHIP_PID = 424242


def _message_run(region_id: int) -> str:
    return (
        f"L3-L2 worker-owned region {region_id} is unusable because the previous run failed; "
        "release it and create another"
    )


def _message_peer(region_id: int) -> str:
    return (
        f"L3-L2 worker-owned region {region_id} is unusable because the chip process "
        "released its provider resources; do not use it"
    )


def _message_unknown(region_id: int) -> str:
    return (
        f"L3-L2 worker-owned region {region_id} is unusable; the fate of its device memory "
        "is unknown; you can rebuild the Worker"
    )


def _assert_unknown_text(text: str, region_id: int) -> None:
    assert text == _message_unknown(region_id)
    assert "reclaimed" not in text
    assert "not reclaimed" not in text
    assert "leaked" not in text
    assert "freed" not in text


def _host_payload():
    storage = ctypes.create_string_buffer(b"\x11" * 16)
    payload = wrap_fork_inherited(ctypes.addressof(storage), 16, mint_owner_instance_id(), 1, "L3")
    return storage, payload


def _script_proc(monkeypatch, state: str | None) -> list[int]:
    seen: list[int] = []

    def read(pid: int) -> str | None:
        seen.append(int(pid))
        return state

    monkeypatch.setattr(worker_module, "_proc_status_state", read)
    return seen


def _owned_region(worker):
    return worker._create_owned_worker_chip_region(worker_id=0, payload_bytes=64, counter_bytes=128)


def _released_result(resource_id: int) -> ProviderReleaseResult:
    return ProviderReleaseResult(provider_resource_id=int(resource_id), status=ProviderReleaseStatus.RELEASED)


class _ClosingRegistry:
    def close(self) -> None:
        raise RuntimeError("import registry close failed")


class _SweepStore:
    def __init__(self, resource_id: int) -> None:
        self._resource_id = int(resource_id)

    def sweep(self) -> tuple[ProviderReleaseResult, ...]:
        return (_released_result(self._resource_id),)


class _EmptyDomains:
    domains: dict[int, object] = {}


def test_other_teardown_step_still_publishes_the_sweep_report(monkeypatch):
    worker, shm, fake = _make_started_sim_worker()
    try:
        region = _owned_region(worker)
        region._instance._unusable_reason = WorkerOwnedRegionReason.RUN_FAILED
        resource_id = int(region._instance.provider_resource_id)
        registry: Any = _ClosingRegistry()
        domains: Any = _EmptyDomains()
        store: Any = _SweepStore(resource_id)
        chip: Any = SimpleNamespace()
        with pytest.raises(RuntimeError) as exc:
            worker_module._teardown_chip_process_resources(registry, chip, domains, store, shm.buf)
        assert f"{exc.value}" == "chip process resource teardown failed: import registry close failed"
        report = worker_module._read_provider_sweep_report(shm.buf)
        assert report == {
            resource_id: (worker_module._SWEEP_PART_RELEASED, worker_module._SWEEP_PART_RELEASED),
        }
        worker._chip_pids = [_CHIP_PID]
        seen = _script_proc(monkeypatch, "Z")
        worker._sweep_region_instances()
        assert seen == []
        assert fake.release_calls == []
        assert region._instance._unusable_reason is WorkerOwnedRegionReason.PEER_RELEASED
        assert region._instance.state is RegionInstanceState.CLOSED
    finally:
        _release_started_worker(worker, shm)


def test_a_record_past_capacity_publishes_nothing():
    storage = ctypes.create_string_buffer(worker_module.MAILBOX_FRAME_SIZE)
    buf = memoryview(storage)
    results = tuple(_released_result(index) for index in range(1, worker_module._SWEEP_REPORT_CAPACITY + 2))
    worker_module._publish_provider_sweep_report(buf, results)
    assert worker_module._read_provider_sweep_report(buf) is None
    schema = worker_module._mailbox_load_i32(
        worker_module._buffer_field_addr(buf, worker_module._OFF_SWEEP_REPORT_SCHEMA)
    )
    assert schema == 0


def test_run_failed_and_zombie_peer_raises_unknown_and_covers_the_reason(monkeypatch):
    worker, shm, _fake = _make_started_sim_worker()
    reads: list[object] = []
    try:
        monkeypatch.setattr(comm_region, "_host_vmm_copy_from", lambda *args: reads.append(args))
        region = _owned_region(worker)
        region._instance._unusable_reason = WorkerOwnedRegionReason.RUN_FAILED
        worker._chip_pids = [_CHIP_PID]
        _script_proc(monkeypatch, "Z")
        storage, payload = _host_payload()
        before = bytes(storage)
        with pytest.raises(RuntimeError) as exc:
            with worker._worker_chip_region_host_access():
                region.payload_read(0, payload, nbytes=8)
        _assert_unknown_text(f"{exc.value}", region.region_id)
        assert reads == []
        assert bytes(storage) == before
        assert region._instance._unusable_reason is WorkerOwnedRegionReason.FATE_UNKNOWN
    finally:
        _release_started_worker(worker, shm)


def test_run_failed_and_living_peer_raises_run_failed(monkeypatch):
    worker, shm, _fake = _make_started_sim_worker()
    reads: list[object] = []
    try:
        monkeypatch.setattr(comm_region, "_host_vmm_copy_from", lambda *args: reads.append(args))
        region = _owned_region(worker)
        region._instance._unusable_reason = WorkerOwnedRegionReason.RUN_FAILED
        worker._chip_pids = [_CHIP_PID]
        _script_proc(monkeypatch, "S")
        with pytest.raises(RuntimeError) as exc:
            with worker._worker_chip_region_host_access():
                region.payload_read(0, _host_payload()[1], nbytes=8)
        assert f"{exc.value}" == _message_run(region.region_id)
        assert reads == []
        assert region._instance._unusable_reason is WorkerOwnedRegionReason.RUN_FAILED
    finally:
        _release_started_worker(worker, shm)


def test_peer_released_raises_peer_message_without_reading_proc(monkeypatch):
    worker, shm, _fake = _make_started_sim_worker()
    try:
        region = _owned_region(worker)
        region._instance._unusable_reason = WorkerOwnedRegionReason.PEER_RELEASED
        worker._chip_pids = [_CHIP_PID]
        seen = _script_proc(monkeypatch, "Z")
        with pytest.raises(RuntimeError) as exc:
            with worker._worker_chip_region_host_access():
                region.payload_read(0, _host_payload()[1], nbytes=8)
        assert f"{exc.value}" == _message_peer(region.region_id)
        assert seen == []
        assert region._instance._unusable_reason is WorkerOwnedRegionReason.PEER_RELEASED
    finally:
        _release_started_worker(worker, shm)


def test_descriptor_scalars_does_not_read_proc_for_a_zombie(monkeypatch):
    worker, shm, _fake = _make_started_sim_worker()
    try:
        region = _owned_region(worker)
        region._instance._unusable_reason = WorkerOwnedRegionReason.RUN_FAILED
        worker._chip_pids = [_CHIP_PID]
        seen = _script_proc(monkeypatch, "Z")
        with pytest.raises(RuntimeError) as exc:
            with worker._worker_chip_region_host_access():
                region.descriptor_scalars()
        assert f"{exc.value}" == _message_run(region.region_id)
        assert seen == []
        assert region._instance._unusable_reason is WorkerOwnedRegionReason.RUN_FAILED
    finally:
        _release_started_worker(worker, shm)


def test_held_counter_notify_and_test_do_not_call_the_binding_after_the_peer_dies(monkeypatch):
    worker, shm, _fake = _make_started_sim_worker()
    notifies: list[object] = []
    tests: list[object] = []
    reads: list[object] = []
    writes: list[object] = []
    try:
        monkeypatch.setattr(comm_region, "_region_counter_notify", lambda *args: notifies.append(args))
        monkeypatch.setattr(comm_region, "_region_counter_test", lambda *args: tests.append(args) or (True, 0))
        monkeypatch.setattr(comm_region, "_host_vmm_copy_from", lambda *args: reads.append(args))
        monkeypatch.setattr(comm_region, "_host_vmm_copy_to", lambda *args: writes.append(args))
        region = _owned_region(worker)
        worker._chip_pids = [_CHIP_PID]
        with worker._worker_chip_region_host_access():
            handle = region.counter(0)
            read_entry = region.payload_read
            write_entry = region.payload_write
        assert region._instance._unusable_reason is None
        seen = _script_proc(monkeypatch, "Z")
        storage, payload = _host_payload()
        before = bytes(storage)
        with pytest.raises(RuntimeError) as notify_exc:
            handle.notify(1, NotifyOp.Set)
        assert f"{notify_exc.value}" == _message_unknown(region.region_id)
        with pytest.raises(RuntimeError) as test_exc:
            handle.test(0, WaitCmp.EQ)
        assert f"{test_exc.value}" == _message_unknown(region.region_id)
        with pytest.raises(RuntimeError) as read_exc:
            with worker._worker_chip_region_host_access():
                read_entry(0, payload, 8)
        _assert_unknown_text(f"{read_exc.value}", region.region_id)
        with pytest.raises(RuntimeError) as write_exc:
            with worker._worker_chip_region_host_access():
                write_entry(0, payload, 8)
        assert f"{write_exc.value}" == _message_unknown(region.region_id)
        assert notifies == []
        assert tests == []
        assert reads == []
        assert writes == []
        assert bytes(storage) == before
        assert seen
        assert region._instance._unusable_reason is WorkerOwnedRegionReason.FATE_UNKNOWN
    finally:
        _release_started_worker(worker, shm)


def test_no_report_and_a_living_peer_still_releases_once(monkeypatch):
    worker, shm, fake = _make_started_sim_worker()
    try:
        region = _owned_region(worker)
        region._instance._unusable_reason = WorkerOwnedRegionReason.RUN_FAILED
        worker._chip_pids = [_CHIP_PID]
        _script_proc(monkeypatch, "R")
        worker._sweep_region_instances()
        assert len(fake.release_calls) == 1
        assert region._instance._unusable_reason is WorkerOwnedRegionReason.RUN_FAILED
        assert region._instance.state is RegionInstanceState.CLOSED
    finally:
        _release_started_worker(worker, shm)


def test_missing_report_and_a_dead_peer_sends_no_release(monkeypatch):
    worker, shm, fake = _make_started_sim_worker()
    reads: list[object] = []
    try:
        monkeypatch.setattr(comm_region, "_host_vmm_copy_from", lambda *args: reads.append(args))
        region = _owned_region(worker)
        region._instance._unusable_reason = WorkerOwnedRegionReason.RUN_FAILED
        worker._chip_pids = [_CHIP_PID]
        _script_proc(monkeypatch, "Z")
        worker._sweep_region_instances()
        assert fake.release_calls == []
        assert region._instance._unusable_reason is WorkerOwnedRegionReason.FATE_UNKNOWN
        assert region._instance.state is not RegionInstanceState.LIVE
        with pytest.raises(RuntimeError) as exc:
            with worker._worker_chip_region_host_access():
                region.payload_read(0, _host_payload()[1], nbytes=8)
        _assert_unknown_text(f"{exc.value}", region.region_id)
        assert reads == []
    finally:
        _release_started_worker(worker, shm)


def test_peer_released_and_fate_unknown_do_not_overwrite_each_other():
    worker, shm, _fake = _make_started_sim_worker()
    try:
        region = _owned_region(worker)
        instance = region._instance
        instance._unusable_reason = WorkerOwnedRegionReason.RUN_FAILED
        instance._note_peer_released()
        assert instance._unusable_reason is WorkerOwnedRegionReason.PEER_RELEASED
        instance._note_fate_unknown()
        assert instance._unusable_reason is WorkerOwnedRegionReason.PEER_RELEASED
        instance._unusable_reason = WorkerOwnedRegionReason.RUN_FAILED
        instance._note_fate_unknown()
        assert instance._unusable_reason is WorkerOwnedRegionReason.FATE_UNKNOWN
        instance._note_peer_released()
        assert instance._unusable_reason is WorkerOwnedRegionReason.FATE_UNKNOWN
        instance._note_run_failed()
        assert instance._unusable_reason is WorkerOwnedRegionReason.FATE_UNKNOWN
    finally:
        _release_started_worker(worker, shm)
