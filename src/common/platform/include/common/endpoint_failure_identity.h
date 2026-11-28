/*
 * Copyright (c) PyPTO Contributors.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * -----------------------------------------------------------------------------------------------------------
 */

#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <type_traits>
#include <unordered_map>

/**
 * Identity of one worker-owned endpoint failure, carried after the 112-byte
 * error tail in that run's result payload.
 *
 * Magic 0 is the absence of an identity. A record is trusted only when its
 * magic is the constant below, its kind and op are enumerators of
 * WorkerChipEndpointErrorKind and WorkerChipEndpointOp, and `reserved` is 0.
 */
struct EndpointFailureIdentity {
    uint32_t magic{0};
    uint32_t kind{0};
    uint32_t op{0};
    uint32_t reserved{0};
    uint64_t provider_resource_id{0};
};

inline constexpr uint32_t kEndpointFailureIdentityMagic = 0x45504649u;  // "EPFI"
inline constexpr size_t kEndpointFailureTailBytes = 112;
inline constexpr size_t kEndpointFailurePayloadBytes = kEndpointFailureTailBytes + sizeof(EndpointFailureIdentity);

static_assert(std::is_standard_layout_v<EndpointFailureIdentity>, "EndpointFailureIdentity must be standard layout");
static_assert(
    std::is_trivially_copyable_v<EndpointFailureIdentity>, "EndpointFailureIdentity crosses devices as bytes"
);
static_assert(sizeof(EndpointFailureIdentity) <= 144, "EndpointFailureIdentity exceeds the result-payload slack");
static_assert(alignof(EndpointFailureIdentity) == 8, "EndpointFailureIdentity alignment drift");
static_assert(offsetof(EndpointFailureIdentity, provider_resource_id) == 16, "EndpointFailureIdentity field drift");
static_assert(kEndpointFailureIdentityMagic != 0, "magic 0 is the empty identity");

// WorkerChipEndpointErrorKind: NONE through LOCAL_OPERATION.
// WorkerChipEndpointOp: INIT through SIGNAL_WAIT.
inline bool endpoint_failure_kind_known(uint32_t kind) noexcept {
    switch (kind) {
    case 0:  // NONE
    case 1:  // BAD_DESCRIPTOR
    case 2:  // OUT_OF_BOUNDS
    case 3:  // SIGNAL_TIMEOUT
    case 4:  // SIGNAL_PROTOCOL
    case 5:  // LOCAL_OPERATION
        return true;
    default:
        return false;
    }
}

inline bool endpoint_failure_op_known(uint32_t op) noexcept {
    switch (op) {
    case 1:  // INIT
    case 2:  // COUNTER_ADDR
    case 3:  // PAYLOAD_READ
    case 4:  // PAYLOAD_WRITE
    case 5:  // SIGNAL_NOTIFY
    case 6:  // SIGNAL_TEST
    case 7:  // SIGNAL_WAIT
        return true;
    default:
        return false;
    }
}

inline bool endpoint_failure_identity_trusted(const EndpointFailureIdentity &identity) noexcept {
    return identity.magic == kEndpointFailureIdentityMagic && endpoint_failure_kind_known(identity.kind) &&
           endpoint_failure_op_known(identity.op) && identity.reserved == 0;
}

// What a published result payload contributes. `overlay_bytes` is the error
// tail (112) for the two accepted lengths, and 0 for every other length.
// `identity` is set only when the extended length carries a trusted record.
struct EndpointFailurePayload {
    size_t overlay_bytes{0};
    EndpointFailureIdentity identity{};
};

inline EndpointFailurePayload endpoint_failure_read_payload(const void *payload, size_t bytes) noexcept {
    EndpointFailurePayload out;
    if (payload == nullptr) return out;
    if (bytes != kEndpointFailureTailBytes && bytes != kEndpointFailurePayloadBytes) return out;
    out.overlay_bytes = kEndpointFailureTailBytes;
    if (bytes != kEndpointFailurePayloadBytes) return out;
    EndpointFailureIdentity identity{};
    std::memcpy(&identity, static_cast<const uint8_t *>(payload) + kEndpointFailureTailBytes, sizeof(identity));
    if (endpoint_failure_identity_trusted(identity)) out.identity = identity;
    return out;
}

// Device-side slot. One run reports, the cleanup owner reads, then the next
// run clears the slot before orchestration starts. The first report stands.
struct EndpointFailureDeviceSlot {
    EndpointFailureIdentity identity{};
    std::atomic<uint32_t> state{0};
};

inline EndpointFailureDeviceSlot &endpoint_failure_device_slot() noexcept {
    static EndpointFailureDeviceSlot slot;
    return slot;
}

inline void endpoint_failure_identity_reset() noexcept {
    EndpointFailureDeviceSlot &slot = endpoint_failure_device_slot();
    slot.state.store(0, std::memory_order_relaxed);
    slot.identity = {};
}

inline void endpoint_failure_identity_report(uint64_t provider_resource_id, uint32_t kind, uint32_t op) noexcept {
    EndpointFailureDeviceSlot &slot = endpoint_failure_device_slot();
    uint32_t expected = 0;
    if (!slot.state.compare_exchange_strong(expected, 1, std::memory_order_acq_rel)) return;
    EndpointFailureIdentity identity{};
    identity.magic = kEndpointFailureIdentityMagic;
    identity.kind = kind;
    identity.op = op;
    identity.reserved = 0;
    identity.provider_resource_id = provider_resource_id;
    slot.identity = identity;
    slot.state.store(2, std::memory_order_release);
}

inline bool endpoint_failure_identity_load(EndpointFailureIdentity *out) noexcept {
    if (out == nullptr) return false;
    EndpointFailureDeviceSlot &slot = endpoint_failure_device_slot();
    if (slot.state.load(std::memory_order_acquire) != 2) return false;
    *out = slot.identity;
    return true;
}

// Copies the error tail and, when a trusted identity is recorded, the record
// after it. Returns 112, 112 + sizeof(EndpointFailureIdentity), or 0 when the
// tail itself is not that range.
inline size_t
endpoint_failure_compose_payload(uint8_t *dst, size_t dst_cap, const void *tail, size_t tail_bytes) noexcept {
    if (dst == nullptr || tail == nullptr || tail_bytes != kEndpointFailureTailBytes ||
        dst_cap < kEndpointFailureTailBytes) {
        return 0;
    }
    std::memcpy(dst, tail, kEndpointFailureTailBytes);
    EndpointFailureIdentity identity{};
    if (!endpoint_failure_identity_load(&identity) || !endpoint_failure_identity_trusted(identity)) {
        return kEndpointFailureTailBytes;
    }
    if (dst_cap < kEndpointFailurePayloadBytes) return kEndpointFailureTailBytes;
    std::memcpy(dst + kEndpointFailureTailBytes, &identity, sizeof(identity));
    return kEndpointFailurePayloadBytes;
}

// Host-side notes, one per run epoch, written while that run's payload is
// still in hand. A later note for the same epoch replaces the previous one.
// A take copies the note and erases it; a second take for that epoch finds none.
struct EndpointFailureHostNotes {
    std::mutex mu;
    std::unordered_map<uint64_t, EndpointFailureIdentity> by_epoch;
};

inline EndpointFailureHostNotes &endpoint_failure_host_notes() noexcept {
    static EndpointFailureHostNotes notes;
    return notes;
}

inline void endpoint_failure_identity_note(uint64_t run_epoch, const EndpointFailureIdentity &identity) noexcept {
    if (run_epoch == 0 || !endpoint_failure_identity_trusted(identity)) return;
    try {
        EndpointFailureHostNotes &notes = endpoint_failure_host_notes();
        std::lock_guard<std::mutex> lock(notes.mu);
        notes.by_epoch[run_epoch] = identity;
    } catch (...) {
        // The status stands without an identity when the note cannot be stored.
    }
}

inline bool endpoint_failure_identity_take(uint64_t run_epoch, EndpointFailureIdentity *out) noexcept {
    if (out == nullptr) return false;
    *out = {};
    if (run_epoch == 0) return false;
    try {
        EndpointFailureHostNotes &notes = endpoint_failure_host_notes();
        std::lock_guard<std::mutex> lock(notes.mu);
        const auto found = notes.by_epoch.find(run_epoch);
        if (found == notes.by_epoch.end()) return false;
        if (endpoint_failure_identity_trusted(found->second)) *out = found->second;
        notes.by_epoch.erase(found);
        return out->magic == kEndpointFailureIdentityMagic;
    } catch (...) {
        return false;
    }
}

extern "C" int simpler_take_endpoint_failure_identity(uint64_t run_epoch, EndpointFailureIdentity *out);
