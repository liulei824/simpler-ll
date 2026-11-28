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

#include <cstring>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "aicpu/worker_chip_orch_endpoint.h"
#include "common/endpoint_failure_identity.h"
#include "runtime_status.h"
#include "shared_memory.h"

namespace {

constexpr int32_t kOrchCode = 9;
constexpr uint64_t kResourceId = 987654321ull;

std::vector<uint8_t> error_tail() {
    std::vector<uint8_t> tail(kEndpointFailureTailBytes, 0);
    const int32_t code = kOrchCode;
    std::memcpy(tail.data(), &code, sizeof(code));
    return tail;
}

EndpointFailureIdentity trusted_identity() {
    EndpointFailureIdentity identity{};
    identity.magic = kEndpointFailureIdentityMagic;
    identity.kind = static_cast<uint32_t>(WorkerChipEndpointErrorKind::OUT_OF_BOUNDS);
    identity.op = static_cast<uint32_t>(WorkerChipEndpointOp::PAYLOAD_READ);
    identity.reserved = 0;
    identity.provider_resource_id = kResourceId;
    return identity;
}

std::vector<uint8_t> extended_payload(const EndpointFailureIdentity &identity) {
    std::vector<uint8_t> payload = error_tail();
    const auto *bytes = reinterpret_cast<const uint8_t *>(&identity);
    payload.insert(payload.end(), bytes, bytes + sizeof(identity));
    return payload;
}

int32_t status_of(const std::vector<uint8_t> &payload) {
    const EndpointFailurePayload viewed = endpoint_failure_read_payload(payload.data(), payload.size());
    if (viewed.overlay_bytes != kEndpointFailureTailBytes) return 0;
    SharedMemoryHeader header{};
    std::memcpy(
        reinterpret_cast<uint8_t *>(&header) + SHARED_MEMORY_ERROR_TAIL_OFFSET, payload.data(), viewed.overlay_bytes
    );
    return runtime_status_from_error_codes(
        header.orch_error_code.load(std::memory_order_relaxed), header.sched_error_code.load(std::memory_order_relaxed)
    );
}

std::string failed_message(int rc) {
    const std::string run = "(run_id=7 slot=1 generation=3 dispatch_id=4 run_epoch=11)";
    return "finalize_native_run failed with code " + std::to_string(rc) + " " + run;
}

class EndpointFailureIdentityTest : public testing::Test {
protected:
    void SetUp() override { endpoint_failure_identity_reset(); }
};

TEST_F(EndpointFailureIdentityTest, NoIdentityPublishesTheErrorTail) {
    const std::vector<uint8_t> tail = error_tail();
    uint8_t published[kEndpointFailurePayloadBytes] = {};
    const size_t bytes = endpoint_failure_compose_payload(published, sizeof(published), tail.data(), tail.size());
    EXPECT_EQ(bytes, kEndpointFailureTailBytes);
    EXPECT_EQ(std::memcmp(published, tail.data(), tail.size()), 0);
    EXPECT_EQ(status_of(tail), -kOrchCode);
}

TEST_F(EndpointFailureIdentityTest, TrustedIdentityExtendsTheTailWithoutChangingItsBytes) {
    const std::vector<uint8_t> tail = error_tail();
    uint8_t tail_only[kEndpointFailurePayloadBytes] = {};
    ASSERT_EQ(
        endpoint_failure_compose_payload(tail_only, sizeof(tail_only), tail.data(), tail.size()),
        kEndpointFailureTailBytes
    );

    const EndpointFailureIdentity identity = trusted_identity();
    endpoint_failure_identity_report(identity.provider_resource_id, identity.kind, identity.op);
    uint8_t published[kEndpointFailurePayloadBytes] = {};
    const size_t bytes = endpoint_failure_compose_payload(published, sizeof(published), tail.data(), tail.size());
    EXPECT_EQ(bytes, kEndpointFailurePayloadBytes);
    EXPECT_EQ(std::memcmp(published, tail_only, kEndpointFailureTailBytes), 0);

    EndpointFailureIdentity loaded{};
    std::memcpy(&loaded, published + kEndpointFailureTailBytes, sizeof(loaded));
    EXPECT_TRUE(endpoint_failure_identity_trusted(loaded));
    EXPECT_EQ(loaded.provider_resource_id, kResourceId);
    EXPECT_EQ(loaded.kind, identity.kind);
    EXPECT_EQ(loaded.op, identity.op);
    EXPECT_EQ(loaded.reserved, 0u);

    const std::vector<uint8_t> payload(published, published + bytes);
    const EndpointFailurePayload viewed = endpoint_failure_read_payload(payload.data(), payload.size());
    EXPECT_EQ(viewed.overlay_bytes, kEndpointFailureTailBytes);
    EXPECT_EQ(viewed.identity.provider_resource_id, kResourceId);
    EXPECT_EQ(status_of(payload), status_of(tail));
}

TEST_F(EndpointFailureIdentityTest, SecondReportKeepsTheFirstIdentity) {
    endpoint_failure_identity_report(
        11, static_cast<uint32_t>(WorkerChipEndpointErrorKind::BAD_DESCRIPTOR),
        static_cast<uint32_t>(WorkerChipEndpointOp::INIT)
    );
    endpoint_failure_identity_report(
        22, static_cast<uint32_t>(WorkerChipEndpointErrorKind::SIGNAL_TIMEOUT),
        static_cast<uint32_t>(WorkerChipEndpointOp::SIGNAL_WAIT)
    );
    EndpointFailureIdentity loaded{};
    ASSERT_TRUE(endpoint_failure_identity_load(&loaded));
    EXPECT_EQ(loaded.provider_resource_id, 11u);
    EXPECT_EQ(loaded.kind, static_cast<uint32_t>(WorkerChipEndpointErrorKind::BAD_DESCRIPTOR));
    EXPECT_EQ(loaded.op, static_cast<uint32_t>(WorkerChipEndpointOp::INIT));
}

TEST_F(EndpointFailureIdentityTest, UntrustedRecordsKeepTheTailStatusAndCarryNoIdentity) {
    const std::vector<uint8_t> tail = error_tail();
    const int32_t tail_status = status_of(tail);
    ASSERT_EQ(tail_status, -kOrchCode);

    EndpointFailureIdentity bad_magic = trusted_identity();
    bad_magic.magic = 0x11111111u;
    EndpointFailureIdentity bad_kind = trusted_identity();
    bad_kind.kind = 99;
    EndpointFailureIdentity bad_op = trusted_identity();
    bad_op.op = 0;
    EndpointFailureIdentity bad_reserved = trusted_identity();
    bad_reserved.reserved = 1;

    for (const EndpointFailureIdentity &identity : {bad_magic, bad_kind, bad_op, bad_reserved}) {
        const std::vector<uint8_t> payload = extended_payload(identity);
        ASSERT_EQ(payload.size(), kEndpointFailurePayloadBytes);
        const EndpointFailurePayload viewed = endpoint_failure_read_payload(payload.data(), payload.size());
        EXPECT_EQ(viewed.overlay_bytes, kEndpointFailureTailBytes);
        EXPECT_FALSE(endpoint_failure_identity_trusted(viewed.identity));
        EXPECT_EQ(viewed.identity.magic, 0u);
        EXPECT_EQ(status_of(payload), tail_status);
        EXPECT_EQ(failed_message(status_of(payload)), failed_message(tail_status));
    }

    EXPECT_EQ(endpoint_failure_read_payload(tail.data(), tail.size() - 1).overlay_bytes, 0u);
    EXPECT_EQ(endpoint_failure_read_payload(tail.data(), tail.size() + 1).overlay_bytes, 0u);
    std::vector<uint8_t> wide(256, 0);
    EXPECT_EQ(endpoint_failure_read_payload(wide.data(), wide.size()).overlay_bytes, 0u);
}

TEST_F(EndpointFailureIdentityTest, FailedMessageMatchesTheRunCodeFormula) {
    const int rc = -kOrchCode;
    const std::string run = "(run_id=7 slot=1 generation=3 dispatch_id=4 run_epoch=11)";
    const std::string message = "finalize_native_run failed with code " + std::to_string(rc) + " " + run;
    EXPECT_EQ(
        message, "finalize_native_run failed with code -9 (run_id=7 slot=1 generation=3 dispatch_id=4 run_epoch=11)"
    );
    EXPECT_EQ(message.find(std::to_string(kResourceId)), std::string::npos);
    EXPECT_EQ(message.find("endpoint"), std::string::npos);
    EXPECT_EQ(failed_message(rc), message);
}

TEST_F(EndpointFailureIdentityTest, TakeReturnsTheNoteOncePerEpoch) {
    const EndpointFailureIdentity first = trusted_identity();
    EndpointFailureIdentity other = trusted_identity();
    other.provider_resource_id = 42;
    other.kind = static_cast<uint32_t>(WorkerChipEndpointErrorKind::BAD_DESCRIPTOR);
    endpoint_failure_identity_note(101, first);
    endpoint_failure_identity_note(202, other);

    EndpointFailureIdentity loaded{};
    ASSERT_TRUE(endpoint_failure_identity_take(101, &loaded));
    EXPECT_EQ(loaded.magic, kEndpointFailureIdentityMagic);
    EXPECT_EQ(loaded.provider_resource_id, kResourceId);
    EXPECT_EQ(loaded.kind, first.kind);
    EXPECT_EQ(loaded.op, first.op);

    EXPECT_FALSE(endpoint_failure_identity_take(101, &loaded));
    EXPECT_EQ(loaded.magic, 0u);

    ASSERT_TRUE(endpoint_failure_identity_take(202, &loaded));
    EXPECT_EQ(loaded.magic, kEndpointFailureIdentityMagic);
    EXPECT_EQ(loaded.provider_resource_id, 42u);
    EXPECT_EQ(loaded.kind, static_cast<uint32_t>(WorkerChipEndpointErrorKind::BAD_DESCRIPTOR));
}

TEST_F(EndpointFailureIdentityTest, UnknownKindIsNotAppendedAndDoesNotYieldToALaterReport) {
    const std::vector<uint8_t> tail = error_tail();
    endpoint_failure_identity_report(kResourceId, 99, static_cast<uint32_t>(WorkerChipEndpointOp::INIT));
    endpoint_failure_identity_report(
        1, static_cast<uint32_t>(WorkerChipEndpointErrorKind::LOCAL_OPERATION),
        static_cast<uint32_t>(WorkerChipEndpointOp::PAYLOAD_WRITE)
    );
    uint8_t published[kEndpointFailurePayloadBytes] = {};
    EXPECT_EQ(
        endpoint_failure_compose_payload(published, sizeof(published), tail.data(), tail.size()),
        kEndpointFailureTailBytes
    );
}

}  // namespace
