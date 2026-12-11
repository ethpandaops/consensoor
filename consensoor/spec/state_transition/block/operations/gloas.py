"""Gloas (ePBS) specific operations.

Reference: https://github.com/ethereum/consensus-specs/blob/master/specs/gloas/beacon-chain.md
"""

from typing import TYPE_CHECKING

from ....constants import (
    BUILDER_INDEX_SELF_BUILD,
    DOMAIN_BEACON_BUILDER,
)
from ...helpers.accessors import (
    get_current_epoch,
    get_randao_mix,
    can_builder_cover_bid,
    get_blob_parameters,
)
from ...helpers.misc import compute_epoch_at_slot
from ...helpers.predicates import is_active_builder, is_valid_indexed_payload_attestation
from ...helpers.domain import compute_signing_root, compute_domain
from ...helpers.ptc import get_indexed_payload_attestation
from .....crypto import bls_verify

if TYPE_CHECKING:
    from ....types.gloas import BeaconState, PayloadAttestation


def process_execution_payload_bid(state: "BeaconState", signed_bid) -> None:
    """Process an execution payload bid (ePBS).

    Args:
        state: Beacon state (modified in place)
        signed_bid: Signed execution payload bid

    Raises:
        AssertionError: If validation fails
    """
    from ....constants import GENESIS_SLOT, PAYLOAD_BUILDER_VERSION
    from ...helpers.accessors import get_block_root_at_slot

    bid = signed_bid.message
    builder_index = int(bid.builder_index)
    amount = int(bid.value)

    # For self-builds, amount must be zero regardless of withdrawal credential prefix
    if builder_index == BUILDER_INDEX_SELF_BUILD:
        assert amount == 0, "Self-build bid must have zero value"
        g2_point_at_infinity = b"\xc0" + b"\x00" * 95
        assert bytes(signed_bid.signature) == g2_point_at_infinity, (
            "Self-build bid must use point-at-infinity signature"
        )
    else:
        assert is_active_builder(state, builder_index), "Builder is not active"
        assert int(state.builders[builder_index].version) == PAYLOAD_BUILDER_VERSION, (
            "Builder is not a payload builder"
        )
        assert can_builder_cover_bid(state, builder_index, amount), "Builder cannot cover bid"
        domain = compute_domain(
            DOMAIN_BEACON_BUILDER, state.fork.current_version, state.genesis_validators_root
        )
        signing_root = compute_signing_root(bid, domain)
        builder = state.builders[builder_index]
        assert bls_verify(
            [bytes(builder.pubkey)],
            signing_root,
            bytes(signed_bid.signature),
        ), "Invalid execution payload bid signature"

    blob_params = get_blob_parameters(get_current_epoch(state))
    assert len(bid.blob_kzg_commitments) <= blob_params.max_blobs_per_block, (
        "blob_kzg_commitments exceeds limit"
    )

    assert int(bid.slot) == int(state.slot), "Bid slot mismatch"
    assert int(state.slot) > GENESIS_SLOT, "Bid in genesis slot"
    assert bytes(bid.parent_block_hash) == bytes(state.latest_block_hash), "Parent block hash mismatch"
    assert bytes(bid.block_hash) != bytes(bid.parent_block_hash), "Bid block hash equals parent block hash"
    assert bytes(bid.parent_block_root) == bytes(
        get_block_root_at_slot(state, int(state.slot) - 1)
    ), "Parent block root mismatch"
    assert bytes(bid.prev_randao) == bytes(get_randao_mix(state, get_current_epoch(state))), (
        "Prev randao mismatch"
    )

    if amount > 0:
        from ....types.gloas import BuilderPendingPayment, BuilderPendingWithdrawal
        from ....constants import SLOTS_PER_EPOCH
        from ...helpers.beacon_committee import get_beacon_proposer_index

        pending_payment = BuilderPendingPayment(
            weight=0,
            withdrawal=BuilderPendingWithdrawal(
                fee_recipient=bid.fee_recipient,
                amount=amount,
                builder_index=bid.builder_index,
            ),
            # [New in alpha.11+] attribute the payment to the proposer
            proposer_index=get_beacon_proposer_index(state),
        )
        state.builder_pending_payments[
            SLOTS_PER_EPOCH() + int(bid.slot) % SLOTS_PER_EPOCH()
        ] = pending_payment

    state.latest_execution_payload_bid = bid


def settle_builder_payment(state: "BeaconState", payment_index: int) -> None:
    """Settle a builder pending payment.

    If amount > 0, append the withdrawal to builder_pending_withdrawals,
    then clear the slot.
    """
    from ....types.gloas import BuilderPendingPayment

    payment = state.builder_pending_payments[payment_index]
    if int(payment.withdrawal.amount) > 0:
        state.builder_pending_withdrawals.append(payment.withdrawal)
    state.builder_pending_payments[payment_index] = BuilderPendingPayment()


def apply_parent_execution_payload(state: "BeaconState", requests) -> None:
    """Apply the parent block's execution payload (Gloas EIP-7732)."""
    from ....constants import SLOTS_PER_EPOCH, SLOTS_PER_HISTORICAL_ROOT
    from ....types.gloas import BuilderPendingWithdrawal
    from .deposit_request import process_deposit_request
    from .withdrawal_request import process_withdrawal_request
    from .consolidation_request import process_consolidation_request
    from .builder_request import process_builder_deposit_request, process_builder_exit_request

    parent_bid = state.latest_execution_payload_bid
    # [Modified in Gloas] parent slot from the header, not the bid (specs #5554)
    parent_slot = int(state.latest_block_header.slot)
    parent_epoch = compute_epoch_at_slot(parent_slot)

    # [Modified in Gloas] (specs #5695)
    current_epoch = get_current_epoch(state)
    previous_epoch = current_epoch - 1 if current_epoch > 0 else 0
    if parent_epoch == current_epoch:
        payment_index = SLOTS_PER_EPOCH() + parent_slot % SLOTS_PER_EPOCH()
        settle_builder_payment(state, payment_index)
    elif parent_epoch == previous_epoch:
        payment_index = parent_slot % SLOTS_PER_EPOCH()
        settle_builder_payment(state, payment_index)
    elif int(parent_bid.value) > 0:
        state.builder_pending_withdrawals.append(
            BuilderPendingWithdrawal(
                fee_recipient=parent_bid.fee_recipient,
                amount=parent_bid.value,
                builder_index=parent_bid.builder_index,
            )
        )

    for op in requests.deposits:
        process_deposit_request(state, op)
    for op in requests.withdrawals:
        process_withdrawal_request(state, op)
    for op in requests.consolidations:
        process_consolidation_request(state, op)
    # [New in Gloas:EIP8282]
    for op in requests.builder_deposits:
        process_builder_deposit_request(state, op)
    for op in requests.builder_exits:
        process_builder_exit_request(state, op)
    # [New in Heze:EIP8483]
    if hasattr(requests, "validator_pq_registrations"):
        from .pq_registration import (
            process_builder_pq_registration_request,
            process_validator_pq_registration_request,
        )
        for op in requests.validator_pq_registrations:
            process_validator_pq_registration_request(state, op)
        for op in requests.builder_pq_registrations:
            process_builder_pq_registration_request(state, op)

    state.execution_payload_availability[parent_slot % SLOTS_PER_HISTORICAL_ROOT()] = True
    state.latest_block_hash = parent_bid.block_hash


def process_parent_execution_payload(state: "BeaconState", block) -> None:
    """Process the parent block's execution payload (Gloas EIP-7732).

    All envelope-derived state mutations land HERE (deferred from envelope
    receipt — see envelope handler comment). When parent's payload was
    revealed, we update latest_block_hash, set the availability bit, and
    apply the parent execution_requests.
    """
    from .....crypto import hash_tree_root
    from ....network_config import get_config
    from ....types.gloas import ExecutionRequests as GloasExecutionRequests

    bid = block.body.signed_execution_payload_bid.message
    parent_bid = state.latest_execution_payload_bid
    requests = block.body.parent_execution_requests

    if bytes(bid.parent_block_hash) != bytes(parent_bid.block_hash):
        # Parent was EMPTY - no execution requests expected
        assert requests == type(requests)(), "Parent execution requests must be empty"
        return

    if (
        hasattr(requests, "validator_pq_registrations")
        and compute_epoch_at_slot(int(parent_bid.slot)) < get_config().heze_activation_epoch
    ):
        # [New in Heze:EIP8483] parent was FULL before the fork: its bid commits
        # to the Gloas ExecutionRequests type
        assert len(requests.validator_pq_registrations) == 0
        assert len(requests.builder_pq_registrations) == 0
        requests_root = hash_tree_root(
            GloasExecutionRequests(
                deposits=requests.deposits,
                withdrawals=requests.withdrawals,
                consolidations=requests.consolidations,
                builder_deposits=requests.builder_deposits,
                builder_exits=requests.builder_exits,
            )
        )
    else:
        requests_root = hash_tree_root(requests)

    # Parent was FULL - verify the bid commitment and apply the payload
    assert requests_root == bytes(parent_bid.execution_requests_root), (
        "execution_requests_root mismatch"
    )
    # apply_parent_execution_payload also marks the parent payload available
    # and latches latest_block_hash
    apply_parent_execution_payload(state, requests)


def process_payload_attestation(state: "BeaconState", payload_attestation: "PayloadAttestation") -> None:
    """Process a payload attestation (ePBS).

    Args:
        state: Beacon state (modified in place)
        payload_attestation: Payload attestation from PTC

    Raises:
        AssertionError: If validation fails
    """
    data = payload_attestation.data

    assert data.beacon_block_root == state.latest_block_header.parent_root
    assert int(data.slot) + 1 == int(state.slot)

    indexed_payload_attestation = get_indexed_payload_attestation(state, payload_attestation)
    assert is_valid_indexed_payload_attestation(state, indexed_payload_attestation)
