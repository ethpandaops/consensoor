"""Heze SSZ types.

Heze drops the eth1/deposit fields from ``BeaconBlockBody`` and ``BeaconState``
(EIP-8015) and adds post-quantum material registration (EIP-8483): two new
``ExecutionRequests`` lists and two registries in ``BeaconState``. Every
container that transitively embeds a changed one gets a Heze-local class;
everything else is the Gloas type.
"""

from .base import (
    Container, Vector, List, Bitvector, ByteVector,
    ProgressiveContainer, ProgressiveList, limited,
    uint64, Bytes32, BLSPubkey, BLSSignature,
    Slot, Epoch, ValidatorIndex, Gwei, Root, Hash32, ExecutionAddress,
    WithdrawalIndex,
)
from .base import Checkpoint, Fork
from .phase0 import BeaconBlockHeader
from .altair import SyncCommittee, SyncAggregate
from .capella import HistoricalSummary
from .fulu import proposer_lookahead_length
from .gloas import (
    BuilderIndex, BuilderPendingPayment,
    ExecutionPayload, ExecutionPayloadBid, SignedExecutionPayloadBid,
    Attestations, AttesterSlashings, ProposerSlashings, VoluntaryExits,
    BLSToExecutionChanges, PayloadAttestations,
    DepositRequests, WithdrawalRequests, ConsolidationRequests,
    BuilderDepositRequests, BuilderExitRequests,
    Validators, Balances, EpochParticipation, InactivityScores,
    PendingDeposits, PendingPartialWithdrawals, PendingConsolidations,
    Builders, BuilderPendingWithdrawals, Withdrawals,
)
from ..constants import (
    SLOTS_PER_EPOCH,
    SLOTS_PER_HISTORICAL_ROOT,
    EPOCHS_PER_HISTORICAL_VECTOR,
    EPOCHS_PER_SLASHINGS_VECTOR,
    HISTORICAL_ROOTS_LIMIT,
    JUSTIFICATION_BITS_LENGTH,
    MAX_BLOB_COMMITMENTS_PER_BLOCK,
    PTC_SIZE,
    MIN_SEED_LOOKAHEAD,
    MAX_VALIDATOR_PQ_REGISTRATION_REQUESTS_PER_PAYLOAD,
    MAX_BUILDER_PQ_REGISTRATION_REQUESTS_PER_PAYLOAD,
)

Bytes36 = ByteVector[36]
Bytes72 = ByteVector[72]


# [New in Heze:EIP8483]
class ValidatorPQRegistrationRequest(Container):
    source_address: ExecutionAddress
    validator_pubkey: BLSPubkey
    pq_data: Bytes72


# [New in Heze:EIP8483]
class ValidatorPQRegistration(Container):
    validator_index: ValidatorIndex
    pq_data: Bytes72


# [New in Heze:EIP8483]
class BuilderPQRegistrationRequest(Container):
    source_address: ExecutionAddress
    builder_pubkey: BLSPubkey
    pq_data: Bytes36


# [New in Heze:EIP8483]
class BuilderPQRegistration(Container):
    builder_pubkey: BLSPubkey
    pq_data: Bytes36


ValidatorPQRegistrationRequests = limited(
    ProgressiveList[ValidatorPQRegistrationRequest],
    MAX_VALIDATOR_PQ_REGISTRATION_REQUESTS_PER_PAYLOAD,
)
ValidatorPQRegistrations = ProgressiveList[ValidatorPQRegistration]
BuilderPQRegistrationRequests = limited(
    ProgressiveList[BuilderPQRegistrationRequest],
    MAX_BUILDER_PQ_REGISTRATION_REQUESTS_PER_PAYLOAD,
)
BuilderPQRegistrations = ProgressiveList[BuilderPQRegistration]


# [Modified in Heze:EIP8483]
class ExecutionRequests(ProgressiveContainer(active_fields=[1] * 7)):
    deposits: DepositRequests
    withdrawals: WithdrawalRequests
    consolidations: ConsolidationRequests
    builder_deposits: BuilderDepositRequests
    builder_exits: BuilderExitRequests
    # [New in Heze:EIP8483]
    validator_pq_registrations: ValidatorPQRegistrationRequests
    builder_pq_registrations: BuilderPQRegistrationRequests


class NewPayloadRequest(ProgressiveContainer(active_fields=[1] * 4)):
    execution_payload: ExecutionPayload
    versioned_hashes: List[Bytes32, MAX_BLOB_COMMITMENTS_PER_BLOCK]
    parent_beacon_block_root: Root
    execution_requests: ExecutionRequests


class ExecutionPayloadEnvelope(ProgressiveContainer(active_fields=[1] * 5)):
    payload: ExecutionPayload
    execution_requests: ExecutionRequests
    builder_index: BuilderIndex
    beacon_block_root: Root
    parent_beacon_block_root: Root


class SignedExecutionPayloadEnvelope(Container):
    message: ExecutionPayloadEnvelope
    signature: BLSSignature


def _active_fields(width: int, gaps: tuple[int, ...] = ()) -> list[int]:
    return [0 if index in gaps else 1 for index in range(width)]


# [Modified in Heze:EIP8015]
class BeaconBlockBody(ProgressiveContainer(active_fields=_active_fields(13, (1, 6)))):
    randao_reveal: BLSSignature
    graffiti: Bytes32
    proposer_slashings: ProposerSlashings
    attester_slashings: AttesterSlashings
    attestations: Attestations
    voluntary_exits: VoluntaryExits
    sync_aggregate: SyncAggregate
    bls_to_execution_changes: BLSToExecutionChanges
    signed_execution_payload_bid: SignedExecutionPayloadBid
    payload_attestations: PayloadAttestations
    # [Modified in Heze:EIP8483]
    parent_execution_requests: ExecutionRequests


class BeaconBlock(Container):
    slot: Slot
    proposer_index: ValidatorIndex
    parent_root: Root
    state_root: Root
    body: BeaconBlockBody


class SignedBeaconBlock(Container):
    message: BeaconBlock
    signature: BLSSignature


# [Modified in Heze:EIP8015] [Modified in Heze:EIP8483]
class BeaconState(ProgressiveContainer(active_fields=_active_fields(48, (8, 9, 10, 28)))):
    genesis_time: uint64
    genesis_validators_root: Root
    slot: Slot
    fork: Fork
    latest_block_header: BeaconBlockHeader
    block_roots: Vector[Root, SLOTS_PER_HISTORICAL_ROOT()]
    state_roots: Vector[Root, SLOTS_PER_HISTORICAL_ROOT()]
    historical_roots: List[Root, HISTORICAL_ROOTS_LIMIT]
    validators: Validators
    balances: Balances
    randao_mixes: Vector[Bytes32, EPOCHS_PER_HISTORICAL_VECTOR()]
    slashings: Vector[Gwei, EPOCHS_PER_SLASHINGS_VECTOR()]
    previous_epoch_participation: EpochParticipation
    current_epoch_participation: EpochParticipation
    justification_bits: Bitvector[JUSTIFICATION_BITS_LENGTH]
    previous_justified_checkpoint: Checkpoint
    current_justified_checkpoint: Checkpoint
    finalized_checkpoint: Checkpoint
    inactivity_scores: InactivityScores
    current_sync_committee: SyncCommittee
    next_sync_committee: SyncCommittee
    latest_block_hash: Hash32
    next_withdrawal_index: WithdrawalIndex
    next_withdrawal_validator_index: ValidatorIndex
    historical_summaries: List[HistoricalSummary, HISTORICAL_ROOTS_LIMIT]
    deposit_balance_to_consume: Gwei
    exit_balance_to_consume: Gwei
    earliest_exit_epoch: Epoch
    consolidation_balance_to_consume: Gwei
    earliest_consolidation_epoch: Epoch
    pending_deposits: PendingDeposits
    pending_partial_withdrawals: PendingPartialWithdrawals
    pending_consolidations: PendingConsolidations
    proposer_lookahead: Vector[ValidatorIndex, proposer_lookahead_length()]
    builders: Builders
    next_withdrawal_builder_index: BuilderIndex
    execution_payload_availability: Bitvector[SLOTS_PER_HISTORICAL_ROOT()]
    builder_pending_payments: Vector[BuilderPendingPayment, 2 * SLOTS_PER_EPOCH()]
    builder_pending_withdrawals: BuilderPendingWithdrawals
    latest_execution_payload_bid: ExecutionPayloadBid
    payload_expected_withdrawals: Withdrawals
    ptc_window: Vector[Vector[ValidatorIndex, PTC_SIZE()], (2 + MIN_SEED_LOOKAHEAD) * SLOTS_PER_EPOCH()]
    # [New in Heze:EIP8483]
    validator_pq_registrations: ValidatorPQRegistrations
    builder_pq_registrations: BuilderPQRegistrations


__all__ = [
    "Bytes36",
    "Bytes72",
    "ValidatorPQRegistrationRequest",
    "ValidatorPQRegistration",
    "BuilderPQRegistrationRequest",
    "BuilderPQRegistration",
    "ValidatorPQRegistrationRequests",
    "ValidatorPQRegistrations",
    "BuilderPQRegistrationRequests",
    "BuilderPQRegistrations",
    "ExecutionRequests",
    "NewPayloadRequest",
    "ExecutionPayloadEnvelope",
    "SignedExecutionPayloadEnvelope",
    "BeaconBlockBody",
    "BeaconBlock",
    "SignedBeaconBlock",
    "BeaconState",
]
