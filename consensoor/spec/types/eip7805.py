"""EIP-7805 (FOCIL) SSZ types, a feature fork built on Heze.

``ExecutionPayloadBid`` gains ``inclusion_list_bits``; the containers embedding
it get EIP-7805-local classes. Everything else is the Heze type.
"""

from .base import (
    Container, Vector, List, Bitvector,
    ProgressiveContainer,
    uint64, Bytes32, BLSSignature,
    Slot, Epoch, ValidatorIndex, Gwei, Root, Hash32, ExecutionAddress,
    WithdrawalIndex,
)
from .base import Checkpoint, Fork
from .phase0 import BeaconBlockHeader
from .altair import SyncCommittee, SyncAggregate
from .capella import HistoricalSummary
from .fulu import proposer_lookahead_length
from .gloas import (
    BuilderIndex, BuilderPendingPayment, BlobKZGCommitments, Transactions,
    Attestations, AttesterSlashings, ProposerSlashings, VoluntaryExits,
    BLSToExecutionChanges, PayloadAttestations,
    Validators, Balances, EpochParticipation, InactivityScores,
    PendingDeposits, PendingPartialWithdrawals, PendingConsolidations,
    Builders, BuilderPendingWithdrawals, Withdrawals,
)
from .heze import (
    ExecutionRequests, ValidatorPQRegistrations, BuilderPQRegistrations,
    _active_fields,
)
from ..constants import (
    SLOTS_PER_EPOCH,
    SLOTS_PER_HISTORICAL_ROOT,
    EPOCHS_PER_HISTORICAL_VECTOR,
    EPOCHS_PER_SLASHINGS_VECTOR,
    HISTORICAL_ROOTS_LIMIT,
    JUSTIFICATION_BITS_LENGTH,
    PTC_SIZE,
    MIN_SEED_LOOKAHEAD,
    INCLUSION_LIST_COMMITTEE_SIZE,
    MAX_REQUEST_INCLUSION_LIST,
)

InclusionListBits = Bitvector[INCLUSION_LIST_COMMITTEE_SIZE]
InclusionListCommittee = Vector[ValidatorIndex, INCLUSION_LIST_COMMITTEE_SIZE]


class InclusionList(Container):
    slot: Slot
    validator_index: ValidatorIndex
    dependent_root: Root
    transactions: Transactions


class SignedInclusionList(Container):
    message: InclusionList
    signature: BLSSignature


# p2p: InclusionListsByIndices v1
SignedInclusionLists = List[SignedInclusionList, MAX_REQUEST_INCLUSION_LIST]


class InclusionListsByIndicesRequest(Container):
    slot: Slot
    dependent_root: Root
    indices: InclusionListBits


# [Modified in EIP7805]
class ExecutionPayloadBid(ProgressiveContainer(active_fields=[1] * 13)):
    parent_block_hash: Hash32
    parent_block_root: Root
    block_hash: Hash32
    prev_randao: Bytes32
    fee_recipient: ExecutionAddress
    gas_limit: uint64
    builder_index: BuilderIndex
    slot: Slot
    value: Gwei
    execution_payment: Gwei
    blob_kzg_commitments: BlobKZGCommitments
    execution_requests_root: Root
    # [New in EIP7805]
    inclusion_list_bits: InclusionListBits


class SignedExecutionPayloadBid(Container):
    message: ExecutionPayloadBid
    signature: BLSSignature


class BeaconBlockBody(ProgressiveContainer(active_fields=_active_fields(13, (1, 6)))):
    randao_reveal: BLSSignature
    graffiti: Bytes32
    proposer_slashings: ProposerSlashings
    attester_slashings: AttesterSlashings
    attestations: Attestations
    voluntary_exits: VoluntaryExits
    sync_aggregate: SyncAggregate
    bls_to_execution_changes: BLSToExecutionChanges
    # [Modified in EIP7805]
    signed_execution_payload_bid: SignedExecutionPayloadBid
    payload_attestations: PayloadAttestations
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
    # [Modified in EIP7805]
    latest_execution_payload_bid: ExecutionPayloadBid
    payload_expected_withdrawals: Withdrawals
    ptc_window: Vector[Vector[ValidatorIndex, PTC_SIZE()], (2 + MIN_SEED_LOOKAHEAD) * SLOTS_PER_EPOCH()]
    validator_pq_registrations: ValidatorPQRegistrations
    builder_pq_registrations: BuilderPQRegistrations


__all__ = [
    "InclusionListBits",
    "InclusionListCommittee",
    "InclusionList",
    "SignedInclusionList",
    "SignedInclusionLists",
    "InclusionListsByIndicesRequest",
    "ExecutionPayloadBid",
    "SignedExecutionPayloadBid",
    "BeaconBlockBody",
    "BeaconBlock",
    "SignedBeaconBlock",
    "BeaconState",
]
