"""Post-quantum material registration request processing (EIP-8483, Heze).

Reference: https://github.com/ethereum/consensus-specs/blob/master/specs/heze/beacon-chain.md
"""

from typing import TYPE_CHECKING

from ....constants import FAR_FUTURE_EPOCH
from ...helpers.predicates import has_execution_withdrawal_credential

if TYPE_CHECKING:
    from ....types.heze import (
        BeaconState,
        BuilderPQRegistrationRequest,
        ValidatorPQRegistrationRequest,
    )


def process_validator_pq_registration_request(
    state: "BeaconState", request: "ValidatorPQRegistrationRequest"
) -> None:
    """Register or update a validator's PQ material; invalid requests are ignored."""
    from ....types.heze import ValidatorPQRegistration

    request_pubkey = bytes(request.validator_pubkey)
    validator_index = None
    for index, validator in enumerate(state.validators.readonly_iter()):
        if bytes(validator.pubkey) == request_pubkey:
            validator_index = index
            break
    if validator_index is None:
        return
    validator = state.validators[validator_index]

    if int(validator.exit_epoch) != FAR_FUTURE_EPOCH:
        return
    if not has_execution_withdrawal_credential(validator):
        return
    if bytes(validator.withdrawal_credentials)[12:] != bytes(request.source_address):
        return

    pq_data = bytes(request.pq_data)
    existing = None
    for position, registration in enumerate(state.validator_pq_registrations.readonly_iter()):
        if int(registration.validator_index) == validator_index:
            existing = position
            continue
        if bytes(registration.pq_data)[:36] == pq_data[:36]:
            return

    if existing is not None:
        state.validator_pq_registrations[existing].pq_data = request.pq_data
        return

    state.validator_pq_registrations.append(
        ValidatorPQRegistration(validator_index=validator_index, pq_data=request.pq_data)
    )


def process_builder_pq_registration_request(
    state: "BeaconState", request: "BuilderPQRegistrationRequest"
) -> None:
    """Register or update a builder's PQ material; invalid requests are ignored."""
    from ....types.heze import BuilderPQRegistration

    request_pubkey = bytes(request.builder_pubkey)
    builder = None
    for candidate in state.builders.readonly_iter():
        if bytes(candidate.pubkey) == request_pubkey:
            builder = candidate
            break
    if builder is None:
        return

    if int(builder.withdrawable_epoch) != FAR_FUTURE_EPOCH:
        return
    if bytes(builder.execution_address) != bytes(request.source_address):
        return

    pq_data = bytes(request.pq_data)
    existing = None
    for position, registration in enumerate(state.builder_pq_registrations.readonly_iter()):
        if bytes(registration.pq_data) == pq_data:
            return
        if bytes(registration.builder_pubkey) == request_pubkey:
            existing = position

    if existing is not None:
        state.builder_pq_registrations[existing].pq_data = request.pq_data
        return

    state.builder_pq_registrations.append(
        BuilderPQRegistration(builder_pubkey=request.builder_pubkey, pq_data=request.pq_data)
    )
