"""Resolve Gloas-family containers by the fork active at an epoch.

Heze and the EIP-7805 feature fork each redefine a handful of Gloas
containers; EIP-8198 redefines none. ``type_at_epoch`` returns the newest
active definition of a container.
"""

from ..network_config import get_config


def _modules(epoch: int):
    from . import eip7805, gloas, heze

    config = get_config()
    modules = []
    if config.is_eip7805_active(epoch):
        modules.append(eip7805)
    if config.is_heze_active(epoch):
        modules.append(heze)
    modules.append(gloas)
    return modules


def type_at_epoch(name: str, epoch: int):
    for module in _modules(epoch):
        if name in module.__all__:
            return getattr(module, name)
    raise KeyError(name)


def type_at_slot(name: str, slot: int):
    from ..constants import SLOTS_PER_EPOCH

    return type_at_epoch(name, int(slot) // SLOTS_PER_EPOCH())


def type_for_fork(name: str, fork: str):
    """Container ``name`` for a Gloas-family fork name (e.g. an Eth-Consensus-Version)."""
    from . import eip7805, gloas, heze

    config = get_config()
    with_focil = fork == "eip7805" or (
        fork == "eip8198"
        and config.eip7805_fork_epoch != 2**64 - 1
        and config.eip7805_fork_epoch <= config.eip8198_fork_epoch
    )
    modules = [gloas]
    if fork != "gloas":
        modules.insert(0, heze)
    if with_focil:
        modules.insert(0, eip7805)
    for module in modules:
        if name in module.__all__:
            return getattr(module, name)
    raise KeyError(name)


def candidate_types(name: str) -> list:
    """Every scheduled definition of ``name``, newest fork first."""
    from . import eip7805, gloas, heze

    config = get_config()
    far_future = 2**64 - 1
    candidates = []
    if config.eip7805_fork_epoch != far_future and name in eip7805.__all__:
        candidates.append(getattr(eip7805, name))
    if config.heze_activation_epoch != far_future and name in heze.__all__:
        candidates.append(getattr(heze, name))
    candidates.append(getattr(gloas, name))
    return candidates


def decode_any(name: str, data: bytes):
    """Decode ``data`` as the newest scheduled definition of ``name`` that fits."""
    error = None
    for candidate in candidate_types(name):
        try:
            return candidate.decode_bytes(data)
        except Exception as e:
            error = e
    raise error
