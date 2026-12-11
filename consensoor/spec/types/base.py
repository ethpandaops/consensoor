"""Base SSZ types and primitives used across all forks."""

from remerkleable.basic import uint8, uint64, uint256, boolean
from remerkleable.byte_arrays import Bytes4, Bytes32, Bytes48, Bytes96, ByteVector, ByteList
from remerkleable.complex import Container, Vector, List
from remerkleable.bitfields import Bitvector, Bitlist
from remerkleable.progressive import (
    ProgressiveContainer,
    ProgressiveList,
    ProgressiveBitlist,
    ProgressiveByteList,
)

Bytes20 = ByteVector[20]


def limited(progressive_type, limit: int):
    """``progressive_type`` (a ProgressiveList[T] or ProgressiveBitlist) with an SSZ ``LIMIT``.

    The limit bounds deserialization and construction only; merkleization is
    that of the unbounded progressive type (consensus-specs #5642).
    """
    limit = int(limit)

    if issubclass(progressive_type, ProgressiveBitlist):
        class LimitedBits(progressive_type):
            __slots__ = ()

            def __new__(cls, *args, **kwargs):
                view = super().__new__(cls, *args, **kwargs)
                if len(args) > 0 and view.length() > limit:
                    raise ValueError(f"{cls.__name__}: {view.length()} bits exceed limit {limit}")
                return view

            @classmethod
            def deserialize(cls, stream, scope: int):
                view = super().deserialize(stream, scope)
                if view.length() > limit:
                    raise ValueError(f"{cls.__name__}: {view.length()} bits exceed limit {limit}")
                return view

            def append(self, v):
                if self.length() >= limit:
                    raise ValueError(f"{type(self).__name__}: limit {limit} reached")
                super().append(v)

            @classmethod
            def limit(cls) -> int:
                return limit

        LimitedBits.__name__ = progressive_type.__name__
        return LimitedBits

    class LimitedList(progressive_type):
        __slots__ = ()

        def __new__(cls, *args, backing=None, hook=None, **kwargs):
            if (
                len(args) == 1
                and isinstance(args[0], ProgressiveList)
                and not isinstance(args[0], cls.element_cls())
            ):
                args = (list(args[0]),)
            view = super().__new__(cls, *args, backing=backing, hook=hook, **kwargs)
            if backing is None and view.length() > limit:
                raise ValueError(f"{cls.__name__}: {view.length()} elements exceed limit {limit}")
            return view

        @classmethod
        def is_valid_count(cls, count: int) -> bool:
            return 0 <= count <= limit

        def append(self, v):
            if self.length() >= limit:
                raise ValueError(f"{type(self).__name__}: limit {limit} reached")
            super().append(v)

        @classmethod
        def limit(cls) -> int:
            return limit

    LimitedList.__name__ = progressive_type.__name__
    return LimitedList

# Type aliases
Slot = uint64
Epoch = uint64
CommitteeIndex = uint64
ValidatorIndex = uint64
Gwei = uint64
Root = Bytes32
Hash32 = Bytes32
Version = Bytes4
DomainType = Bytes4
ForkDigest = Bytes4
Domain = Bytes32
BLSPubkey = Bytes48
BLSSignature = Bytes96
ExecutionAddress = Bytes20
WithdrawalIndex = uint64
ParticipationFlags = uint8
KZGCommitment = ByteVector[48]
KZGProof = ByteVector[48]

# Transaction type
MAX_BYTES_PER_TRANSACTION = 2**30
Transaction = List[uint8, MAX_BYTES_PER_TRANSACTION]


class Fork(Container):
    previous_version: Version
    current_version: Version
    epoch: Epoch


class ForkData(Container):
    current_version: Version
    genesis_validators_root: Root


class Checkpoint(Container):
    epoch: Epoch
    root: Root


class SigningData(Container):
    object_root: Root
    domain: Domain


__all__ = [
    "uint8", "uint64", "uint256", "boolean",
    "Bytes4", "Bytes20", "Bytes32", "Bytes48", "Bytes96", "ByteVector", "ByteList",
    "Container", "Vector", "List",
    "Bitvector", "Bitlist",
    "ProgressiveContainer", "ProgressiveList", "ProgressiveBitlist", "ProgressiveByteList",
    "limited",
    "Slot", "Epoch", "CommitteeIndex", "ValidatorIndex", "Gwei",
    "Root", "Hash32", "Version", "DomainType", "ForkDigest", "Domain",
    "BLSPubkey", "BLSSignature", "ExecutionAddress", "WithdrawalIndex",
    "ParticipationFlags", "KZGCommitment", "KZGProof",
    "Transaction",
    "Fork", "ForkData", "Checkpoint", "SigningData",
]
