"""Cryptographic utilities.

Uses blspy (fast C/assembly) when available, falls back to py_ecc (pure Python).
"""

import asyncio
import hashlib
import logging
from typing import Sequence

logger = logging.getLogger(__name__)

# Try to use blspy (fast) first, fall back to py_ecc (slow)
_USE_BLSPY = False
try:
    from blspy import (
        PrivateKey as BlsPrivateKey,
        G1Element,
        G2Element,
        AugSchemeMPL,
        PopSchemeMPL,
    )
    _USE_BLSPY = True
    logger.info("Using blspy for BLS cryptography (fast)")
except ImportError:
    from py_ecc.bls import G2ProofOfPossession as _py_ecc_bls
    logger.warning("blspy not available, using py_ecc (slow) - install blspy for better performance")


def sha256(data: bytes) -> bytes:
    """Compute SHA256 hash."""
    return hashlib.sha256(data).digest()


def hash_tree_root(obj) -> bytes:
    """Compute the hash tree root of an SSZ object or return bytes directly.

    Args:
        obj: SSZ object with hash_tree_root() method, or 32-byte root

    Returns:
        32-byte hash tree root
    """
    if isinstance(obj, bytes):
        if len(obj) == 32:
            return obj
        raise ValueError(f"Expected 32-byte root, got {len(obj)} bytes")

    if hasattr(obj, 'hash_tree_root'):
        root = obj.hash_tree_root()
        if isinstance(root, bytes):
            return root
        return bytes(root)

    raise TypeError(f"Cannot compute hash_tree_root of {type(obj)}")


def compute_signing_root(obj, domain: bytes) -> bytes:
    """Compute the signing root for a message and domain.

    Args:
        obj: SSZ object or 32-byte root (for block roots)
        domain: 32-byte domain

    Returns:
        32-byte signing root
    """
    from consensoor.spec.types import SigningData, Root

    if isinstance(obj, bytes):
        if len(obj) == 32:
            object_root = obj
        else:
            raise ValueError(f"Expected 32-byte root, got {len(obj)} bytes")
    elif hasattr(obj, 'hash_tree_root'):
        root = obj.hash_tree_root()
        object_root = bytes(root) if not isinstance(root, bytes) else root
    else:
        raise TypeError(f"Cannot compute signing root of {type(obj)}")

    signing_data = SigningData(
        object_root=Root(object_root),
        domain=domain,
    )
    return hash_tree_root(signing_data)


def sign(privkey: int, message: bytes) -> bytes:
    """Sign a message with a BLS private key."""
    if _USE_BLSPY:
        # Convert int to 32-byte big-endian, then to blspy PrivateKey
        privkey_bytes = privkey.to_bytes(32, 'big')
        sk = BlsPrivateKey.from_bytes(privkey_bytes)
        sig = PopSchemeMPL.sign(sk, message)
        return bytes(sig)
    else:
        return _py_ecc_bls.Sign(privkey, message)


# Global switch used by the spec-test runner for vectors generated with
# ``bls_setting: 2`` (signatures are dummies there). Always on in production.
_VERIFICATION_ENABLED = True


def set_bls_verification(enabled: bool) -> None:
    global _VERIFICATION_ENABLED
    _VERIFICATION_ENABLED = bool(enabled)


def bls_verification_enabled() -> bool:
    return _VERIFICATION_ENABLED


def verify(pubkey: bytes, message: bytes, signature: bytes) -> bool:
    if not _VERIFICATION_ENABLED:
        return True
    """Verify a BLS signature."""
    try:
        if _USE_BLSPY:
            pk = G1Element.from_bytes(pubkey)
            sig = G2Element.from_bytes(signature)
            return PopSchemeMPL.verify(pk, message, sig)
        else:
            return _py_ecc_bls.Verify(pubkey, message, signature)
    except Exception:
        return False


def aggregate_signatures(signatures: Sequence[bytes]) -> bytes:
    """Aggregate multiple BLS signatures."""
    if _USE_BLSPY:
        sigs = [G2Element.from_bytes(s) for s in signatures]
        agg = AugSchemeMPL.aggregate(sigs)
        return bytes(agg)
    else:
        return _py_ecc_bls.Aggregate(list(signatures))


G2_POINT_AT_INFINITY = b"\xc0" + b"\x00" * 95


def bls_aggregate_signatures(signatures: Sequence[bytes]) -> bytes | None:
    """Aggregate signatures, returning None for the point at infinity.

    ``FastAggregateVerify`` rejects an aggregate at infinity; valid signatures
    on a shared message add up to it when their signers' public keys do.
    """
    signature = bytes(aggregate_signatures(signatures))
    if signature == G2_POINT_AT_INFINITY:
        return None
    return signature


def verify_aggregate(pubkeys: Sequence[bytes], messages: Sequence[bytes], signature: bytes) -> bool:
    if not _VERIFICATION_ENABLED:
        return True
    """Verify an aggregate BLS signature."""
    try:
        if _USE_BLSPY:
            pks = [G1Element.from_bytes(pk) for pk in pubkeys]
            sig = G2Element.from_bytes(signature)
            return AugSchemeMPL.aggregate_verify(pks, list(messages), sig)
        else:
            return _py_ecc_bls.AggregateVerify(list(pubkeys), list(messages), signature)
    except Exception:
        return False


def fast_aggregate_verify(pubkeys: Sequence[bytes], message: bytes, signature: bytes) -> bool:
    if not _VERIFICATION_ENABLED:
        return True
    """Verify an aggregate signature where all signers signed the same message.

    Implements eth_fast_aggregate_verify from the consensus spec.
    When pubkeys is empty, checks if signature is the point at infinity.
    """
    try:
        if len(pubkeys) == 0:
            g2_point_at_infinity = b'\xc0' + b'\x00' * 95
            result = signature == g2_point_at_infinity
            if not result:
                logger.error(
                    f"fast_aggregate_verify: empty pubkeys but sig != infinity. "
                    f"sig_len={len(signature)}, sig={signature.hex()[:32]}..., "
                    f"expected={g2_point_at_infinity.hex()[:32]}..."
                )
            return result

        if _USE_BLSPY:
            pks = [G1Element.from_bytes(pk) for pk in pubkeys]
            sig = G2Element.from_bytes(signature)
            return PopSchemeMPL.fast_aggregate_verify(pks, message, sig)
        else:
            return _py_ecc_bls.FastAggregateVerify(list(pubkeys), message, signature)
    except Exception:
        return False


def pubkey_from_privkey(privkey: int) -> bytes:
    """Derive public key from private key."""
    if _USE_BLSPY:
        privkey_bytes = privkey.to_bytes(32, 'big')
        sk = BlsPrivateKey.from_bytes(privkey_bytes)
        return bytes(sk.get_g1())
    else:
        return _py_ecc_bls.SkToPk(privkey)


def aggregate_pubkeys(pubkeys: Sequence[bytes]) -> bytes:
    """Aggregate multiple public keys."""
    if not pubkeys:
        raise ValueError("Cannot aggregate empty list of pubkeys")

    if _USE_BLSPY:
        pks = [G1Element.from_bytes(pk) for pk in pubkeys]
        agg = pks[0]
        for pk in pks[1:]:
            agg = agg + pk
        return bytes(agg)
    else:
        return _py_ecc_bls._AggregatePKs(list(pubkeys))


# Aliases for consensus spec compatibility
bls_verify = fast_aggregate_verify
bls_aggregate_pubkeys = aggregate_pubkeys


# Async wrappers — BLS sign/verify is CPU-bound and takes milliseconds to seconds.
# Calling them directly from a coroutine wedges the asyncio loop, which kills
# both the beacon HTTP server (kurtosis healthcheck) and the rust→python event
# channels (libp2p ping handler, status answers, etc.). Slot-tick code paths in
# the validator client must use these instead of the sync versions.
async def sign_async(privkey: int, message: bytes) -> bytes:
    return await asyncio.to_thread(sign, privkey, message)


async def verify_async(pubkey: bytes, message: bytes, signature: bytes) -> bool:
    return await asyncio.to_thread(verify, pubkey, message, signature)


async def aggregate_signatures_async(signatures: Sequence[bytes]) -> bytes:
    return await asyncio.to_thread(aggregate_signatures, signatures)


async def verify_aggregate_async(
    pubkeys: Sequence[bytes], messages: Sequence[bytes], signature: bytes
) -> bool:
    return await asyncio.to_thread(verify_aggregate, pubkeys, messages, signature)


async def fast_aggregate_verify_async(
    pubkeys: Sequence[bytes], message: bytes, signature: bytes
) -> bool:
    return await asyncio.to_thread(fast_aggregate_verify, pubkeys, message, signature)


async def aggregate_pubkeys_async(pubkeys: Sequence[bytes]) -> bytes:
    return await asyncio.to_thread(aggregate_pubkeys, pubkeys)


bls_verify_async = fast_aggregate_verify_async
bls_aggregate_pubkeys_async = aggregate_pubkeys_async
