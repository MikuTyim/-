"""Zero-dependency OpenSSL 3.0 (`libcrypto-3.dll`) C-API wrapper via ctypes.

Replaces the 11.5 MB `cryptography` + `_rust.pyd` + `_cffi_backend.pyd` packages
by calling `libcrypto-3.dll` (already shipped with Python 3.12) directly:
- AES-256-GCM (`EVP_aes_256_gcm`)
- Ed25519 signature verification (`EVP_PKEY_ED25519`)
- X25519 ECDH key generation & key exchange (`EVP_PKEY_X25519`)
- RFC 5869 HKDF-SHA256 (`hmac` + `hashlib.sha256`)
"""
from __future__ import annotations

import ctypes
import hashlib
import hmac
import math
import os
import sys
from pathlib import Path


class InvalidTag(Exception):
    """Raised when AES-GCM tag or Ed25519 signature verification fails."""


def _load_libcrypto() -> ctypes.CDLL:
    try:
        import build_config
        compiled_prod = bool(getattr(build_config, "COMPILED_PRODUCTION", False))
        bin_dir = Path(getattr(build_config, "BIN_DIR", Path(__file__).resolve().parent)).resolve()
        native_hashes = dict(getattr(build_config, "BIN_NATIVE_FILE_HASHES", {}) or {})
    except Exception:
        compiled_prod = False
        bin_dir = Path(__file__).resolve().parent
        native_hashes = {}

    if compiled_prod:
        dll_path = (bin_dir / "libcrypto-3.dll").resolve()
        if not dll_path.is_file():
            os._exit(135)
        expected_sha = str(native_hashes.get("libcrypto-3.dll") or "").strip().lower()
        if expected_sha:
            actual_sha = hashlib.sha256(dll_path.read_bytes()).hexdigest().lower()
            if actual_sha != expected_sha:
                os._exit(135)
        try:
            lib = ctypes.CDLL(str(dll_path))
        except Exception:
            os._exit(135)
    else:
        candidates: list[str] = []
        exe_dir = Path(sys.executable).resolve().parent
        mod_dir = Path(__file__).resolve().parent
        for d in (
            bin_dir,
            mod_dir,
            mod_dir / "bin",
            exe_dir,
            Path(sys.base_prefix) / "DLLs",
            Path(sys.base_prefix) / "Library" / "bin",
        ):
            p = d / "libcrypto-3.dll"
            if p.is_file():
                candidates.append(str(p))
            p64 = d / "libcrypto-3-x64.dll"
            if p64.is_file():
                candidates.append(str(p64))
        candidates.append("libcrypto-3.dll")

        last_err = None
        for c in candidates:
            try:
                lib = ctypes.CDLL(c)
                break
            except Exception as e:
                last_err = e
        else:
            raise RuntimeError(f"Could not load libcrypto-3.dll: {last_err}")

    c_void_p = ctypes.c_void_p
    c_int = ctypes.c_int
    c_size_t = ctypes.c_size_t
    c_ubyte_p = ctypes.POINTER(ctypes.c_ubyte)

    lib.EVP_CIPHER_CTX_new.argtypes = []
    lib.EVP_CIPHER_CTX_new.restype = c_void_p
    lib.EVP_CIPHER_CTX_free.argtypes = [c_void_p]
    lib.EVP_CIPHER_CTX_free.restype = None
    lib.EVP_aes_256_gcm.argtypes = []
    lib.EVP_aes_256_gcm.restype = c_void_p

    lib.EVP_CipherInit_ex.argtypes = [c_void_p, c_void_p, c_void_p, c_ubyte_p, c_ubyte_p, c_int]
    lib.EVP_CipherInit_ex.restype = c_int
    lib.EVP_CIPHER_CTX_ctrl.argtypes = [c_void_p, c_int, c_int, c_void_p]
    lib.EVP_CIPHER_CTX_ctrl.restype = c_int
    lib.EVP_CipherUpdate.argtypes = [c_void_p, c_ubyte_p, ctypes.POINTER(c_int), c_ubyte_p, c_int]
    lib.EVP_CipherUpdate.restype = c_int
    lib.EVP_CipherFinal_ex.argtypes = [c_void_p, c_ubyte_p, ctypes.POINTER(c_int)]
    lib.EVP_CipherFinal_ex.restype = c_int

    lib.EVP_PKEY_new_raw_public_key.argtypes = [c_int, c_void_p, c_ubyte_p, c_size_t]
    lib.EVP_PKEY_new_raw_public_key.restype = c_void_p
    lib.EVP_PKEY_new_raw_private_key.argtypes = [c_int, c_void_p, c_ubyte_p, c_size_t]
    lib.EVP_PKEY_new_raw_private_key.restype = c_void_p
    lib.EVP_PKEY_free.argtypes = [c_void_p]
    lib.EVP_PKEY_free.restype = None
    lib.EVP_PKEY_get_raw_public_key.argtypes = [c_void_p, c_ubyte_p, ctypes.POINTER(c_size_t)]
    lib.EVP_PKEY_get_raw_public_key.restype = c_int

    lib.EVP_MD_CTX_new.argtypes = []
    lib.EVP_MD_CTX_new.restype = c_void_p
    lib.EVP_MD_CTX_free.argtypes = [c_void_p]
    lib.EVP_MD_CTX_free.restype = None
    lib.EVP_DigestVerifyInit.argtypes = [c_void_p, c_void_p, c_void_p, c_void_p, c_void_p]
    lib.EVP_DigestVerifyInit.restype = c_int
    lib.EVP_DigestVerify.argtypes = [c_void_p, c_ubyte_p, c_size_t, c_ubyte_p, c_size_t]
    lib.EVP_DigestVerify.restype = c_int

    lib.EVP_PKEY_CTX_new.argtypes = [c_void_p, c_void_p]
    lib.EVP_PKEY_CTX_new.restype = c_void_p
    lib.EVP_PKEY_CTX_free.argtypes = [c_void_p]
    lib.EVP_PKEY_CTX_free.restype = None
    lib.EVP_PKEY_derive_init.argtypes = [c_void_p]
    lib.EVP_PKEY_derive_init.restype = c_int
    lib.EVP_PKEY_derive_set_peer.argtypes = [c_void_p, c_void_p]
    lib.EVP_PKEY_derive_set_peer.restype = c_int
    lib.EVP_PKEY_derive.argtypes = [c_void_p, c_ubyte_p, ctypes.POINTER(c_size_t)]
    lib.EVP_PKEY_derive.restype = c_int

    return lib


_lib = _load_libcrypto()

EVP_CTRL_GCM_SET_IVLEN = 0x9
EVP_CTRL_GCM_GET_TAG = 0x10
EVP_CTRL_GCM_SET_TAG = 0x11

EVP_PKEY_X25519 = 1034
EVP_PKEY_ED25519 = 1087


def _as_ubytes(data: bytes):
    return (ctypes.c_ubyte * len(data)).from_buffer_copy(data)


class AESGCM:
    """Drop-in replacement for cryptography.hazmat.primitives.ciphers.aead.AESGCM."""

    def __init__(self, key: bytes) -> None:
        if not isinstance(key, (bytes, bytearray)) or len(key) != 32:
            raise ValueError("AESGCM key must be 32 bytes (256-bit)")
        self._key = bytes(key)

    def encrypt(self, nonce: bytes, data: bytes, associated_data: bytes | None = None) -> bytes:
        if len(nonce) < 8 or len(nonce) > 16:
            raise ValueError("Nonce must be between 8 and 16 bytes")
        ctx = _lib.EVP_CIPHER_CTX_new()
        if not ctx:
            raise RuntimeError("EVP_CIPHER_CTX_new failed")
        try:
            cipher = _lib.EVP_aes_256_gcm()
            if _lib.EVP_CipherInit_ex(ctx, cipher, None, None, None, 1) != 1:
                raise RuntimeError("EVP_CipherInit_ex (cipher) failed")
            if _lib.EVP_CIPHER_CTX_ctrl(ctx, EVP_CTRL_GCM_SET_IVLEN, len(nonce), None) != 1:
                raise RuntimeError("EVP_CTRL_GCM_SET_IVLEN failed")
            k_buf = _as_ubytes(self._key)
            n_buf = _as_ubytes(nonce)
            if _lib.EVP_CipherInit_ex(ctx, None, None, k_buf, n_buf, 1) != 1:
                raise RuntimeError("EVP_CipherInit_ex (key/iv) failed")

            out_len = ctypes.c_int(0)
            if associated_data:
                aad_buf = _as_ubytes(associated_data)
                if _lib.EVP_CipherUpdate(ctx, None, ctypes.byref(out_len), aad_buf, len(associated_data)) != 1:
                    raise RuntimeError("EVP_CipherUpdate (AAD) failed")

            out_buf = (ctypes.c_ubyte * max(1, len(data)))()
            total = 0
            if data:
                in_buf = _as_ubytes(data)
                if _lib.EVP_CipherUpdate(ctx, out_buf, ctypes.byref(out_len), in_buf, len(data)) != 1:
                    raise RuntimeError("EVP_CipherUpdate (data) failed")
                total = out_len.value

            fin_buf = (ctypes.c_ubyte * 16)()
            fin_len = ctypes.c_int(0)
            if _lib.EVP_CipherFinal_ex(ctx, fin_buf, ctypes.byref(fin_len)) != 1:
                raise RuntimeError("EVP_CipherFinal_ex failed")

            tag_buf = (ctypes.c_ubyte * 16)()
            if _lib.EVP_CIPHER_CTX_ctrl(ctx, EVP_CTRL_GCM_GET_TAG, 16, ctypes.cast(tag_buf, ctypes.c_void_p)) != 1:
                raise RuntimeError("EVP_CTRL_GCM_GET_TAG failed")

            return bytes(out_buf[:total]) + bytes(fin_buf[:fin_len.value]) + bytes(tag_buf)
        finally:
            _lib.EVP_CIPHER_CTX_free(ctx)

    def decrypt(self, nonce: bytes, data: bytes, associated_data: bytes | None = None) -> bytes:
        if len(data) < 16:
            raise InvalidTag("Ciphertext shorter than 16-byte GCM tag")
        ct = data[:-16]
        tag = data[-16:]

        ctx = _lib.EVP_CIPHER_CTX_new()
        if not ctx:
            raise RuntimeError("EVP_CIPHER_CTX_new failed")
        try:
            cipher = _lib.EVP_aes_256_gcm()
            if _lib.EVP_CipherInit_ex(ctx, cipher, None, None, None, 0) != 1:
                raise InvalidTag("EVP_CipherInit_ex failed")
            if _lib.EVP_CIPHER_CTX_ctrl(ctx, EVP_CTRL_GCM_SET_IVLEN, len(nonce), None) != 1:
                raise InvalidTag("EVP_CTRL_GCM_SET_IVLEN failed")
            k_buf = _as_ubytes(self._key)
            n_buf = _as_ubytes(nonce)
            if _lib.EVP_CipherInit_ex(ctx, None, None, k_buf, n_buf, 0) != 1:
                raise InvalidTag("EVP_CipherInit_ex (key/iv) failed")

            out_len = ctypes.c_int(0)
            if associated_data:
                aad_buf = _as_ubytes(associated_data)
                if _lib.EVP_CipherUpdate(ctx, None, ctypes.byref(out_len), aad_buf, len(associated_data)) != 1:
                    raise InvalidTag("AAD update failed")

            out_buf = (ctypes.c_ubyte * max(1, len(ct)))()
            total = 0
            if ct:
                in_buf = _as_ubytes(ct)
                if _lib.EVP_CipherUpdate(ctx, out_buf, ctypes.byref(out_len), in_buf, len(ct)) != 1:
                    raise InvalidTag("Ciphertext update failed")
                total = out_len.value

            tag_buf = _as_ubytes(tag)
            if _lib.EVP_CIPHER_CTX_ctrl(ctx, EVP_CTRL_GCM_SET_TAG, 16, ctypes.cast(tag_buf, ctypes.c_void_p)) != 1:
                raise InvalidTag("Set GCM tag failed")

            fin_buf = (ctypes.c_ubyte * 16)()
            fin_len = ctypes.c_int(0)
            if _lib.EVP_CipherFinal_ex(ctx, fin_buf, ctypes.byref(fin_len)) != 1:
                raise InvalidTag("AES-256-GCM authentication tag mismatch")

            return bytes(out_buf[:total]) + bytes(fin_buf[:fin_len.value])
        finally:
            _lib.EVP_CIPHER_CTX_free(ctx)


class Ed25519PublicKey:
    """Drop-in replacement for Ed25519PublicKey verification."""

    def __init__(self, raw_bytes: bytes) -> None:
        if len(raw_bytes) != 32:
            raise ValueError("Ed25519 public key must be 32 bytes")
        self._raw = bytes(raw_bytes)

    @classmethod
    def from_public_bytes(cls, data: bytes) -> "Ed25519PublicKey":
        return cls(data)

    def verify(self, signature: bytes, data: bytes) -> None:
        if len(signature) != 64:
            raise InvalidTag("Ed25519 signature must be 64 bytes")
        pub_buf = _as_ubytes(self._raw)
        pkey = _lib.EVP_PKEY_new_raw_public_key(EVP_PKEY_ED25519, None, pub_buf, 32)
        if not pkey:
            raise InvalidTag("Invalid Ed25519 public key")
        try:
            mctx = _lib.EVP_MD_CTX_new()
            if not mctx:
                raise RuntimeError("EVP_MD_CTX_new failed")
            try:
                if _lib.EVP_DigestVerifyInit(mctx, None, None, None, pkey) != 1:
                    raise InvalidTag("EVP_DigestVerifyInit failed")
                sig_buf = _as_ubytes(signature)
                msg_buf = _as_ubytes(data) if data else (ctypes.c_ubyte * 1)()
                rc = _lib.EVP_DigestVerify(mctx, sig_buf, 64, msg_buf, len(data))
                if rc != 1:
                    raise InvalidTag("Ed25519 signature verification failed")
            finally:
                _lib.EVP_MD_CTX_free(mctx)
        finally:
            _lib.EVP_PKEY_free(pkey)


class X25519PublicKey:
    def __init__(self, raw_bytes: bytes) -> None:
        if len(raw_bytes) != 32:
            raise ValueError("X25519 public key must be 32 bytes")
        self._raw = bytes(raw_bytes)

    @classmethod
    def from_public_bytes(cls, data: bytes) -> "X25519PublicKey":
        return cls(data)

    def public_bytes_raw(self) -> bytes:
        return self._raw


class X25519PrivateKey:
    def __init__(self, raw_priv: bytes) -> None:
        if len(raw_priv) != 32:
            raise ValueError("X25519 private key must be 32 bytes")
        self._raw = bytes(raw_priv)
        priv_buf = _as_ubytes(self._raw)
        pkey = _lib.EVP_PKEY_new_raw_private_key(EVP_PKEY_X25519, None, priv_buf, 32)
        if not pkey:
            raise RuntimeError("EVP_PKEY_new_raw_private_key(X25519) failed")
        try:
            pub_buf = (ctypes.c_ubyte * 32)()
            pub_len = ctypes.c_size_t(32)
            if _lib.EVP_PKEY_get_raw_public_key(pkey, pub_buf, ctypes.byref(pub_len)) != 1:
                raise RuntimeError("EVP_PKEY_get_raw_public_key(X25519) failed")
            self._pub = bytes(pub_buf[:pub_len.value])
        finally:
            _lib.EVP_PKEY_free(pkey)

    @classmethod
    def generate(cls) -> "X25519PrivateKey":
        return cls(os.urandom(32))

    @classmethod
    def from_private_bytes(cls, data: bytes) -> "X25519PrivateKey":
        return cls(data)

    def public_key(self) -> X25519PublicKey:
        return X25519PublicKey(self._pub)

    def exchange(self, peer_public_key: X25519PublicKey) -> bytes:
        priv_buf = _as_ubytes(self._raw)
        pub_buf = _as_ubytes(peer_public_key.public_bytes_raw())
        pkey_priv = _lib.EVP_PKEY_new_raw_private_key(EVP_PKEY_X25519, None, priv_buf, 32)
        if not pkey_priv:
            raise RuntimeError("EVP_PKEY_new_raw_private_key failed")
        try:
            pkey_pub = _lib.EVP_PKEY_new_raw_public_key(EVP_PKEY_X25519, None, pub_buf, 32)
            if not pkey_pub:
                raise RuntimeError("EVP_PKEY_new_raw_public_key failed")
            try:
                pctx = _lib.EVP_PKEY_CTX_new(pkey_priv, None)
                if not pctx:
                    raise RuntimeError("EVP_PKEY_CTX_new failed")
                try:
                    if _lib.EVP_PKEY_derive_init(pctx) != 1:
                        raise RuntimeError("EVP_PKEY_derive_init failed")
                    if _lib.EVP_PKEY_derive_set_peer(pctx, pkey_pub) != 1:
                        raise RuntimeError("EVP_PKEY_derive_set_peer failed")
                    shared_buf = (ctypes.c_ubyte * 32)()
                    shared_len = ctypes.c_size_t(32)
                    if _lib.EVP_PKEY_derive(pctx, shared_buf, ctypes.byref(shared_len)) != 1:
                        raise RuntimeError("EVP_PKEY_derive failed")
                    return bytes(shared_buf[:shared_len.value])
                finally:
                    _lib.EVP_PKEY_CTX_free(pctx)
            finally:
                _lib.EVP_PKEY_free(pkey_pub)
        finally:
            _lib.EVP_PKEY_free(pkey_priv)


def hkdf_sha256(ikm: bytes, length: int, salt: bytes | None, info: bytes | None) -> bytes:
    """RFC 5869 HKDF-SHA256 implementation using stdlib hmac + hashlib."""
    hash_len = 32
    if not salt:
        salt = b"\x00" * hash_len
    prk = hmac.new(salt, ikm, hashlib.sha256).digest()
    info_bytes = info or b""
    n = math.ceil(length / hash_len)
    okm = bytearray()
    t = b""
    for i in range(1, n + 1):
        t = hmac.new(prk, t + info_bytes + bytes([i]), hashlib.sha256).digest()
        okm.extend(t)
    return bytes(okm[:length])
