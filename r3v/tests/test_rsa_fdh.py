"""Шаг 2a: подпись и VRF на RSA-FDH + сквозная проверка «VRF -> puzzle».
Запуск из корня репозитория:  python -m unittest r3v.tests.test_rsa_fdh -v
"""
import random
import unittest

from gmpy2 import mpz, powmod

from r3v.encoding import element_to_bytes
from r3v.hashing import hash_to_group
from r3v.params import PuzzleParams
from r3v.puzzle import VDFPuzzle
from r3v.rsa_fdh import (PUBLIC_EXPONENT, PublicKey, generate_keypair, sign, validate_public_key,
                         verify_signature, vrf_prove, vrf_verify)
from r3v.testing import make_test_group

KEYS = [generate_keypair(512, random.Random(100 + i)) for i in range(3)]
SK, OTHER_SK = KEYS[0], KEYS[1]
PK, OTHER_PK = SK.public, OTHER_SK.public


def flip_first_byte(data: bytes) -> bytes:
    return bytes([data[0] ^ 1]) + data[1:]


class TestKeys(unittest.TestCase):
    def test_key_shape_and_consistency(self):
        for sk in KEYS:
            n = int(sk.public.n)
            self.assertEqual(n.bit_length(), 512)
            self.assertTrue(validate_public_key(sk.public))
            m = 123456789
            self.assertEqual(powmod(powmod(m, PUBLIC_EXPONENT, sk.public.n), sk.d, sk.public.n), m)

    def test_seeded_generation_is_reproducible(self):
        a = generate_keypair(512, random.Random(5))
        b = generate_keypair(512, random.Random(5))
        c = generate_keypair(512, random.Random(6))
        self.assertEqual(a, b)
        self.assertNotEqual(a.public.n, c.public.n)

    def test_bad_sizes_rejected(self):
        with self.assertRaises(ValueError):
            generate_keypair(100)
        with self.assertRaises(ValueError):
            generate_keypair(513)

    def test_public_key_validation(self):
        self.assertFalse(validate_public_key(PublicKey(n=PK.n + 1)))      # чётный модуль
        self.assertFalse(validate_public_key(PublicKey(n=PK.n, e=3)))
        self.assertFalse(validate_public_key(PublicKey(n=mpz(65537 * 3))))  # слишком мал

    def test_fingerprint_is_stable_and_distinct(self):
        self.assertEqual(PK.fingerprint(), PublicKey(n=PK.n).fingerprint())
        self.assertNotEqual(PK.fingerprint(), OTHER_PK.fingerprint())


class TestSignatures(unittest.TestCase):
    def test_roundtrip_and_determinism(self):
        sig = sign(SK, b"block header")
        self.assertTrue(verify_signature(PK, b"block header", sig))
        self.assertEqual(sig, sign(SK, b"block header"))
        self.assertEqual(len(sig), PK.size_bytes)

    def test_rejections(self):
        sig = sign(SK, b"msg")
        self.assertFalse(verify_signature(PK, b"other msg", sig))
        self.assertFalse(verify_signature(OTHER_PK, b"msg", sig))
        self.assertFalse(verify_signature(PK, b"msg", flip_first_byte(sig)))
        self.assertFalse(verify_signature(PK, b"msg", sig[:-1]))
        self.assertFalse(verify_signature(PK, b"msg", sig + b"\x00"))
        self.assertFalse(verify_signature(PK, b"msg", bytes(PK.size_bytes)))                         # 0
        self.assertFalse(verify_signature(PK, b"msg", int(PK.n).to_bytes(PK.size_bytes, "big")))     # n (не < n)


class TestVRF(unittest.TestCase):
    def test_roundtrip_determinism_length(self):
        out = vrf_prove(SK, b"alpha")
        self.assertTrue(vrf_verify(PK, b"alpha", out.beta, out.proof))
        self.assertEqual(out, vrf_prove(SK, b"alpha"))
        self.assertEqual(len(out.beta), 32)

    def test_outputs_differ_by_input_and_key(self):
        betas = {vrf_prove(SK, f"alpha-{i}".encode()).beta for i in range(30)}
        self.assertEqual(len(betas), 30)
        self.assertNotEqual(vrf_prove(SK, b"alpha").beta, vrf_prove(OTHER_SK, b"alpha").beta)

    def test_rejections(self):
        out = vrf_prove(SK, b"alpha")
        self.assertFalse(vrf_verify(PK, b"other alpha", out.beta, out.proof))
        self.assertFalse(vrf_verify(OTHER_PK, b"alpha", out.beta, out.proof))
        self.assertFalse(vrf_verify(PK, b"alpha", flip_first_byte(out.beta), out.proof))
        self.assertFalse(vrf_verify(PK, b"alpha", out.beta, flip_first_byte(out.proof)))
        self.assertFalse(vrf_verify(PK, b"alpha", out.beta, out.proof[:-1]))
        self.assertFalse(vrf_verify(PK, b"alpha", out.beta, bytes(PK.size_bytes)))

    def test_uniqueness_no_second_valid_output(self):
        """Единственный корень e-й степени: чужое «доказательство» от того же alpha не проходит."""
        out = vrf_prove(SK, b"alpha")
        forged = vrf_prove(OTHER_SK, b"alpha")
        self.assertFalse(vrf_verify(PK, b"alpha", forged.beta, forged.proof))

    def test_domain_separation_between_signature_and_vrf(self):
        sig = sign(SK, b"msg")
        beta_for_sig = vrf_prove(SK, b"msg").beta
        self.assertFalse(vrf_verify(PK, b"msg", beta_for_sig, sig))   # подпись не годится как VRF-доказательство
        proof = vrf_prove(SK, b"msg").proof
        self.assertFalse(verify_signature(PK, b"msg", proof))         # и наоборот


class TestVrfFeedsPuzzle(unittest.TestCase):
    """Algorithm 1, строки 3-12 целиком: x_r = VRF(s_{r-1}) -> puzzle -> проверка чужой ноды."""

    def test_candidate_pipeline(self):
        group = make_test_group()
        puzzle = VDFPuzzle(PuzzleParams(group=group, difficulty=16, delta=8))
        s_prev = hash_to_group(group, b"genesis")               # решение предыдущего раунда
        alpha = element_to_bytes(group, s_prev)
        self.assertEqual(len(alpha), (int(group.N).bit_length() + 7) // 8)

        vrf = vrf_prove(SK, alpha)
        sol = puzzle.solve(vrf.beta)

        # проверяющий знает только PK, s_prev и содержимое заголовка:
        self.assertTrue(vrf_verify(PK, alpha, vrf.beta, vrf.proof))
        self.assertTrue(puzzle.verify(vrf.beta, sol.t, sol.s, sol.proof))

        # решение чужого кандидата (другой ключ -> другой вход -> другое задание) не подходит:
        other = vrf_prove(OTHER_SK, alpha)
        self.assertNotEqual(other.beta, vrf.beta)
        self.assertFalse(puzzle.verify(other.beta, sol.t, sol.s, sol.proof))
        self.assertFalse(vrf_verify(OTHER_PK, alpha, vrf.beta, vrf.proof))


if __name__ == "__main__":
    unittest.main()
