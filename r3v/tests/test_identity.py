"""Шаг 2b: реестр идентичностей, имитация SGX-аттестации, enrolment.
Запуск из корня репозитория:  python -m unittest r3v.tests.test_identity -v
"""
import dataclasses
import random
import unittest

from r3v.identity import (EnrollmentError, IdentityRegistry, MockAttestationService, create_genesis,
                          genesis_user_data, make_enrollment, verify_report)
from r3v.rsa_fdh import PublicKey, generate_keypair

KEYS = [generate_keypair(512, random.Random(200 + i)) for i in range(8)]
IAS = MockAttestationService(generate_keypair(512, random.Random(999)))
FAKE_IAS = MockAttestationService(generate_keypair(512, random.Random(998)))

LATEST = b"\x11" * 32


def make_registry() -> IdentityRegistry:
    """Genesis: четыре платформы p0..p3 с ключами KEYS[0..3]."""
    return create_genesis(IAS, [(f"platform-{i}".encode(), KEYS[i].public) for i in range(4)])


def enrol(registry, key_index: int, platform: bytes, sponsor_index: int = 0, round_no: int = 5, service=IAS):
    return make_enrollment(service, platform, KEYS[key_index].public, KEYS[sponsor_index],
                           round_no, registry.genesis_hash, LATEST)


class TestAttestation(unittest.TestCase):
    def test_report_verifies_and_pseudonym_is_per_platform(self):
        a1 = IAS.attest(b"platform-A", b"\x01" * 32)
        a2 = IAS.attest(b"platform-A", b"\x02" * 32)
        b1 = IAS.attest(b"platform-B", b"\x01" * 32)
        self.assertTrue(verify_report(IAS.public_key, a1))
        self.assertEqual(a1.pseudonym, a2.pseudonym)
        self.assertNotEqual(a1.pseudonym, b1.pseudonym)

    def test_forged_or_modified_reports_fail(self):
        report = IAS.attest(b"platform-A", b"\x01" * 32)
        self.assertFalse(verify_report(FAKE_IAS.public_key, report))
        self.assertFalse(verify_report(IAS.public_key, report._replace(user_data=b"\x02" * 32)))
        self.assertFalse(verify_report(IAS.public_key, report._replace(pseudonym=b"\x03" * 32)))


class TestGenesis(unittest.TestCase):
    def test_members_and_order(self):
        registry = make_registry()
        self.assertEqual(len(registry), 4)
        self.assertEqual([m.pk for m in registry.members()], [KEYS[i].public for i in range(4)])
        self.assertTrue(all(m.enrolled_round == 0 for m in registry.members()))
        self.assertEqual(len(registry.genesis_hash), 32)

    def test_genesis_hash_depends_on_members(self):
        other = create_genesis(IAS, [(f"platform-{i}".encode(), KEYS[i].public) for i in range(3)])
        self.assertNotEqual(make_registry().genesis_hash, other.genesis_hash)

    def test_same_platform_twice_is_rejected(self):
        with self.assertRaises(EnrollmentError) as ctx:
            create_genesis(IAS, [(b"same", KEYS[0].public), (b"same", KEYS[1].public)])
        self.assertEqual(str(ctx.exception), "platform already enrolled")

    def test_duplicate_key_is_rejected(self):
        with self.assertRaises(EnrollmentError) as ctx:
            create_genesis(IAS, [(b"p0", KEYS[0].public), (b"p1", KEYS[0].public)])
        self.assertEqual(str(ctx.exception), "public key already registered")

    def test_report_for_wrong_key_is_rejected(self):
        registry = IdentityRegistry(IAS.public_key)
        report = IAS.attest(b"p0", genesis_user_data(KEYS[1].public))   # отчёт про другой ключ
        with self.assertRaises(EnrollmentError) as ctx:
            registry.add_genesis_member(KEYS[0].public, report)
        self.assertEqual(str(ctx.exception), "attestation does not bind this key")


class TestEnrollment(unittest.TestCase):
    def setUp(self):
        self.registry = make_registry()

    def test_valid_enrollment(self):
        e = enrol(self.registry, 4, b"platform-4")
        self.assertIsNone(self.registry.check_enrollment(e))
        self.registry.enroll(e, included_round=7)
        self.assertEqual(len(self.registry), 5)
        self.assertIn(KEYS[4].public, self.registry)
        identity = self.registry.get(KEYS[4].public)
        self.assertEqual(identity.enrolled_round, 7)
        self.assertEqual(self.registry.members()[-1].pk, KEYS[4].public)   # встаёт в конец порядка

    def reason(self, enrollment) -> str | None:
        return self.registry.check_enrollment(enrollment)

    def test_rejections(self):
        base = enrol(self.registry, 4, b"platform-4")
        cases = {
            "invalid public key": dataclasses.replace(base, pk=PublicKey(n=base.pk.n + 1)),
            "public key already registered": enrol(self.registry, 1, b"platform-9"),     # KEYS[1] уже в genesis
            "invalid attestation report": enrol(self.registry, 5, b"platform-5", service=FAKE_IAS),
            "attestation does not bind this key": dataclasses.replace(base, round_no=base.round_no + 1),
            "platform already enrolled": enrol(self.registry, 5, b"platform-0"),          # платформа p0 уже занята
            "unknown sponsor": make_enrollment(IAS, b"platform-6", KEYS[6].public, KEYS[7], 5,
                                               self.registry.genesis_hash, LATEST),        # KEYS[7] не член
            "invalid sponsor signature": dataclasses.replace(base, sponsor_signature=bytes(len(base.sponsor_signature))),
        }
        for expected, enrollment in cases.items():
            with self.subTest(expected=expected):
                self.assertEqual(self.reason(enrollment), expected)
                with self.assertRaises(EnrollmentError):
                    self.registry.enroll(enrollment, included_round=7)
        self.assertEqual(len(self.registry), 4)   # ни одна из попыток не изменила реестр

    def test_enrollment_cannot_be_replayed(self):
        e = enrol(self.registry, 4, b"platform-4")
        self.registry.enroll(e, included_round=7)
        self.assertEqual(self.reason(e), "public key already registered")

    def test_report_is_bound_to_this_chain(self):
        """Отчёт с другим hGB (чужая цепочка) не подходит."""
        foreign = make_enrollment(IAS, b"platform-4", KEYS[4].public, KEYS[0], 5, b"\x99" * 32, LATEST)
        self.assertEqual(self.reason(foreign), "attestation does not bind this key")

    def test_copy_is_independent(self):
        clone = self.registry.copy()
        clone.enroll(enrol(clone, 4, b"platform-4"), included_round=7)
        self.assertEqual(len(clone), 5)
        self.assertEqual(len(self.registry), 4)
        self.assertNotIn(KEYS[4].public, self.registry)
        # и платформа в оригинале по-прежнему свободна:
        self.registry.enroll(enrol(self.registry, 5, b"platform-4"), included_round=8)


if __name__ == "__main__":
    unittest.main()
