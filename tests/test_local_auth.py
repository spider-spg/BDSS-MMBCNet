import json
import tempfile
import unittest
from pathlib import Path

from local_auth import LocalAuthStore


class LocalAuthStoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.store_path = Path(self.temporary_directory.name) / "users.json"
        self.store = LocalAuthStore(self.store_path)

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def test_registration_persists_hash_and_authenticates(self) -> None:
        profile = self.store.register(
            "Dr.", "Ada Lovelace", "Radiologist", "ADA@example.com", "a-strong-password"
        )

        self.assertEqual(profile["email"], "ada@example.com")
        self.assertEqual(
            self.store.authenticate("Ada@example.com", "a-strong-password"), profile
        )
        self.assertIsNone(self.store.authenticate("ada@example.com", "wrong-password"))

        stored_user = json.loads(self.store_path.read_text(encoding="utf-8"))[
            "ada@example.com"
        ]
        self.assertNotIn("password", stored_user)
        self.assertNotEqual(stored_user["password_hash"], "a-strong-password")
        self.assertNotIn("password_hash", profile)

    def test_duplicate_email_and_empty_password_are_rejected(self) -> None:
        self.store.register("Dr.", "Ada Lovelace", "Radiologist", "ada@example.com", "a-strong-password")

        with self.assertRaisesRegex(ValueError, "Password is required"):
            self.store.register("Dr.", "Grace Hopper", "Doctor", "grace@example.com", "")
        with self.assertRaisesRegex(ValueError, "already exists"):
            self.store.register("Dr.", "Ada Lovelace", "Radiologist", "ADA@example.com", "another-password")


if __name__ == "__main__":
    unittest.main()
