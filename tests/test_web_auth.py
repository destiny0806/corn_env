from __future__ import annotations

import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from webapp import server


ROOT = Path(__file__).resolve().parents[1]


class WebAuthTest(unittest.TestCase):
    def test_account_list_exposes_no_credentials(self) -> None:
        client = TestClient(server.app)
        response = client.get("/api/auth/accounts")
        self.assertEqual(response.status_code, 200)
        accounts = response.json()["accounts"]
        self.assertGreaterEqual(len(accounts), 5)
        self.assertNotIn("password", accounts[0])
        self.assertNotIn("password_hash", accounts[0])

    def test_user_login_and_logout(self) -> None:
        client = TestClient(server.app)
        login = client.post(
            "/api/auth/login",
            json={"username": "farmer01", "password": "Shihe@User1", "role": "user"},
        )
        self.assertEqual(login.status_code, 200, login.text)
        self.assertTrue(login.json()["authenticated"])
        self.assertEqual(login.json()["role"], "user")
        self.assertEqual(login.json()["username"], "farmer01")
        self.assertEqual(client.get("/api/admin/overview").status_code, 403)

        session = client.get("/api/session")
        self.assertEqual(session.status_code, 200)
        self.assertTrue(session.json()["authenticated"])

        logout = client.post("/api/auth/logout")
        self.assertEqual(logout.status_code, 200)
        self.assertFalse(client.get("/api/session").json()["authenticated"])

    def test_admin_login_requires_matching_role(self) -> None:
        client = TestClient(server.app)
        mismatch = client.post(
            "/api/auth/login",
            json={"username": "admin01", "password": "Shihe@Admin1", "role": "user"},
        )
        self.assertEqual(mismatch.status_code, 403)
        self.assertIn("身份", mismatch.json()["detail"])

        invalid = client.post(
            "/api/auth/login",
            json={"username": "admin01", "password": "wrong-password", "role": "admin"},
        )
        self.assertEqual(invalid.status_code, 401)

        login = client.post(
            "/api/auth/login",
            json={"username": "admin01", "password": "Shihe@Admin1", "role": "admin"},
        )
        self.assertEqual(login.status_code, 200, login.text)
        self.assertEqual(login.json()["role"], "admin")
        self.assertEqual(client.get("/api/session").json()["role"], "admin")

    def test_logged_in_accounts_cannot_switch_roles(self) -> None:
        client = TestClient(server.app)
        user_login = client.post(
            "/api/auth/login",
            json={"username": "farmer01", "password": "Shihe@User1", "role": "user"},
        )
        self.assertEqual(user_login.status_code, 200, user_login.text)

        user_switch = client.post("/api/session/role", json={"role": "admin"})
        self.assertEqual(user_switch.status_code, 403, user_switch.text)
        self.assertEqual(client.get("/api/session").json()["role"], "user")
        self.assertEqual(client.get("/api/admin/overview").status_code, 403)

        logout = client.post("/api/auth/logout")
        self.assertEqual(logout.status_code, 200, logout.text)

        admin_login = client.post(
            "/api/auth/login",
            json={"username": "admin01", "password": "Shihe@Admin1", "role": "admin"},
        )
        self.assertEqual(admin_login.status_code, 200, admin_login.text)

        admin_switch = client.post("/api/session/role", json={"role": "user"})
        self.assertEqual(admin_switch.status_code, 403, admin_switch.text)
        self.assertEqual(client.get("/api/session").json()["role"], "admin")

    def test_role_endpoint_rejects_unauthenticated_switch(self) -> None:
        client = TestClient(server.app)
        response = client.post("/api/session/role", json={"role": "admin"})
        self.assertEqual(response.status_code, 403, response.text)
        session = client.get("/api/session").json()
        self.assertFalse(session["authenticated"])
        self.assertEqual(session["role"], "user")

    def test_forged_or_legacy_admin_cookie_is_rejected(self) -> None:
        client = TestClient(server.app)
        legacy_token = server._create_role_token("admin")
        client.cookies.set(server.SESSION_COOKIE_NAME, legacy_token)
        self.assertFalse(client.get("/api/session").json()["authenticated"])
        self.assertEqual(client.get("/api/admin/overview").status_code, 403)

        mismatched_token = server._create_role_token(
            "admin",
            username="farmer01",
            display_name="种植户 01",
        )
        client.cookies.set(server.SESSION_COOKIE_NAME, mismatched_token)
        self.assertFalse(client.get("/api/session").json()["authenticated"])
        self.assertEqual(client.get("/api/admin/overview").status_code, 403)

    def test_role_selector_is_read_only_and_uses_server_session(self) -> None:
        html = (ROOT / "webapp" / "static" / "index.html").read_text(encoding="utf-8")
        script = (ROOT / "webapp" / "static" / "app.js").read_text(encoding="utf-8")
        self.assertIn('id="roleSelect" aria-label="当前登录身份" disabled', html)
        self.assertNotIn("/api/session/role", script)
        self.assertNotIn("care_rag_role_v1", script)


if __name__ == "__main__":
    unittest.main()
