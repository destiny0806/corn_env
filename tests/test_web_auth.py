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
        self.assertEqual(len(accounts), 3)
        self.assertEqual({account["role"] for account in accounts}, {"user", "admin", "superadmin"})
        self.assertEqual(
            {account["display_name"] for account in accounts},
            {"游客体验账户", "管理员体验账户", "超级管理员账户"},
        )
        self.assertNotIn("password", accounts[0])
        self.assertNotIn("password_hash", accounts[0])

    def test_one_click_experience_entry_requires_no_password(self) -> None:
        client = TestClient(server.app)
        for role, display_name in (
            ("user", "游客体验账户"),
            ("admin", "管理员体验账户"),
        ):
            client.post("/api/auth/logout")
            response = client.post("/api/auth/enter", json={"role": role})
            self.assertEqual(response.status_code, 200, response.text)
            payload = response.json()
            self.assertTrue(payload["authenticated"])
            self.assertEqual(payload["role"], role)
            self.assertEqual(payload["display_name"], display_name)
            self.assertEqual(client.get("/api/session").json()["role"], role)

        client.post("/api/auth/logout")
        client.post("/api/auth/enter", json={"role": "user"})
        switch_attempt = client.post("/api/auth/enter", json={"role": "admin"})
        self.assertEqual(switch_attempt.status_code, 403, switch_attempt.text)
        self.assertEqual(client.get("/api/session").json()["role"], "user")

    def test_super_admin_requires_password(self) -> None:
        client = TestClient(server.app)
        direct_enter = client.post("/api/auth/enter", json={"role": "superadmin"})
        self.assertEqual(direct_enter.status_code, 403, direct_enter.text)
        self.assertFalse(client.get("/api/session").json()["authenticated"])

        wrong = client.post(
            "/api/auth/login",
            json={"username": "superadmin01", "password": "wrong-password", "role": "superadmin"},
        )
        self.assertEqual(wrong.status_code, 401, wrong.text)

        login = client.post(
            "/api/auth/login",
            json={"username": "superadmin01", "password": "qazwsx123", "role": "superadmin"},
        )
        self.assertEqual(login.status_code, 200, login.text)
        payload = login.json()
        self.assertEqual(payload["role"], "superadmin")
        self.assertIn("kb:write", payload["capabilities"])
        self.assertEqual(client.get("/api/session").json()["role"], "superadmin")

    def test_admin_is_read_only(self) -> None:
        client = TestClient(server.app)
        login = client.post(
            "/api/auth/login",
            json={"username": "admin01", "password": "Shihe@Admin1", "role": "admin"},
        )
        self.assertEqual(login.status_code, 200, login.text)
        capabilities = login.json()["capabilities"]
        self.assertIn("kb:read", capabilities)
        self.assertNotIn("kb:write", capabilities)
        self.assertNotIn("kb:delete", capabilities)

        read_response = client.get("/api/admin/kb/import/audit?limit=1")
        self.assertEqual(read_response.status_code, 200, read_response.text)
        write_response = client.delete("/api/admin/kb/drafts/not-allowed-for-admin")
        self.assertEqual(write_response.status_code, 403, write_response.text)
        self.assertIn("没有数据修改权限", write_response.json()["detail"])

        client.post("/api/auth/logout")
        super_login = client.post(
            "/api/auth/login",
            json={"username": "superadmin01", "password": "qazwsx123", "role": "superadmin"},
        )
        self.assertEqual(super_login.status_code, 200, super_login.text)
        super_write = client.delete("/api/admin/kb/drafts/not-allowed-for-admin")
        self.assertNotEqual(super_write.status_code, 403, super_write.text)

    def test_legacy_experience_accounts_are_not_available(self) -> None:
        client = TestClient(server.app)
        response = client.post(
            "/api/auth/login",
            json={"username": "farmer01", "password": "Shihe@User1", "role": "user"},
        )
        self.assertEqual(response.status_code, 401)

    def test_user_login_and_logout(self) -> None:
        client = TestClient(server.app)
        login = client.post(
            "/api/auth/login",
            json={"username": "guest01", "password": "Shihe@User1", "role": "user"},
        )
        self.assertEqual(login.status_code, 200, login.text)
        self.assertTrue(login.json()["authenticated"])
        self.assertEqual(login.json()["role"], "user")
        self.assertEqual(login.json()["username"], "guest01")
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
            json={"username": "guest01", "password": "Shihe@User1", "role": "user"},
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
            username="guest01",
            display_name="游客体验账户",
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
        self.assertIn('data-experience-role="superadmin"', html)
        self.assertIn('id="superAdminLoginForm"', html)
        self.assertIn('id="permissionDeniedDialog"', html)
        self.assertIn("requireSuperAdmin", script)


if __name__ == "__main__":
    unittest.main()
