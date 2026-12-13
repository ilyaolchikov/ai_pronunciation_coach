import json
from time import time
from typing import cast
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

import jwt
from django.contrib.auth import SESSION_KEY
from django.test import Client, TestCase, override_settings
from requests import Response

from pronunciation_coach.web.accounts.models import Profile, User

ISSUER = "https://identity.example.test"
PROFILE = {"display_name": "A learner", "timezone": "Europe/Belgrade", "weekly_goal": 3}


def _auth_config(client: Client) -> dict[str, object]:
    response = client.get("/api/auth/config", secure=True)
    assert response.status_code == 200
    assert "no-store" in response.headers["Cache-Control"]
    return cast(dict[str, object], response.json())


def _csrf(client: Client) -> str:
    return str(_auth_config(client)["csrf_token"])


@override_settings(
    ALLOWED_HOSTS=["testserver"],
    CSRF_COOKIE_SECURE=True,
    SESSION_COOKIE_SECURE=True,
)
class AccountsTests(TestCase):
    def setUp(self) -> None:
        self.browser = Client(enforce_csrf_checks=True, HTTP_ORIGIN="https://testserver")

    def _open_profile(self, timezone: str = "UTC") -> object:
        response = self.browser.post(
            "/api/profile",
            {"timezone": timezone},
            "application/json",
            secure=True,
            HTTP_X_CSRFTOKEN=_csrf(self.browser),
        )
        self.assertEqual(response.status_code, 200)
        return response.json()

    def test_anonymous_requests_are_rejected(self) -> None:
        config = _auth_config(self.browser)
        self.assertIs(config["signed_in"], False)
        token = str(config["csrf_token"])
        self.assertTrue(self.browser.cookies["csrftoken"]["secure"])
        self.assertTrue(self.browser.cookies["csrftoken"]["httponly"])
        self.assertEqual(
            self.browser.post(
                "/api/profile",
                {"timezone": "UTC"},
                "application/json",
                secure=True,
                HTTP_X_CSRFTOKEN=token,
            ).status_code,
            401,
        )
        self.assertEqual(
            self.browser.delete("/api/me", secure=True, HTTP_X_CSRFTOKEN=token).status_code,
            401,
        )

    def test_retired_api_endpoints_are_unavailable(self) -> None:
        self.browser.force_login(User.objects.create_user(username="learner"))
        for path in ("/api/me", "/api/profile"):
            self.assertEqual(self.browser.get(path, secure=True).status_code, 405)
        self.assertEqual(self.browser.get("/api/openapi.json", secure=True).status_code, 404)

    def test_profile_is_validated_and_scoped_to_session(self) -> None:
        learner = User.objects.create_user(username="learner")
        other = User.objects.create_user(username="other")
        self.browser.force_login(learner)
        config = _auth_config(self.browser)
        self.assertIs(config["signed_in"], True)
        token = str(config["csrf_token"])
        self.assertEqual(
            self.browser.put("/api/profile", PROFILE, "application/json", secure=True).status_code,
            403,
        )
        for invalid in (
            {**PROFILE, "timezone": "Invalid/Timezone"},
            {**PROFILE, "weekly_goal": 8},
            {**PROFILE, "user_id": other.pk},
        ):
            self.assertEqual(
                self.browser.put(
                    "/api/profile", invalid, "application/json", secure=True, HTTP_X_CSRFTOKEN=token
                ).status_code,
                422,
            )
        self.assertEqual(
            self.browser.put(
                "/api/profile", PROFILE, "application/json", secure=True, HTTP_X_CSRFTOKEN=token
            ).status_code,
            200,
        )
        self.assertEqual(self._open_profile(), PROFILE)
        self.assertTrue(Profile.objects.filter(user=learner).exists())
        self.assertFalse(Profile.objects.filter(user=other).exists())

    def test_staff_only_admin(self) -> None:
        for staff, status in ((False, 302), (True, 200)):
            user = User.objects.create_user(username=f"staff-{staff}", is_staff=staff)
            self.browser.force_login(user)
            self.assertEqual(self.browser.get("/admin/", secure=True).status_code, status)

    def test_existing_staff_profile_uses_account_name_and_browser_timezone(self) -> None:
        staff = User.objects.create_user(
            username="staff-editor", password="test-only", is_staff=True
        )
        self.browser.force_login(staff)
        expected = {
            "display_name": "staff-editor",
            "timezone": "Europe/Belgrade",
            "weekly_goal": None,
        }
        self.assertEqual(self._open_profile("Europe/Belgrade"), expected)
        self.assertEqual(self._open_profile("Asia/Tokyo"), expected)

    def test_delete_removes_profile_and_flushes_session(self) -> None:
        user = User.objects.create_user(username="delete-me")
        Profile.objects.create(user=user, **PROFILE)
        self.browser.force_login(user)
        token = _csrf(self.browser)
        self.assertEqual(self.browser.delete("/api/me", secure=True).status_code, 403)
        self.assertEqual(
            self.browser.delete("/api/me", secure=True, HTTP_X_CSRFTOKEN=token).status_code, 204
        )
        self.assertFalse(User.objects.filter(pk=user.pk).exists())
        self.assertFalse(Profile.objects.filter(user=user).exists())
        self.assertIs(_auth_config(self.browser)["signed_in"], False)

    @override_settings(
        OIDC_CONFIGURED=True,
        SOCIALACCOUNT_PROVIDERS={
            "openid_connect": {
                "APPS": [
                    {
                        "provider_id": "coach",
                        "name": "Testing provider",
                        "client_id": "coach-client",
                        "secret": "fixture",
                        "settings": {
                            "server_url": ISSUER,
                            "oauth_pkce_enabled": True,
                            "scope": ["openid", "profile"],
                        },
                    }
                ]
            }
        },
    )
    def test_oidc_login_logout_and_returning_learner(self) -> None:
        identity = {"sub": "learner-one", "name": "  Google Profile Name  "}

        def provider_response(method: str, url: str, **options: object) -> Response:
            response = Response()
            response.status_code = 200
            response.headers["Content-Type"] = "application/json"
            payload: dict[str, object]
            if url == f"{ISSUER}/.well-known/openid-configuration":
                payload = {
                    "issuer": ISSUER,
                    "authorization_endpoint": f"{ISSUER}/authorize",
                    "token_endpoint": f"{ISSUER}/token",
                    "userinfo_endpoint": f"{ISSUER}/userinfo",
                    "jwks_uri": f"{ISSUER}/jwks",
                }
            elif url == f"{ISSUER}/token":
                self.assertEqual(method, "POST")
                self.assertIsInstance(data := options["data"], dict)
                self.assertTrue(cast(dict[str, object], data).get("code_verifier"))
                payload = {
                    "access_token": "fixture",
                    "token_type": "Bearer",
                    "id_token": jwt.encode(
                        {
                            "sub": identity["sub"],
                            "iss": ISSUER,
                            "aud": "coach-client",
                            "iat": time(),
                            "exp": time() + 300,
                        },
                        "test-signing-key-at-least-32-bytes",
                        algorithm="HS256",
                    ),
                }
            else:
                self.assertEqual(url, f"{ISSUER}/userinfo")
                payload = dict(identity)
            response._content = json.dumps(payload).encode()  # pyright: ignore[reportPrivateUsage]
            return response

        def sign_in(browser_timezone: str) -> int:
            config = _auth_config(self.browser)
            path = str(config["sign_in_url"])
            self.assertEqual(self.browser.post(path, secure=True).status_code, 403)
            with patch("requests.sessions.Session.request", side_effect=provider_response):
                start = self.browser.post(
                    path,
                    {"csrfmiddlewaretoken": config["csrf_token"], "timezone": browser_timezone},
                    secure=True,
                )
                self.assertEqual(start.status_code, 302)
                redirect = urlsplit(start.headers["Location"])
                self.assertEqual(redirect.hostname, "identity.example.test")
                query = parse_qs(redirect.query)
                self.assertEqual(set(query["scope"][0].split()), {"openid", "profile"})
                self.assertEqual(query["code_challenge_method"], ["S256"])
                response = self.browser.get(
                    "/accounts/oidc/coach/login/callback/",
                    {"state": query["state"][0], "code": "fixture-code"},
                    secure=True,
                )
                self.assertEqual(response.status_code, 302, response.content)
                self.assertEqual(response.headers["Location"], "/")
            self.assertIs(_auth_config(self.browser)["signed_in"], True)
            return int(self.browser.session[SESSION_KEY])

        first_id = sign_in("America/New_York")
        self.assertEqual(
            self._open_profile(),
            {
                "display_name": "Google Profile Name",
                "timezone": "America/New_York",
                "weekly_goal": None,
            },
        )
        self.assertTrue(self.browser.cookies["sessionid"]["secure"])
        self.assertTrue(self.browser.cookies["sessionid"]["httponly"])
        token = _csrf(self.browser)
        self.assertEqual(
            self.browser.put(
                "/api/profile", PROFILE, "application/json", secure=True, HTTP_X_CSRFTOKEN=token
            ).status_code,
            200,
        )
        self.assertEqual(self.browser.post("/api/auth/logout", secure=True).status_code, 403)
        self.assertEqual(
            self.browser.post("/api/auth/logout", secure=True, HTTP_X_CSRFTOKEN=token).status_code,
            204,
        )
        self.assertIs(_auth_config(self.browser)["signed_in"], False)
        identity["name"] = "Changed Google name"
        self.assertEqual(sign_in("Asia/Tokyo"), first_id)
        self.assertEqual(self._open_profile(), PROFILE)
        self.assertEqual(User.objects.count(), 1)

        self.browser.logout()
        identity.clear()
        identity["sub"] = "learner-two"
        self.assertNotEqual(sign_in("Invalid/Timezone"), first_id)
        self.assertEqual(
            self._open_profile(),
            {"display_name": "", "timezone": "UTC", "weekly_goal": None},
        )
