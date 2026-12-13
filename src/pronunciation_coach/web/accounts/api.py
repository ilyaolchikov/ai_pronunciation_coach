"""Session-backed account endpoints used by the React app."""

from typing import Annotated, cast

from django.conf import settings
from django.contrib.auth import logout
from django.db import transaction
from django.http import HttpRequest
from django.middleware.csrf import get_token
from django.urls import reverse
from django.views.decorators.cache import never_cache
from ninja import Router, Schema
from ninja.responses import Status
from ninja.security import django_auth
from pydantic import ConfigDict, Field, StringConstraints, field_validator

from pronunciation_coach.web.accounts.models import (
    DISPLAY_NAME_MAX,
    WEEKLY_GOAL_MAX,
    Profile,
    User,
    is_valid_timezone,
)

router = Router(auth=django_auth)
router.add_decorator(never_cache, mode="view")  # pyright: ignore[reportUnknownMemberType]


class AuthConfig(Schema):
    csrf_token: str
    sign_in_url: str | None
    signed_in: bool


class BrowserTimezone(Schema):
    model_config = ConfigDict(extra="forbid")

    timezone: Annotated[str, StringConstraints(max_length=100)]


class ProfileFields(BrowserTimezone):
    display_name: Annotated[
        str, StringConstraints(strip_whitespace=True, max_length=DISPLAY_NAME_MAX)
    ]
    weekly_goal: Annotated[int, Field(strict=True, ge=1, le=WEEKLY_GOAL_MAX)] | None

    @field_validator("timezone")
    @classmethod
    def valid_timezone(cls, value: str) -> str:
        if not is_valid_timezone(value):
            raise ValueError("Use a valid time zone, for example Europe/Belgrade.")
        return value


def _user(request: HttpRequest) -> User:
    return cast(User, request.user)


def _default_name(user: User) -> str:
    username = user.get_username() if user.has_usable_password() else ""
    return (user.get_full_name().strip() or username)[:DISPLAY_NAME_MAX]


@router.get("/auth/config", auth=None, response=AuthConfig)
def auth_config(request: HttpRequest) -> AuthConfig:
    return AuthConfig(
        csrf_token=get_token(request),
        sign_in_url=reverse("learner_sign_in") if settings.OIDC_CONFIGURED else None,
        signed_in=request.user.is_authenticated,
    )


@router.post("/profile", response=ProfileFields)
def initialize_profile(request: HttpRequest, browser: BrowserTimezone) -> ProfileFields:
    user = _user(request)
    timezone = browser.timezone if is_valid_timezone(browser.timezone) else "UTC"
    profile, _ = Profile.objects.get_or_create(
        user=user, defaults={"display_name": _default_name(user), "timezone": timezone}
    )
    return ProfileFields.model_validate(profile, from_attributes=True)


@router.put("/profile", response=ProfileFields)
def update_profile(request: HttpRequest, profile: ProfileFields) -> ProfileFields:
    Profile.objects.update_or_create(user=_user(request), defaults=profile.model_dump())
    return profile


@router.post("/auth/logout", response={204: None})
def sign_out(request: HttpRequest) -> Status[None]:
    logout(request)
    return Status(204, None)


@router.delete("/me", response={204: None})
def delete_account(request: HttpRequest) -> Status[None]:
    with transaction.atomic():
        user = User.objects.select_for_update().filter(pk=_user(request).pk).first()
        if user is not None:
            user.delete()
    logout(request)
    return Status(204, None)
