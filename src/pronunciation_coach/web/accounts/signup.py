"""Initialize a profile when allauth creates a new learner."""

from typing import cast

from allauth.socialaccount.adapter import DefaultSocialAccountAdapter
from allauth.socialaccount.models import SocialLogin
from allauth.socialaccount.providers.openid_connect.views import login as oidc_login  # pyright: ignore[reportUnknownVariableType]
from django.conf import settings
from django.db import transaction
from django.forms import Form
from django.http import Http404, HttpRequest, HttpResponse
from django.views.decorators.http import require_POST

from pronunciation_coach.web.accounts.models import (
    DISPLAY_NAME_MAX,
    Profile,
    User,
    is_valid_timezone,
)

SIGNUP_TIMEZONE = "signup_timezone"


@require_POST
def learner_sign_in(request: HttpRequest) -> HttpResponse:
    if not settings.OIDC_CONFIGURED:
        raise Http404
    timezone = request.POST.get("timezone", "")
    request.session[SIGNUP_TIMEZONE] = timezone if is_valid_timezone(timezone) else "UTC"
    return oidc_login(request, provider_id="coach")  # pyright: ignore[reportUnknownVariableType]


class LearnerSignupAdapter(DefaultSocialAccountAdapter):
    @transaction.atomic
    def save_user(
        self, request: HttpRequest, sociallogin: SocialLogin, form: Form | None = None
    ) -> User:
        user = cast(User, super().save_user(request, sociallogin, form))  # pyright: ignore[reportUnknownMemberType]
        provider = sociallogin.account.get_provider_account()  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
        claims = cast(dict[str, object] | None, provider.get_user_data())  # pyright: ignore[reportUnknownMemberType]
        name = (claims or {}).get("name")
        preferred_name = name.strip() if isinstance(name, str) else ""
        Profile.objects.create(
            user=user,
            display_name=(preferred_name or user.get_full_name().strip())[:DISPLAY_NAME_MAX],
            timezone=request.session.pop(SIGNUP_TIMEZONE, "UTC"),
        )
        return user
