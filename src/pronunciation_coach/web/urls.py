"""HTTP entry points for the web app."""

from django.contrib import admin
from django.urls import include, path

from pronunciation_coach.web.accounts.signup import learner_sign_in
from pronunciation_coach.web.api import api

urlpatterns = [
    path("api/", api.urls),
    path("accounts/sign-in/", learner_sign_in, name="learner_sign_in"),
    path("accounts/", include("allauth.urls")),
    path("admin/", admin.site.urls),
]
