"""WSGI entry point for the Django app."""

import os

from django.core.wsgi import get_wsgi_application

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "pronunciation_coach.web.settings")
application = get_wsgi_application()
