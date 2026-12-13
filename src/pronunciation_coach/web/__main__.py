"""Run Django management commands for the web app."""

import os
import sys

from django.core.management import execute_from_command_line

if __name__ == "__main__":
    os.environ.setdefault("DJANGO_SETTINGS_MODULE", "pronunciation_coach.web.settings")
    execute_from_command_line(sys.argv)
