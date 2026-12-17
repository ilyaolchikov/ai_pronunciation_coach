from argparse import ArgumentParser

from django.core.management.base import BaseCommand, CommandError
from django.utils import timezone

from pronunciation_coach.web.practice.models import AttemptSoundEvidence


class Command(BaseCommand):
    help = "Delete expired drill evidence in batches."

    def add_arguments(self, parser: ArgumentParser) -> None:
        parser.add_argument("--batch-size", type=int, default=1000)
        parser.add_argument("--dry-run", action="store_true")

    def handle(self, *args: object, **options: object) -> None:
        batch_size = options["batch_size"]
        if not isinstance(batch_size, int) or batch_size < 1:
            raise CommandError("Batch size must be a positive integer.")

        expired = AttemptSoundEvidence.objects.filter(expires_at__lt=timezone.now()).order_by(
            "expires_at", "pk"
        )
        if options["dry_run"]:
            self.stdout.write(f"Expired sound evidence rows: {expired.count()}")
            return

        total = 0
        while ids := list(expired.values_list("pk", flat=True)[:batch_size]):
            deleted, _ = expired.filter(pk__in=ids).delete()
            total += deleted
        self.stdout.write(f"Deleted {total} expired sound evidence rows.")
