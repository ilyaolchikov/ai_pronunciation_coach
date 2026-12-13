from collections.abc import Sequence
from typing import ClassVar

from django.db import migrations, models
from django.db.migrations.operations.base import Operation


class Migration(migrations.Migration):
    dependencies: ClassVar[Sequence[tuple[str, str]]] = [
        ("coach_library", "0002_immutable_publications")
    ]
    operations: ClassVar[Sequence[Operation]] = [
        migrations.RemoveConstraint(
            model_name="practiceunit",
            name="unique_unit_position",
        ),
        migrations.AddConstraint(
            model_name="practiceunit",
            constraint=models.UniqueConstraint(
                fields=("revision", "position"),
                name="unique_unit_position",
                deferrable=models.Deferrable.DEFERRED,
            ),
        ),
    ]
