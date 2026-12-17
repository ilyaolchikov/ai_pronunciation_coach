# ruff: noqa: RUF012

import django.contrib.postgres.fields
import django.core.validators
import django.db.models.deletion
from django.db import migrations, models

import pronunciation_coach.web.library.models

PROTECT_PUBLICATIONS = """
CREATE FUNCTION coach_library_guard_reading_text() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF TG_OP = 'INSERT' THEN
        IF NEW.published_at IS NOT NULL THEN
            RAISE EXCEPTION 'Create a draft before publishing' USING ERRCODE = 'check_violation';
        END IF;
        RETURN NEW;
    END IF;
    IF OLD.published_at IS NOT NULL THEN
        RAISE EXCEPTION 'Published readings are immutable' USING ERRCODE = 'check_violation';
    END IF;
    IF TG_OP = 'DELETE' THEN
        RETURN OLD;
    END IF;
    RETURN NEW;
END;
$$;

CREATE TRIGGER protect_reading_text BEFORE INSERT OR UPDATE OR DELETE
ON coach_library_readingtext FOR EACH ROW EXECUTE FUNCTION coach_library_guard_reading_text();

CREATE FUNCTION coach_library_guard_unit() RETURNS trigger LANGUAGE plpgsql AS $$
DECLARE
    parent_id bigint;
    publication timestamptz;
BEGIN
    IF TG_OP = 'UPDATE' AND NEW.reading_text_id <> OLD.reading_text_id THEN
        RAISE EXCEPTION 'A practice unit cannot move between readings'
            USING ERRCODE = 'check_violation';
    END IF;
    IF TG_OP = 'DELETE' THEN
        parent_id := OLD.reading_text_id;
    ELSE
        parent_id := NEW.reading_text_id;
    END IF;
    -- Serialize sentence edits with publication.
    SELECT published_at INTO publication FROM coach_library_readingtext
    WHERE id = parent_id FOR UPDATE;
    IF publication IS NOT NULL THEN
        RAISE EXCEPTION 'Published practice units are immutable' USING ERRCODE = 'check_violation';
    END IF;
    IF TG_OP = 'DELETE' THEN
        RETURN OLD;
    END IF;
    RETURN NEW;
END;
$$;

CREATE TRIGGER protect_practice_unit BEFORE INSERT OR UPDATE OR DELETE
ON coach_library_practiceunit FOR EACH ROW EXECUTE FUNCTION coach_library_guard_unit();
"""

REMOVE_PUBLICATION_GUARDS = """
DROP TRIGGER protect_practice_unit ON coach_library_practiceunit;
DROP FUNCTION coach_library_guard_unit();
DROP TRIGGER protect_reading_text ON coach_library_readingtext;
DROP FUNCTION coach_library_guard_reading_text();
"""


class Migration(migrations.Migration):
    initial = True

    dependencies = []

    operations = [
        migrations.CreateModel(
            name="ReadingText",
            fields=[
                (
                    "id",
                    models.BigAutoField(
                        auto_created=True, primary_key=True, serialize=False, verbose_name="ID"
                    ),
                ),
                (
                    "slug",
                    models.SlugField(
                        max_length=100,
                        unique=True,
                        validators=[
                            django.core.validators.RegexValidator(
                                "\\A[a-z0-9]+(?:-[a-z0-9]+)*\\Z", "Use lowercase words and hyphens."
                            )
                        ],
                    ),
                ),
                ("title", models.CharField(max_length=160)),
                (
                    "difficulty",
                    models.CharField(
                        choices=[
                            ("beginner", "Beginner"),
                            ("intermediate", "Intermediate"),
                            ("advanced", "Advanced"),
                        ],
                        max_length=20,
                    ),
                ),
                (
                    "target_sounds",
                    django.contrib.postgres.fields.ArrayField(
                        base_field=models.CharField(max_length=24),
                        blank=True,
                        default=list,
                        help_text="Comma-separated IPA sounds, for example θ, ɹ.",
                        size=None,
                    ),
                ),
                ("published_at", models.DateTimeField(editable=False, null=True)),
            ],
        ),
        migrations.CreateModel(
            name="PracticeUnit",
            fields=[
                (
                    "id",
                    models.BigAutoField(
                        auto_created=True, primary_key=True, serialize=False, verbose_name="ID"
                    ),
                ),
                (
                    "position",
                    models.PositiveIntegerField(
                        validators=[django.core.validators.MinValueValidator(1)]
                    ),
                ),
                (
                    "text",
                    models.TextField(
                        max_length=500,
                        validators=[pronunciation_coach.web.library.models.validate_unit],
                    ),
                ),
                (
                    "reference_audio_url",
                    models.URLField(
                        blank=True,
                        max_length=500,
                        validators=[django.core.validators.URLValidator(schemes=["https"])],
                    ),
                ),
                (
                    "reading_text",
                    models.ForeignKey(
                        on_delete=django.db.models.deletion.CASCADE,
                        related_name="units",
                        to="coach_library.readingtext",
                    ),
                ),
            ],
            options={
                "ordering": ["position"],
                "constraints": [
                    models.UniqueConstraint(
                        fields=("reading_text", "position"),
                        name="unique_unit_position",
                        deferrable=models.Deferrable.DEFERRED,
                    ),
                    models.CheckConstraint(
                        condition=models.Q(("position__gte", 1)), name="positive_unit_position"
                    ),
                ],
            },
        ),
        migrations.RunSQL(PROTECT_PUBLICATIONS, REMOVE_PUBLICATION_GUARDS),
    ]
