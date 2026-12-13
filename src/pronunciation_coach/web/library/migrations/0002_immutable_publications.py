from collections.abc import Sequence
from typing import ClassVar

from django.db import migrations
from django.db.migrations.operations.base import Operation

FORWARD = """
CREATE FUNCTION coach_library_guard_revision() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF TG_OP = 'INSERT' THEN
        IF NEW.published_at IS NOT NULL THEN
            RAISE EXCEPTION 'Create a draft before publishing' USING ERRCODE = 'check_violation';
        END IF;
        RETURN NEW;
    END IF;
    IF OLD.published_at IS NOT NULL THEN
        RAISE EXCEPTION 'Published reading revisions are immutable'
            USING ERRCODE = 'check_violation';
    END IF;
    IF TG_OP = 'DELETE' THEN
        RETURN OLD;
    END IF;
    RETURN NEW;
END;
$$;

CREATE TRIGGER protect_reading_revision BEFORE INSERT OR UPDATE OR DELETE
ON coach_library_readingrevision FOR EACH ROW EXECUTE FUNCTION coach_library_guard_revision();

CREATE FUNCTION coach_library_guard_unit() RETURNS trigger LANGUAGE plpgsql AS $$
DECLARE
    parent_id bigint;
    publication timestamptz;
BEGIN
    IF TG_OP = 'UPDATE' AND NEW.revision_id <> OLD.revision_id THEN
        RAISE EXCEPTION 'A practice unit cannot move between revisions'
            USING ERRCODE = 'check_violation';
    END IF;
    IF TG_OP = 'DELETE' THEN
        parent_id := OLD.revision_id;
    ELSE
        parent_id := NEW.revision_id;
    END IF;
    -- Take the same row lock as publish_revision before checking the publication state.
    SELECT published_at INTO publication FROM coach_library_readingrevision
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

REVERSE = """
DROP TRIGGER protect_practice_unit ON coach_library_practiceunit;
DROP FUNCTION coach_library_guard_unit();
DROP TRIGGER protect_reading_revision ON coach_library_readingrevision;
DROP FUNCTION coach_library_guard_revision();
"""


class Migration(migrations.Migration):
    dependencies: ClassVar[Sequence[tuple[str, str]]] = [("coach_library", "0001_initial")]
    operations: ClassVar[Sequence[Operation]] = [migrations.RunSQL(FORWARD, REVERSE)]
