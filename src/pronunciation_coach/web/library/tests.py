from io import StringIO

from django.core.management import call_command
from django.db import IntegrityError, transaction
from django.test import TestCase, override_settings
from django.urls import reverse

from pronunciation_coach.prompts import load_prompts
from pronunciation_coach.web.accounts.models import User
from pronunciation_coach.web.library.models import PracticeUnit, ReadingRevision, ReadingText


@override_settings(ALLOWED_HOSTS=["testserver"])
class ReadingLibraryTests(TestCase):
    def test_staff_workflow_publishes_immutable_revisions(self) -> None:
        text_url = "/api/library/texts/weather-drill"
        revisions_url = reverse("admin:coach_library_readingrevision_changelist")
        self.client.force_login(User.objects.create_user(username="learner"))
        self.assertEqual(self.client.get(revisions_url).status_code, 302)
        self.client.force_login(User.objects.create_superuser(username="editor"))
        create_text = self.client.post(
            reverse("admin:coach_library_readingtext_add"),
            {
                "slug": "weather-drill",
                "_save": "Save",
            },
        )
        self.assertEqual(create_text.status_code, 302)
        text = ReadingText.objects.get(slug="weather-drill")
        revision_add_url = reverse("admin:coach_library_readingrevision_add")
        self.assertNotContains(self.client.get(revision_add_url), 'name="locale"')
        create_draft = self.client.post(
            revision_add_url,
            {
                "reading_text": text.pk,
                "title": "Thinking about the weather",
                "difficulty": "beginner",
                "target_sounds": "θ, ð",
                "units-TOTAL_FORMS": "2",
                "units-INITIAL_FORMS": "0",
                "units-0-position": "1",
                "units-0-text": "Three clouds passed overhead.",
                "units-0-reference_audio_url": "https://example.test/three.wav",
                "units-1-position": "2",
                "units-1-text": "Then the sun came out.",
                "_save": "Save",
            },
        )
        self.assertEqual(create_draft.status_code, 302)
        first = ReadingRevision.objects.get(reading_text=text, number=1)
        self.assertEqual(self.client.get(text_url).status_code, 404)
        self._admin_action("publish_drafts", first.pk)
        first.refresh_from_db()
        self.assertIsNotNone(first.published_at)
        detail = self.client.get(text_url).json()
        self.assertNotIn("revision", detail)
        self.assertNotIn("locale", detail)
        unit_id = detail["units"][0]["id"]
        self.assertEqual([unit["position"] for unit in detail["units"]], [1, 2])
        self.assertEqual(
            detail["units"][0]["reference_audio_url"], "https://example.test/three.wav"
        )
        self.assertIsNone(detail["units"][1]["reference_audio_url"])

        for filters, matches in (
            ({"difficulty": "beginner", "length": "passage", "target_sound": "θ"}, True),
            ({"difficulty": "advanced"}, False),
            ({"length": "sentence"}, False),
            ({"target_sound": "ɹ"}, False),
        ):
            result = self.client.get("/api/library/texts", filters).json()
            self.assertEqual(bool(result["texts"]), matches)
            self.assertIn("θ", result["target_sounds"])

        with self.assertRaises(IntegrityError), transaction.atomic():
            ReadingRevision.objects.filter(pk=first.pk).update(title="Changed")
        with self.assertRaises(IntegrityError), transaction.atomic():
            PracticeUnit.objects.filter(pk=unit_id).update(text="Changed")
        with self.assertRaises(IntegrityError), transaction.atomic():
            PracticeUnit.objects.create(revision=first, position=3, text="Another sentence.")
        with self.assertRaises(IntegrityError), transaction.atomic():
            ReadingRevision.objects.filter(pk=first.pk).delete()

        self._admin_action("create_draft_copies", first.pk)
        second = ReadingRevision.objects.get(reading_text=text, number=2)
        PracticeUnit.objects.filter(revision=second, position=1).update(
            text="Three birds flew past."
        )
        self.assertEqual(self.client.get(text_url).json()["first_unit_id"], unit_id)
        self._admin_action("publish_drafts", second.pk)
        self.client.logout()
        current = self.client.get(text_url).json()
        self.assertNotEqual(current["first_unit_id"], unit_id)
        self.assertEqual(current["units"][0]["text"], "Three birds flew past.")
        self.assertEqual(PracticeUnit.objects.get(pk=unit_id).text, "Three clouds passed overhead.")

    def _admin_action(self, action: str, pk: int) -> None:
        result = self.client.post(
            reverse("admin:coach_library_readingrevision_changelist"),
            {"action": action, "_selected_action": pk, "index": 0},
        )
        self.assertEqual(result.status_code, 302)

    def test_admin_can_reorder_draft_sentences(self) -> None:
        self.client.force_login(User.objects.create_superuser(username="editor"))
        draft = ReadingRevision.objects.create(
            reading_text=ReadingText.objects.create(slug="reorder-drill"),
            number=1,
            title="Reorder drill",
            difficulty="beginner",
        )
        first = PracticeUnit.objects.create(revision=draft, position=1, text="First sentence.")
        second = PracticeUnit.objects.create(revision=draft, position=2, text="Second sentence.")
        url = reverse("admin:coach_library_readingrevision_change", args=[draft.pk])
        swap = {
            "title": draft.title,
            "difficulty": draft.difficulty,
            "units-TOTAL_FORMS": 2,
            "units-INITIAL_FORMS": 2,
            "units-0-id": first.pk,
            "units-0-position": 2,
            "units-0-text": first.text,
            "units-1-id": second.pk,
            "units-1-position": 1,
            "units-1-text": second.text,
            "_save": "Save",
        }
        duplicate = self.client.post(url, {**swap, "units-1-position": 2})
        self.assertContains(duplicate, "Please correct the duplicate data")
        self.assertEqual(self.client.post(url, swap).status_code, 302)
        self.assertEqual(
            list(PracticeUnit.objects.filter(revision=draft).values_list("pk", "position")),
            [(second.pk, 1), (first.pk, 2)],
        )

    def test_seed_is_repeatable(self) -> None:
        call_command("seed_reading_library", stdout=StringIO())
        call_command("seed_reading_library", stdout=StringIO())
        self.assertEqual(ReadingRevision.objects.count(), len(load_prompts()) + 3)
        result = self.client.get(
            "/api/library/texts", {"length": "passage", "target_sound": "θ"}
        ).json()
        self.assertEqual([text["slug"] for text in result["texts"]], ["th-at-the-market"])
