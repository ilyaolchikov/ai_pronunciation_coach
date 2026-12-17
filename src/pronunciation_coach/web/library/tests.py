from io import StringIO

from django.core.management import call_command
from django.db import IntegrityError, transaction
from django.test import TestCase, override_settings
from django.urls import reverse

from pronunciation_coach.prompts import load_catalogue
from pronunciation_coach.web.accounts.models import User
from pronunciation_coach.web.library.models import PracticeUnit, ReadingText


@override_settings(ALLOWED_HOSTS=["testserver"])
class ReadingLibraryTests(TestCase):
    def test_staff_workflow_publishes_immutable_readings(self) -> None:
        text_url = "/api/library/texts/weather-drill"
        self.client.force_login(User.objects.create_superuser(username="editor"))
        create_draft = self.client.post(
            reverse("admin:coach_library_readingtext_add"),
            {
                "slug": "weather-drill",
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
        reading = ReadingText.objects.get(slug="weather-drill")
        self.assertEqual(self.client.get(text_url).status_code, 404)
        publish = self.client.post(
            reverse("admin:coach_library_readingtext_changelist"),
            {"action": "publish_drafts", "_selected_action": reading.pk, "index": 0},
        )
        self.assertEqual(publish.status_code, 302)
        reading.refresh_from_db()
        self.assertIsNotNone(reading.published_at)
        self.client.logout()
        detail = self.client.get(text_url).json()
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
            ReadingText.objects.filter(pk=reading.pk).update(title="Changed")
        with self.assertRaises(IntegrityError), transaction.atomic():
            PracticeUnit.objects.filter(pk=unit_id).update(text="Changed")
        with self.assertRaises(IntegrityError), transaction.atomic():
            PracticeUnit.objects.create(reading_text=reading, position=3, text="Another sentence.")
        with self.assertRaises(IntegrityError), transaction.atomic():
            ReadingText.objects.filter(pk=reading.pk).delete()
        self.assertEqual(self.client.get(text_url).json()["first_unit_id"], unit_id)
        self.assertEqual(PracticeUnit.objects.get(pk=unit_id).text, "Three clouds passed overhead.")

    def test_admin_can_reorder_draft_sentences(self) -> None:
        self.client.force_login(User.objects.create_superuser(username="editor"))
        draft = ReadingText.objects.create(
            slug="reorder-drill", title="Reorder drill", difficulty="beginner"
        )
        first = PracticeUnit.objects.create(reading_text=draft, position=1, text="First sentence.")
        second = PracticeUnit.objects.create(
            reading_text=draft, position=2, text="Second sentence."
        )
        url = reverse("admin:coach_library_readingtext_change", args=[draft.pk])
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
            list(PracticeUnit.objects.filter(reading_text=draft).values_list("pk", "position")),
            [(second.pk, 1), (first.pk, 2)],
        )

    def test_seed_is_repeatable(self) -> None:
        call_command("seed_reading_library", stdout=StringIO())
        readings = len(load_catalogue().readings)
        units = PracticeUnit.objects.order_by("pk").values_list("pk", "reading_text_id")
        original_units = list(units)
        output = StringIO()
        call_command("seed_reading_library", stdout=output)
        self.assertIn("Published 0 new reading texts.", output.getvalue())
        self.assertEqual(ReadingText.objects.count(), readings)
        self.assertEqual(list(units.all()), original_units)
        result = self.client.get(
            "/api/library/texts", {"length": "passage", "target_sound": "θ"}
        ).json()
        self.assertEqual([text["slug"] for text in result["texts"]], ["th-at-the-market"])
