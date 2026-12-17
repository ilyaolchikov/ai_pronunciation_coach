from __future__ import annotations

from typing import TYPE_CHECKING

from django.contrib import admin, messages
from django.core.exceptions import ValidationError
from django.db.models import QuerySet
from django.http import HttpRequest

from pronunciation_coach.web.library.models import PracticeUnit, ReadingText
from pronunciation_coach.web.library.services import publish_reading

if TYPE_CHECKING:
    TextAdminBase = admin.ModelAdmin[ReadingText]
    UnitInlineBase = admin.TabularInline[PracticeUnit, ReadingText]
else:
    TextAdminBase = admin.ModelAdmin
    UnitInlineBase = admin.TabularInline


class UnitInline(UnitInlineBase):
    model = PracticeUnit
    extra = 1

    def has_add_permission(self, request: HttpRequest, obj: ReadingText | None) -> bool:
        return (obj is None or obj.published_at is None) and super().has_add_permission(
            request, obj
        )

    def has_change_permission(self, request: HttpRequest, obj: ReadingText | None = None) -> bool:
        return (obj is None or obj.published_at is None) and super().has_change_permission(
            request, obj
        )

    def has_delete_permission(self, request: HttpRequest, obj: ReadingText | None = None) -> bool:
        return (obj is None or obj.published_at is None) and super().has_delete_permission(
            request, obj
        )


@admin.register(ReadingText)
class ReadingTextAdmin(TextAdminBase):
    list_display = ("title", "slug", "difficulty", "published_at")
    list_filter = ("difficulty", "published_at")
    search_fields = ("title", "slug")
    inlines = (UnitInline,)
    actions = ("publish_drafts",)

    def get_readonly_fields(
        self, request: HttpRequest, obj: ReadingText | None = None
    ) -> tuple[str, ...]:
        return ("slug", "published_at") if obj else ()

    def has_change_permission(self, request: HttpRequest, obj: ReadingText | None = None) -> bool:
        return (obj is None or obj.published_at is None) and super().has_change_permission(
            request, obj
        )

    def has_delete_permission(self, request: HttpRequest, obj: ReadingText | None = None) -> bool:
        # Retain published history and keep the bulk-delete action off this model.
        return bool(
            obj and obj.published_at is None and super().has_delete_permission(request, obj)
        )

    @admin.action(description="Publish selected drafts", permissions=["change"])
    def publish_drafts(self, request: HttpRequest, queryset: QuerySet[ReadingText]) -> None:
        for reading in queryset.order_by("pk"):
            try:
                publish_reading(reading)
            except ValidationError as error:
                self.message_user(request, f"{reading}: {' '.join(error.messages)}", messages.ERROR)
            else:
                self.message_user(request, f"Published {reading}.", messages.SUCCESS)
