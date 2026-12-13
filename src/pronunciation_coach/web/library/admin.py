from __future__ import annotations

from typing import TYPE_CHECKING

from django.contrib import admin, messages
from django.core.exceptions import ValidationError
from django.db.models import QuerySet
from django.forms import ModelForm
from django.http import HttpRequest

from pronunciation_coach.web.library.models import PracticeUnit, ReadingRevision, ReadingText
from pronunciation_coach.web.library.services import (
    copy_published_revision,
    next_revision_number,
    publish_revision,
)

if TYPE_CHECKING:
    TextAdminBase = admin.ModelAdmin[ReadingText]
    RevisionAdminBase = admin.ModelAdmin[ReadingRevision]
    UnitInlineBase = admin.TabularInline[PracticeUnit, ReadingRevision]
else:
    TextAdminBase = admin.ModelAdmin
    RevisionAdminBase = admin.ModelAdmin
    UnitInlineBase = admin.TabularInline


@admin.register(ReadingText)
class ReadingTextAdmin(TextAdminBase):
    def get_readonly_fields(
        self, request: HttpRequest, obj: ReadingText | None = None
    ) -> tuple[str, ...]:
        return ("slug",) if obj else ()

    def has_delete_permission(self, request: HttpRequest, obj: ReadingText | None = None) -> bool:
        return False


class UnitInline(UnitInlineBase):
    model = PracticeUnit
    extra = 1

    def has_add_permission(self, request: HttpRequest, obj: ReadingRevision | None) -> bool:
        return (obj is None or obj.published_at is None) and super().has_add_permission(
            request, obj
        )

    def has_change_permission(
        self, request: HttpRequest, obj: ReadingRevision | None = None
    ) -> bool:
        return (obj is None or obj.published_at is None) and super().has_change_permission(
            request, obj
        )

    def has_delete_permission(
        self, request: HttpRequest, obj: ReadingRevision | None = None
    ) -> bool:
        return (obj is None or obj.published_at is None) and super().has_delete_permission(
            request, obj
        )


@admin.register(ReadingRevision)
class ReadingRevisionAdmin(RevisionAdminBase):
    list_display = ("title", "reading_text", "number", "difficulty", "published_at")
    list_filter = ("difficulty", "published_at")
    search_fields = ("title", "reading_text__slug")
    inlines = (UnitInline,)
    actions = ("publish_drafts", "create_draft_copies")
    list_select_related = ("reading_text",)

    def get_readonly_fields(
        self, request: HttpRequest, obj: ReadingRevision | None = None
    ) -> tuple[str, ...]:
        return ("reading_text", "number", "published_at") if obj else ()

    def has_change_permission(
        self, request: HttpRequest, obj: ReadingRevision | None = None
    ) -> bool:
        return (obj is None or obj.published_at is None) and super().has_change_permission(
            request, obj
        )

    def has_delete_permission(
        self, request: HttpRequest, obj: ReadingRevision | None = None
    ) -> bool:
        # Retain published history and keep the bulk-delete action off this model.
        return bool(
            obj and obj.published_at is None and super().has_delete_permission(request, obj)
        )

    def save_model(
        self,
        request: HttpRequest,
        obj: ReadingRevision,
        form: ModelForm[ReadingRevision],
        change: bool,
    ) -> None:
        if not change:
            obj.number = next_revision_number(obj.reading_text_id)
        super().save_model(request, obj, form, change)

    @admin.action(description="Publish selected drafts", permissions=["change"])
    def publish_drafts(self, request: HttpRequest, queryset: QuerySet[ReadingRevision]) -> None:
        for revision in queryset.order_by("reading_text_id", "number"):
            try:
                publish_revision(revision)
            except ValidationError as error:
                self.message_user(
                    request, f"{revision}: {' '.join(error.messages)}", messages.ERROR
                )
            else:
                self.message_user(request, f"Published {revision}.", messages.SUCCESS)

    @admin.action(description="Create editable copies", permissions=["add", "change"])
    def create_draft_copies(
        self, request: HttpRequest, queryset: QuerySet[ReadingRevision]
    ) -> None:
        if not (self.has_add_permission(request) and self.has_change_permission(request)):
            return
        for revision in queryset:
            try:
                draft = copy_published_revision(revision)
            except ValidationError as error:
                self.message_user(
                    request, f"{revision}: {' '.join(error.messages)}", messages.ERROR
                )
            else:
                self.message_user(request, f"Created draft {draft}.", messages.SUCCESS)
