from typing import Annotated

from mcp.server.mcpserver import Context
from mcp.server.mcpserver.resolve import Resolve
from pydantic import Field

from cvat_mcp.confirm import YES, Answer, ask_after_check, count, require_yes
from cvat_mcp.server import get_client, tool
from cvat_mcp.services import labels
from cvat_mcp.services.labels import AttributeChange, LabelDeletion, UpdatedLabel
from cvat_mcp.services.task_edits import COLOR, AttributeSpec, LabelType


@tool(write=True)
def update_label(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    ctx: Context,
    label_id: int,
    name: str | None = None,
    color: Annotated[str | None, Field(pattern=COLOR, description="#rrggbb")] = None,
    type: LabelType | None = None,  # pylint: disable=redefined-builtin  # CVAT's name for it
    add_attributes: list[AttributeSpec] | None = None,
    change_attributes: list[AttributeChange] | None = None,
) -> UpdatedLabel:
    """Use to rename a label, change its color or type, add attributes or change existing ones
    (rename, append values to a select/radio attribute, set the default value), only when the
    user asks. label_id comes from get_task_overview or get_project. A project's label (also
    when reached through one of its tasks) changes for every task of the project
    (shared_with_tasks says how many). An attribute's type, its "mutable" flag and number ranges
    can't change; parts of a skeleton are edited in the CVAT UI. Give only what changes."""
    return labels.update_label(
        get_client(ctx), label_id, name, color, type, add_attributes, change_attributes
    )


def _question(found: LabelDeletion) -> str:
    where = f"project #{found.project_id}" if found.project_id else f"task #{found.task_id}"
    used = count(found.annotations, "annotation")
    if found.project_id:
        used += f" in {count(found.tasks, 'task')}"
    if found.attributes:
        names = ", ".join(repr(a) for a in found.attributes)
        one = len(found.attributes) == 1
        return (
            f"Delete {'attribute' if one else 'attributes'} {names} of label {found.name!r} of "
            f"{where} ({'its' if one else 'their'} values on {used})? This can't be undone."
        )
    return f"Delete label {found.name!r} of {where} with its {used}? This can't be undone."


async def _confirm_delete_label(ctx: Context, label_id: int, attributes: list[str] | None = None):
    return await ask_after_check(
        ctx,
        "delete_label",
        {"label_id": label_id},
        lambda: labels.check_label_delete(get_client(ctx), label_id, attributes),
        _question,
    )


@tool(write=True, destructive_hint=True, idempotent_hint=True)
def delete_label(
    ctx: Context,
    label_id: int,
    attributes: list[str] | None = None,
    confirmation: Annotated[Answer, Resolve(_confirm_delete_label)] = YES,
) -> LabelDeletion:
    """Use to delete a label with every object and tag that uses it (for a project's label: in
    every task of the project), or with `attributes` only those attributes and their values,
    only when the user explicitly asks; it can't be undone. Only labels of a task owned by this
    server's CVAT account, or of a project owned by it whose tasks are all its own, can be
    deleted; others are refused and must be handled in the CVAT UI. The confirmation form says
    how many objects and tags use the label; the result names the label, its task or project and
    the tasks it reached."""
    require_yes(confirmation, f"label {label_id} was not deleted")
    return labels.delete_label(get_client(ctx), label_id, attributes)
