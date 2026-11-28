from typing import NamedTuple

from cvat_sdk import Client, models
from pydantic import BaseModel, ConfigDict, Field

from cvat_mcp.errors import InvalidArgument
from cvat_mcp.services.annotation_edits import check_value
from cvat_mcp.services.projects import owned_project
from cvat_mcp.services.task_edits import AttributeSpec, LabelType, attribute_request, check_name
from cvat_mcp.services.users import require_own

APPENDABLE = ("select", "radio")  # CVAT lets only these gain values; number ranges never change


class AttributeChange(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(description="the attribute to change")
    new_name: str | None = None
    add_values: list[str] = Field([], description="select/radio only: values appended")
    default_value: str | None = None


class LabelOwner(NamedTuple):
    label: models.Label
    owner: object  # the raw task or project: organization, owner, tasks.count
    task_id: int | None
    project_id: int | None  # set for a project's label (also reached through one of its tasks)


def label_owner(client: Client, label_id: int) -> LabelOwner:
    """The label and what owns it: its task, or its project (a task inside a project has the
    project's labels). Skeleton parts are refused: CVAT edits them only through the skeleton."""
    label, _ = client.api_client.labels_api.retrieve(label_id)
    if label.has_parent:
        raise InvalidArgument(
            f"label {label_id} is part of a skeleton; edit or delete the skeleton in the CVAT UI"
        )
    # CVAT leaves out the id that doesn't apply instead of sending null
    task_id, project_id = getattr(label, "task_id", None), getattr(label, "project_id", None)
    if project_id is not None:
        owner, _ = client.api_client.projects_api.retrieve(project_id)
    else:
        owner, _ = client.api_client.tasks_api.retrieve(task_id)
    return LabelOwner(label, owner, task_id, project_id)


class UpdatedLabel(BaseModel):
    label_id: int
    name: str
    color: str
    type: str
    attributes: list[str]
    task_id: int | None
    project_id: int | None
    shared_with_tasks: int | None  # a project label: every task of the project has it


def _changed_attribute(label, change: AttributeChange, taken: set[str]) -> models.AttributeRequest:
    """The existing attribute, sent whole by id with only what CVAT lets change."""
    by_name = {a.name: a for a in label.attributes}
    current = by_name.get(change.name)
    if current is None:
        raise InvalidArgument(
            f"label {label.name!r} has no attribute {change.name!r}; its attributes: "
            + ", ".join(by_name)
        )
    if change.new_name is not None and change.new_name in taken - {change.name}:
        raise InvalidArgument(f"label {label.name!r} already has an attribute {change.new_name!r}")
    kind = current.input_type.value
    if change.add_values and kind not in APPENDABLE:
        raise InvalidArgument(
            f"attribute {change.name!r} is {kind}: only select or radio attributes take more values"
        )
    request = models.AttributeRequest(
        id=current.id,
        name=change.new_name or current.name,
        input_type=kind,
        mutable=current.mutable,
        values=[*current.values, *change.add_values],
        default_value=current.default_value,
    )
    if change.default_value is not None:
        check_value(request, change.default_value)
        request.default_value = change.default_value
    return request


def update_label(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    client: Client,
    label_id: int,
    name: str | None,
    color: str | None,
    type_: LabelType | None,
    add_attributes: list[AttributeSpec] | None,
    change_attributes: list[AttributeChange] | None,
) -> UpdatedLabel:
    # Argument checks first: they need no requests.
    if (name, color, type_) == (None, None, None) and not add_attributes and not change_attributes:
        raise InvalidArgument(
            "nothing to change: pass name, color, type, add_attributes or change_attributes"
        )
    check_name(name, "label")
    added = [attribute_request(a) for a in add_attributes or []]
    added_names = [a.name for a in added]
    if len(set(added_names)) < len(added_names):
        raise InvalidArgument("an attribute is listed twice in add_attributes")
    for change in change_attributes or []:
        if change.new_name is None and not change.add_values and change.default_value is None:
            raise InvalidArgument(f"nothing to change for attribute {change.name!r}")

    label, owner, task_id, project_id = label_owner(client, label_id)
    if type_ is not None and str(label.type) == "skeleton":
        raise InvalidArgument(f"label {label.name!r} is a skeleton; its type can't change")
    existing = {a.name for a in label.attributes}
    for new in added_names:
        if new in existing:
            raise InvalidArgument(f"label {label.name!r} already has an attribute {new!r}")
    taken = existing | set(added_names)
    changed = [_changed_attribute(label, c, taken) for c in change_attributes or []]

    request = {"color": color or label.color}  # CVAT recolors a label PATCHed without one
    if name is not None:
        request["name"] = name.strip()
    if type_ is not None:
        request["type"] = type_
    if added or changed:
        request["attributes"] = [*added, *changed]
    updated, _ = client.api_client.labels_api.partial_update(
        label_id,
        patched_label_request=models.PatchedLabelRequest(**request),
    )
    return UpdatedLabel(
        label_id=updated.id,
        name=updated.name,
        color=updated.color,
        type=str(updated.type),
        attributes=[a.name for a in updated.attributes],
        task_id=task_id,
        project_id=project_id,
        shared_with_tasks=owner.tasks.count if project_id is not None else None,
    )


class LabelDeletion(BaseModel):
    label_id: int
    name: str
    attributes: list[str]  # the attributes deleted; empty: the whole label
    task_id: int | None
    project_id: int | None
    annotations: int  # objects and tags that use the label (they go, or lose those values)
    tasks: int  # tasks those are in: the label's task, or every task of its project


def _checked_label(client: Client, label_id: int, attributes: list[str] | None):
    if attributes is not None and not attributes:
        raise InvalidArgument(
            "pass at least one attribute, or leave attributes out to delete the label"
        )
    label, owner, task_id, project_id = label_owner(client, label_id)
    names = [a.name for a in label.attributes]
    unknown = [a for a in attributes or [] if a not in names]
    if unknown:
        raise InvalidArgument(
            f"label {label.name!r} has no attribute {unknown[0]!r}; its attributes: "
            + ", ".join(names)
        )
    if project_id is not None:
        _, tasks = owned_project(client, project_id, "a project's labels")
    else:
        task = client.tasks.retrieve(task_id)
        require_own(client, task, f"task #{task_id}")
        tasks = [task]
    # shortcut: downloads every task's annotations to count them; upgrade if CVAT adds
    # per-label counts.
    used = 0
    for task in tasks:
        found = task.get_annotations()
        used += sum(o.label_id == label.id for o in (*found.shapes, *found.tracks, *found.tags))
    return (
        label,
        owner,
        LabelDeletion(
            label_id=label.id,
            name=label.name,
            attributes=[a for a in names if a in (attributes or [])],
            task_id=task_id,
            project_id=project_id,
            annotations=used,
            tasks=len(tasks),
        ),
    )


def check_label_delete(
    client: Client, label_id: int, attributes: list[str] | None
) -> LabelDeletion:
    """What deleting the label (or only those attributes) would take; refuses unless this
    server's user owns the label's task, or its project and every task in it."""
    return _checked_label(client, label_id, attributes)[2]


def delete_label(client: Client, label_id: int, attributes: list[str] | None) -> LabelDeletion:
    label, _, deletion = _checked_label(client, label_id, attributes)
    labels_api = client.api_client.labels_api  # by id only: CVAT finds the org from the label
    if not attributes:
        labels_api.destroy(label_id)
        return deletion
    gone = [
        models.AttributeRequest(
            id=a.id,
            name=a.name,
            input_type=a.input_type.value,
            mutable=a.mutable,
            values=a.values,
            deleted=True,
        )
        for a in label.attributes
        if a.name in attributes
    ]
    labels_api.partial_update(
        label_id,
        # CVAT recolors a label PATCHed without its color
        patched_label_request=models.PatchedLabelRequest(color=label.color, attributes=gone),
    )
    return deletion
