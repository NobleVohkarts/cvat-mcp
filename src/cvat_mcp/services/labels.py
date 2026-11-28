from typing import NamedTuple

from cvat_sdk import Client, models
from pydantic import BaseModel, ConfigDict, Field

from cvat_mcp.errors import InvalidArgument
from cvat_mcp.services.annotation_edits import check_value
from cvat_mcp.services.projects import owned_project
from cvat_mcp.services.task_edits import AttributeSpec, LabelType, attribute_request, check_name
from cvat_mcp.services.tasks import label_ids
from cvat_mcp.services.users import require_own

APPENDABLE = ("select", "radio")  # CVAT lets only these gain values; number ranges never change


class AttributeChange(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(description="the attribute to change")
    new_name: str | None = None
    add_values: list[str] = Field([], description="select/radio only: values appended")
    default_value: str | None = None


class LabelRef(NamedTuple):
    label: models.Label
    task_id: int | None
    project_id: int | None  # set for a project's label (also reached through one of its tasks)


def label_ref(client: Client, label_id: int) -> LabelRef:
    """The label and what owns it: its task, or its project (a task inside a project has the
    project's labels). Skeleton parts are refused: CVAT edits them only through the skeleton."""
    label, _ = client.api_client.labels_api.retrieve(label_id)
    if label.has_parent:
        raise InvalidArgument(
            f"label {label_id} is part of a skeleton; edit or delete the skeleton in the CVAT UI"
        )
    # CVAT leaves out the id that doesn't apply instead of sending null
    ref = LabelRef(label, getattr(label, "task_id", None), getattr(label, "project_id", None))
    if ref.task_id is None and ref.project_id is None:
        raise InvalidArgument(f"label {label_id} belongs to neither a task nor a project")
    return ref


def _resent(attribute, **changes) -> models.AttributeRequest:
    """An existing attribute as CVAT wants it in a label PATCH: whole, by id."""
    fields = {
        "id": attribute.id,
        "name": attribute.name,
        "input_type": attribute.input_type.value,
        "mutable": attribute.mutable,
        "values": attribute.values,
    }
    return models.AttributeRequest(**(fields | changes))


def _patch(client: Client, label, **fields):
    """One label PATCH, by id only (the labels API takes no org context: CVAT finds it from the
    label). The current color goes along unless it changes: CVAT recolors a label without one."""
    request = models.PatchedLabelRequest(**({"color": label.color} | fields))
    updated, _ = client.api_client.labels_api.partial_update(
        label.id, patched_label_request=request
    )
    return updated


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
    if change.new_name is not None and change.new_name.strip() in taken - {change.name}:
        raise InvalidArgument(f"label {label.name!r} already has an attribute {change.new_name!r}")
    kind = current.input_type.value
    if change.add_values and kind not in APPENDABLE:
        raise InvalidArgument(
            f"attribute {change.name!r} is {kind}: only select or radio attributes take more values"
        )
    if had := [v for v in change.add_values if v in current.values]:
        raise InvalidArgument(f"attribute {change.name!r} already has the value {had[0]!r}")
    request = _resent(
        current,
        name=(change.new_name or current.name).strip(),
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
    changes, new_names = change_attributes or [], []
    for change in changes:
        if change.new_name is None and not change.add_values and change.default_value is None:
            raise InvalidArgument(f"nothing to change for attribute {change.name!r}")
        if [c.name for c in changes].count(change.name) > 1:
            # each change is sent as the whole attribute: a second one would undo the first
            raise InvalidArgument(f"attribute {change.name!r} is listed twice in change_attributes")
        check_name(change.new_name, "attribute")
        if change.new_name is not None:
            new_names.append(change.new_name.strip())
        if dup := [v for v in change.add_values if change.add_values.count(v) > 1]:
            raise InvalidArgument(f"value {dup[0]!r} is listed twice in add_values")
    if dup := [n for n in new_names if new_names.count(n) > 1]:
        raise InvalidArgument(f"two attributes can't both be renamed to {dup[0]!r}")

    label, task_id, project_id = label_ref(client, label_id)
    if type_ is not None and str(label.type) == "skeleton":
        raise InvalidArgument(f"label {label.name!r} is a skeleton; its type can't change")
    existing = {a.name for a in label.attributes}
    if clash := sorted(existing & set(added_names)):
        raise InvalidArgument(f"label {label.name!r} already has an attribute {clash[0]!r}")
    taken = existing | set(added_names)
    changed = [_changed_attribute(label, c, taken) for c in change_attributes or []]

    request = {"color": color} if color is not None else {}
    if name is not None:
        request["name"] = name.strip()
    if type_ is not None:
        request["type"] = type_
    if added or changed:
        request["attributes"] = [*added, *changed]
    updated = _patch(client, label, **request)
    shared = None
    if project_id is not None:  # every task of the project has the label
        shared = client.api_client.projects_api.retrieve(project_id)[0].tasks.count
    return UpdatedLabel(
        label_id=updated.id,
        name=updated.name,
        color=updated.color,
        type=str(updated.type),
        attributes=[a.name for a in updated.attributes],
        task_id=task_id,
        project_id=project_id,
        shared_with_tasks=shared,
    )


class LabelDeletion(BaseModel):
    label_id: int
    name: str
    attributes: list[str]  # the attributes deleted; empty: the whole label
    task_id: int | None
    project_id: int | None
    tasks: int  # tasks it reaches: the label's task, or every task of its project
    # objects and tags that use the label (they go, or lose those values); counted for the
    # confirmation form only, not again when the delete runs
    annotations: int | None = None


def _uses(task, label_id: int) -> int:
    """Objects and tags with the label in the task, ground truth included (the task's own
    annotations leave the GT job out, but deleting the label takes its objects too)."""
    # shortcut: downloads every annotation to count them; upgrade if CVAT adds per-label counts.
    downloads = [task.get_annotations()]
    downloads += [j.get_annotations() for j in task.get_jobs() if str(j.type) == "ground_truth"]
    return sum(label_ids(found).count(label_id) for found in downloads)


def _checked_label(client: Client, label_id: int, attributes: list[str] | None, count: bool):
    """The label and what deleting it (or those attributes) would take; refuses unless this
    server's user owns the label's task, or its project and every task in it."""
    if attributes is not None and not attributes:
        raise InvalidArgument(
            "pass at least one attribute, or leave attributes out to delete the label"
        )
    label, task_id, project_id = label_ref(client, label_id)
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
        tasks = [client.tasks.retrieve(task_id)]
        require_own(client, tasks[0], f"task #{task_id}")
    used = None
    if count:
        used = sum(_uses(task, label.id) for task in tasks)
    return label, LabelDeletion(
        label_id=label.id,
        name=label.name,
        attributes=[a for a in names if a in (attributes or [])],
        task_id=task_id,
        project_id=project_id,
        tasks=len(tasks),
        annotations=used,
    )


def check_label_delete(
    client: Client, label_id: int, attributes: list[str] | None
) -> LabelDeletion:
    """What deleting the label (or only those attributes) would take, with the count."""
    return _checked_label(client, label_id, attributes, count=True)[1]


def delete_label(client: Client, label_id: int, attributes: list[str] | None) -> LabelDeletion:
    """Checks the owner rule again (tasks may have changed since the form), not the count."""
    label, deletion = _checked_label(client, label_id, attributes, count=False)
    if not attributes:
        client.api_client.labels_api.destroy(label_id)  # by id only, as in _patch
        return deletion
    _patch(
        client,
        label,
        attributes=[_resent(a, deleted=True) for a in label.attributes if a.name in attributes],
    )
    return deletion
