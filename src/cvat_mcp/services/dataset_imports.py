import time

from cvat_sdk import Client, models
from cvat_sdk.api_client.exceptions import ApiException
from pydantic import BaseModel

from cvat_mcp.errors import InvalidArgument, explain, is_refusal
from cvat_mcp.services.cloud_storages import (
    check_storage,
    keys_hint,
    object_key,
    start_cloud_import,
)
from cvat_mcp.services.exports import check_format
from cvat_mcp.services.projects import project_url
from cvat_mcp.services.task_edits import check_name, remove_quietly


class ImportedTask(BaseModel):
    id: int
    name: str
    frame_count: int | None


class ImportedDataset(BaseModel):
    project_id: int
    name: str
    created: bool  # this call made the project for the dataset
    # the tasks the import added, one per dataset subset: the project's tasks that weren't there
    # before it (a task someone else adds meanwhile would show here too)
    tasks: list[ImportedTask]
    labels: list[str]
    format: str
    cloud_storage_id: int
    cloud_path: str
    seconds: float
    url: str


def _dataset_key(cloud_path: str) -> str:
    key = object_key(cloud_path, "object (the dataset's .zip with the images)")
    if not key.lower().endswith(".zip"):
        raise InvalidArgument(
            "cloud_path must name the dataset's .zip with the images (e.g. datasets/street.zip); "
            "CVAT can't make tasks from an annotation file alone"
        )
    return key


def _target(
    client: Client,
    cloud_storage_id: int,
    key: str,
    format_name: str,
    project_id: int | None,
    name: str | None,
):
    """The project to import into, and whether this call created it. Every check runs before
    a project is created, so a refused call leaves nothing behind."""
    project = client.projects.retrieve(project_id) if project_id is not None else None
    if project is not None:
        org, what, dimension = project.organization, f"project {project_id}", project.dimension
    else:  # a new project goes to the personal workspace, like every project this server makes
        org, what, dimension = None, "a new project", None
    check_storage(client, cloud_storage_id, key, org, what=what)
    check_format(client, format_name, dimension, "import")
    if project is not None:
        return project, False
    # no labels: CVAT takes them from the dataset
    return client.projects.create(models.ProjectWriteRequest(name=name.strip())), True


def _failure(exc: Exception, project_id: int, format_name: str, storage_id: int) -> str:
    """What to tell the model about a refused or concurrent import."""
    if isinstance(exc, ApiException) and exc.status == 409:  # CVAT: one import per project
        return (
            f"another dataset import into project {project_id} is still running, most likely an "
            "earlier call whose answer the client stopped waiting for; don't import again, that "
            "would add its tasks twice: wait, then check the project with get_project"
        )
    message = explain(exc).rstrip()
    if "does not have label" in message:
        hint = (
            "add the missing labels with update_project add_labels, or import into a new "
            "project (name)"
        )
    else:
        hint = f"check that cloud_path is a {format_name} dataset zip with the images"
        hint += keys_hint(storage_id)
    return f"{message}; {hint}"


def _fail(exc: Exception, project, created: bool, format_name: str, storage_id: int):
    """Raise for an import that won't fill the project, after removing the project this call
    made; the removal is told either way (as the message, or as a note on an unexpected error)."""
    removed = ""
    if created:
        gone = remove_quietly(project, "project")
        removed = f"; project #{project.id} that this call created " + (
            "was removed again" if gone else "could not be removed: delete it with delete_project"
        )
    conflict = isinstance(exc, ApiException) and exc.status == 409
    if not (conflict or is_refusal(exc)):
        if removed:
            exc.add_note(removed.lstrip("; "))
        raise exc
    message = _failure(exc, project.id, format_name, storage_id)
    raise InvalidArgument(message + removed) from exc


def import_dataset(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    client: Client,
    base_url: str,
    cloud_storage_id: int,
    cloud_path: str,
    format_name: str,
    project_id: int | None,
    name: str | None,
) -> ImportedDataset:
    """A dataset zip (with images) from a bucket into a project: CVAT adds one task per subset."""
    if (project_id is None) == (name is None):
        raise InvalidArgument(
            "pass exactly one of project_id (import into it) or name (a new project for it)"
        )
    check_name(name, "project")
    key = _dataset_key(cloud_path)
    project, created = _target(client, cloud_storage_id, key, format_name, project_id, name)

    before = set() if created else {t.id for t in project.get_tasks()}
    started = time.monotonic()
    try:
        # the raw endpoint: the SDK's import_dataset only uploads local files
        rq_id = start_cloud_import(
            client.api_client.projects_api.create_dataset,
            project.id,
            key,
            cloud_storage_id,
            format=format_name,
        )
    except Exception as exc:  # nothing started: a project this call made is no use to anyone
        _fail(exc, project, created, format_name, cloud_storage_id)
    try:
        client.wait_for_completion(rq_id, status_check_period=1)
    except Exception as exc:
        if is_refusal(exc):  # CVAT's import failed: nothing more will come into the project
            _fail(exc, project, created, format_name, cloud_storage_id)
        # only the waiting broke off (network, a 5xx, a timeout): keep the project
        exc.add_note(
            f"the import into project #{project.id} may still be running in CVAT: check the "
            "project with get_project before importing again"
        )
        raise
    return ImportedDataset(
        project_id=project.id,
        name=project.name,
        created=created,
        tasks=[
            ImportedTask(id=t.id, name=t.name, frame_count=t.size)
            for t in project.get_tasks()
            if t.id not in before
        ],
        labels=[l.name for l in project.get_labels()],
        format=format_name,
        cloud_storage_id=cloud_storage_id,
        cloud_path=key,
        seconds=round(time.monotonic() - started, 1),
        url=project_url(base_url, project.id),
    )
