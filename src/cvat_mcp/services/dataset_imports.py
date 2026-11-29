import json
import logging
import time

from cvat_sdk import Client, models
from cvat_sdk.api_client.exceptions import ApiException
from pydantic import BaseModel

from cvat_mcp.errors import InvalidArgument, explain, is_refusal
from cvat_mcp.services.annotation_imports import object_key
from cvat_mcp.services.cloud_storages import check_storage, keys_hint
from cvat_mcp.services.exports import check_format
from cvat_mcp.services.projects import project_url
from cvat_mcp.services.task_edits import check_name

logger = logging.getLogger("cvat_mcp")


class ImportedTask(BaseModel):
    id: int
    name: str
    frame_count: int | None


class ImportedDataset(BaseModel):
    project_id: int
    name: str
    created: bool  # this call made the project for the dataset
    tasks: list[ImportedTask]  # the tasks the import added, one per dataset subset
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


def _target(client: Client, cloud_storage_id: int, key: str, format_name: str, project_id, name):
    """The project to import into, and whether this call created it. Every check runs before
    a project is created, so a refused call leaves nothing behind."""
    if project_id is not None:
        project = client.projects.retrieve(project_id)
        check_storage(
            client, cloud_storage_id, key, project.organization, what=f"project {project_id}"
        )
        dimension = None if project.dimension is None else str(project.dimension)
        check_format(client, format_name, dimension, "import")
        return project, False
    # a new project goes to the personal workspace, like every project this server creates
    check_storage(client, cloud_storage_id, key, None, what="a new project")
    check_format(client, format_name, None, "import")
    # no labels: CVAT takes them from the dataset
    return client.projects.create(models.ProjectWriteRequest(name=name.strip())), True


def _removed(project) -> str:
    try:
        project.remove()
    except Exception:  # pylint: disable=broad-exception-caught
        logger.exception("could not remove project %s after its import failed", project.id)
        return (
            f"; project #{project.id} that this call created could not be removed: delete it "
            "with delete_project"
        )
    return f"; project #{project.id} that this call created was removed again"


def _failed(exc: Exception, project, created: bool, format_name: str, storage_id: int):
    """The InvalidArgument for a failed import, after removing a project this call created;
    None for an unexpected error (the caller re-raises it)."""
    removed = _removed(project) if created else ""
    if isinstance(exc, ApiException) and exc.status == 409:  # CVAT: one import per project
        return InvalidArgument(
            f"another dataset import into project {project.id} is still running, most likely an "
            "earlier call whose answer the client stopped waiting for; don't import again, that "
            "would add its tasks twice: wait, then check the project with get_project" + removed
        )
    if not is_refusal(exc):
        return None
    message = explain(exc).rstrip()
    if "does not have label" in message:
        hint = (
            "add the missing labels with update_project add_labels, or import into a new "
            "project (name)"
        )
    else:
        hint = f"check that cloud_path is a {format_name} dataset zip with the images"
        hint += keys_hint(storage_id)
    return InvalidArgument(f"{message}; {hint}{removed}")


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

    before = {t.id for t in project.get_tasks()}
    started = time.monotonic()
    try:
        # CVAT reads the zip through the storage (the SDK's import_dataset uploads local files)
        _, response = client.api_client.projects_api.create_dataset(
            project.id,
            format=format_name,
            location="cloud_storage",
            cloud_storage_id=cloud_storage_id,
            filename=key,
            _parse_response=False,
        )
        client.wait_for_completion(json.loads(response.data)["rq_id"], status_check_period=1)
    except Exception as exc:
        failure = _failed(exc, project, created, format_name, cloud_storage_id)
        if failure is None:
            raise
        raise failure from exc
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
