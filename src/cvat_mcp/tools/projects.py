from typing import Annotated

from mcp.server.mcpserver import Context
from mcp.server.mcpserver.resolve import Resolve

from cvat_mcp.confirm import YES, Answer, ask_after_check, count, require_yes
from cvat_mcp.server import get_client, settings, tool
from cvat_mcp.services import dataset_imports, projects
from cvat_mcp.services.annotation_imports import DEFAULT_FORMAT
from cvat_mcp.services.dataset_imports import ImportedDataset
from cvat_mcp.services.projects import ProjectContents, ProjectDetails, ProjectList, SavedProject
from cvat_mcp.services.task_edits import LabelSpec


@tool()
def list_projects(ctx: Context, search: str | None = None, limit: int = 20) -> ProjectList:
    """Use to find projects: returns up to `limit` projects (newest first, max 100) with owner,
    assignee, status and task count, plus `total`, the number of all matching projects. `search`
    matches project names, owners and assignees. A user who isn't a CVAT admin sees only the
    personal workspace's projects here; an organization's project is still reachable by id with
    get_project. Use get_project for one project's labels and tasks."""
    return projects.list_projects(get_client(ctx), settings.url, search, limit)


@tool()
def get_project(ctx: Context, project_id: int) -> ProjectDetails:
    """Use to understand one project: its labels (ids, types, attributes, colors; every task of
    the project uses them; update_label and delete_label take the ids) and its newest 50 tasks,
    with task_count for all of them. Use list_tasks(project_id=...) for more of its tasks."""
    return projects.get_project(get_client(ctx), settings.url, project_id)


@tool(write=True)
def create_project(
    ctx: Context,
    name: str,
    labels: list[LabelSpec] | None = None,
    assignee: str | None = None,
) -> SavedProject:
    """Use to create a project in the personal workspace, only when the user asks. Labels are
    given inline (same shape as create_task) or left out: a project without labels can take them
    from a dataset import later. assignee is a CVAT username. Tasks join it through
    create_task(project_id=...) or update_task(project_id=...) and then use its labels. Returns
    the project id, its labels and a CVAT UI link."""
    return projects.create_project(get_client(ctx), settings.url, name, labels, assignee)


@tool(write=True)
def update_project(
    ctx: Context,
    project_id: int,
    name: str | None = None,
    assignee: str | None = None,
    add_labels: list[LabelSpec] | None = None,
) -> SavedProject:
    """Use to rename a project, assign it (a CVAT username; "" unassigns) or add labels to it,
    only when the user asks. Give only what changes. Added labels apply to every task of the
    project; labels are never removed here (removing a label deletes its annotations)."""
    return projects.update_project(
        get_client(ctx), settings.url, project_id, name, assignee, add_labels
    )


async def _confirm_delete_project(ctx: Context, project_id: int):
    return await ask_after_check(
        ctx,
        "delete_project",
        {"project_id": project_id},
        lambda: projects.check_project_delete(get_client(ctx), project_id),
        lambda found: f"Delete project #{project_id} {found.name!r} with its "
        f"{count(found.task_count, 'task')} ({count(found.frame_count, 'frame')}) and all their "
        "annotations? This can't be undone.",
    )


@tool(write=True, destructive_hint=True, idempotent_hint=True)
def delete_project(
    ctx: Context,
    project_id: int,
    confirmation: Annotated[Answer, Resolve(_confirm_delete_project)] = YES,
) -> ProjectContents:
    """Use to delete a project, only when the user explicitly asks: removes it with all its
    tasks, jobs, annotations and issues, which can't be undone. Only a project owned by this
    server's CVAT account whose tasks are all its own can be deleted; others are refused and must
    be handled in the CVAT UI. Returns how many tasks and frames went with it."""
    require_yes(confirmation, f"project {project_id} was not deleted")
    return projects.delete_project(get_client(ctx), project_id)


# open world: CVAT reads the zip from the bucket
@tool(write=True, open_world_hint=True)
def import_dataset(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    ctx: Context,
    cloud_storage_id: int,
    cloud_path: str,
    format: str = DEFAULT_FORMAT,  # pylint: disable=redefined-builtin  # CVAT's name for it
    project_id: int | None = None,
    name: str | None = None,
) -> ImportedDataset:
    """Use to load a dataset into a project, only when the user asks: a dataset zip that holds
    the images (cloud_path: the object key of one .zip in a CVAT cloud storage, from
    list_cloud_storages) in any CVAT import format (default COCO 1.0). Pass project_id to import
    into that project, or name to create a new personal-workspace project for it, which takes the
    dataset's labels. Each subset of the dataset becomes a new task; it only adds tasks, so
    importing the same zip twice adds them twice. A project with labels refuses dataset labels it
    lacks. The storage must be in the same workspace as the project. Waits for CVAT, which can
    take minutes for big datasets: wait for the answer instead of calling again. Returns the new
    tasks and the project's labels."""
    return dataset_imports.import_dataset(
        get_client(ctx), settings.url, cloud_storage_id, cloud_path, format, project_id, name
    )
