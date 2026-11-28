from typing import Annotated

import anyio
from mcp.server.mcpserver import Context
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.mcpserver.resolve import Resolve

from cvat_mcp.confirm import YES, Answer, ask, asks, require_yes
from cvat_mcp.errors import explain
from cvat_mcp.server import get_client, settings, tool
from cvat_mcp.services import projects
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
    the project uses them) and its newest 50 tasks, with task_count for all of them. Use
    list_tasks(project_id=...) for more of its tasks."""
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
    arguments = {"project_id": project_id}
    if not asks(ctx, "delete_project", arguments):
        return YES.data  # no form: skip the CVAT requests for its text
    try:
        contents = await anyio.to_thread.run_sync(
            projects.check_project_delete, get_client(ctx), project_id
        )
    except Exception as exc:
        # Stop here, explained (resolvers run outside tool_errors): a plain yes would let the
        # body delete unasked if its own check passes later (a foreign task moved out meanwhile).
        message = explain(exc)
        if message is None:
            raise
        raise ToolError(message) from exc
    return ask(
        ctx,
        "delete_project",
        arguments,
        f"Delete project #{project_id} {contents.name!r} with its "
        f"{_count(contents.task_count, 'task')} ({_count(contents.frame_count, 'frame')}) and "
        "all their annotations? This can't be undone.",
    )


def _count(n: int, noun: str) -> str:
    return f"{n} {noun}" if n == 1 else f"{n} {noun}s"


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
