from mcp.server.mcpserver import Context

from cvat_mcp.server import get_client, settings, tool
from cvat_mcp.services import projects
from cvat_mcp.services.projects import ProjectDetails, ProjectList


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
