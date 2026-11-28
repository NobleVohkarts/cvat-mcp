from cvat_sdk import Client, models
from pydantic import BaseModel

from cvat_mcp.errors import InvalidArgument
from cvat_mcp.services.task_edits import LabelSpec, label_requests
from cvat_mcp.services.tasks import LabelInfo, TaskSummary, clamp_limit, label_infos, task_summary
from cvat_mcp.services.users import is_own, require_own, user_id

PROJECT_TASKS = 50  # tasks get_project lists; task_count tells how many there are


def project_url(base_url: str, project_id: int) -> str:
    return f"{base_url.rstrip('/')}/projects/{project_id}"


def _org(project) -> dict:
    """The project's org context: without it a user who isn't a superuser lists no org tasks."""
    return {"org_id": project.organization} if project.organization is not None else {}


class ProjectSummary(BaseModel):
    id: int
    name: str
    owner: str | None
    assignee: str | None
    status: str
    task_count: int
    url: str


class ProjectList(BaseModel):
    total: int
    projects: list[ProjectSummary]


class ProjectDetails(ProjectSummary):
    dimension: str | None
    labels: list[LabelInfo]
    tasks: list[TaskSummary]  # the newest PROJECT_TASKS


def _summary(project, base_url: str) -> dict:
    return {
        "id": project.id,
        "name": project.name,
        "owner": project.owner.username if project.owner else None,
        "assignee": project.assignee.username if project.assignee else None,
        "status": str(project.status),
        "task_count": project.tasks.count,
        "url": project_url(base_url, project.id),
    }


def list_projects(client: Client, base_url: str, search: str | None, limit: int) -> ProjectList:
    filters = {"search": search} if search is not None else {}
    page, _ = client.api_client.projects_api.list(
        page_size=clamp_limit(limit), sort="-id", **filters
    )
    return ProjectList(
        total=page.count, projects=[ProjectSummary(**_summary(p, base_url)) for p in page.results]
    )


def get_project(client: Client, base_url: str, project_id: int) -> ProjectDetails:
    project, _ = client.api_client.projects_api.retrieve(project_id)
    labels = client.projects.retrieve(project_id).get_labels()
    page, _ = client.api_client.tasks_api.list(
        project_id=project_id, page_size=PROJECT_TASKS, sort="-id", **_org(project)
    )
    return ProjectDetails(
        **_summary(project, base_url),
        dimension=project.dimension,
        labels=label_infos(labels),
        tasks=[task_summary(t) for t in page.results],
    )


class SavedProject(BaseModel):
    project_id: int
    name: str
    assignee: str | None
    labels: list[str]  # what CVAT kept
    url: str


def _saved(project, base_url: str) -> SavedProject:
    return SavedProject(
        project_id=project.id,
        name=project.name,
        assignee=project.assignee.username if project.assignee else None,
        labels=[l.name for l in project.get_labels()],
        url=project_url(base_url, project.id),
    )


def _check_name(name: str | None) -> None:
    if name is not None and not name.strip():
        raise InvalidArgument("the project name must not be empty")


def create_project(
    client: Client,
    base_url: str,
    name: str,
    labels: list[LabelSpec] | None,
    assignee: str | None,
) -> SavedProject:
    """A project in the personal workspace (no org context), with or without labels."""
    _check_name(name)
    spec: dict = {"name": name}
    if labels is not None:
        spec["labels"] = label_requests(labels)  # checks that need no requests first
    if assignee is not None:
        spec["assignee_id"] = user_id(client, assignee)
    return _saved(client.projects.create(models.ProjectWriteRequest(**spec)), base_url)


def update_project(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    client: Client,
    base_url: str,
    project_id: int,
    name: str | None,
    assignee: str | None,
    add_labels: list[LabelSpec] | None,
) -> SavedProject:
    if name is None and assignee is None and not add_labels:
        raise InvalidArgument("nothing to change: pass name, assignee or add_labels")
    _check_name(name)
    changes: dict = {"name": name} if name is not None else {}
    if add_labels:
        # Labels are only added: removing one deletes its annotations in every task.
        changes["labels"] = label_requests(add_labels)  # checks that need no requests first
    project = client.projects.retrieve(project_id)
    if add_labels:
        label_requests(add_labels, [l.name for l in project.get_labels()])  # names new here
    if assignee is not None:
        changes["assignee_id"] = user_id(client, assignee)
    project.update(models.PatchedProjectWriteRequest(**changes))
    return _saved(project, base_url)


class ProjectContents(BaseModel):
    project_id: int
    name: str
    task_count: int
    frame_count: int


NAMED_FOREIGN = 5  # foreign tasks a delete refusal names; the rest are counted


def _all_tasks(client: Client, project) -> list:
    tasks, page = [], 1
    while True:
        listed, _ = client.api_client.tasks_api.list(
            project_id=project.id, page=page, page_size=100, **_org(project)
        )
        tasks += listed.results
        if not listed.next:
            return tasks
        page += 1


def check_project_delete(client: Client, project_id: int) -> ProjectContents:
    """What deleting the project would remove; refuses unless this server's user owns the
    project and every task in it (CVAT deletes the tasks with the project, whoever owns them)."""
    project, _ = client.api_client.projects_api.retrieve(project_id)
    me = require_own(client, project, f"project #{project_id}")
    tasks = _all_tasks(client, project)
    foreign = [t for t in tasks if not is_own(t, me.id)]
    if foreign:
        named = ", ".join(
            f"task #{t.id} ({t.owner.username if t.owner else 'a deleted user'})"
            for t in foreign[:NAMED_FOREIGN]
        )
        if len(foreign) > NAMED_FOREIGN:
            named += f" and {len(foreign) - NAMED_FOREIGN} more"
        raise InvalidArgument(
            f"project #{project_id} has tasks owned by others: {named}; only a project whose "
            "tasks are all this server's user's can be deleted here, the rest in the CVAT UI"
        )
    return ProjectContents(
        project_id=project_id,
        name=project.name,
        task_count=len(tasks),
        frame_count=sum(t.size or 0 for t in tasks),
    )


def delete_project(client: Client, project_id: int) -> ProjectContents:
    """Delete a project with all its tasks, only if this server's user owns all of it."""
    contents = check_project_delete(client, project_id)
    client.projects.retrieve(project_id).remove()
    return contents
