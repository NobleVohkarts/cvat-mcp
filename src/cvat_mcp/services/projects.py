from cvat_sdk import Client
from pydantic import BaseModel

from cvat_mcp.services.tasks import LabelInfo, TaskSummary, clamp_limit, label_infos, task_summary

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
