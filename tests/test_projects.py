from unittest.mock import Mock

from fakes import LABELS, Obj

from cvat_mcp.services.projects import ProjectList, ProjectSummary, get_project, list_projects

URL = "http://cvat"


def _project(project_id=4, name="Street", owner="me", assignee=None, organization=None, **kw):
    return Obj(
        id=project_id,
        name=name,
        owner=Obj(id=1, username=owner) if owner else None,
        assignee=Obj(username=assignee) if assignee else None,
        status="annotation",
        tasks=Obj(count=kw.pop("task_count", 3)),
        dimension="2d",
        organization=organization,
        **kw,
    )


def _task(task_id, owner="me", size=3):
    return Obj(
        id=task_id,
        name=f"t{task_id}",
        project_id=4,
        size=size,
        status="annotation",
        owner=Obj(id=1 if owner == "me" else task_id, username=owner) if owner else None,
        jobs=Obj(count=1, completed=0, validation=0),
    )


def _client(projects=(), project=None, tasks=(), total=None):
    listed = Mock(return_value=(Obj(count=total or len(projects), results=list(projects)), None))
    tasks_listed = Mock(return_value=(Obj(count=len(tasks), results=list(tasks)), None))
    project = project or _project()
    return Obj(
        api_client=Obj(
            projects_api=Obj(list=listed, retrieve=Mock(return_value=(project, None))),
            tasks_api=Obj(list=tasks_listed),
        ),
        projects=Obj(retrieve=lambda _id: Obj(id=project.id, get_labels=lambda: list(LABELS))),
    )


def test_list_projects_summaries():
    client = _client([_project(), _project(5, "Old", owner=None, assignee="anna")], total=7)
    assert list_projects(client, URL, None, 20) == ProjectList(
        total=7,
        projects=[
            ProjectSummary(
                id=4,
                name="Street",
                owner="me",
                assignee=None,
                status="annotation",
                task_count=3,
                url="http://cvat/projects/4",
            ),
            ProjectSummary(
                id=5,
                name="Old",
                owner=None,
                assignee="anna",
                status="annotation",
                task_count=3,
                url="http://cvat/projects/5",
            ),
        ],
    )


def test_list_projects_sends_only_given_filters():
    client = _client()
    listed = client.api_client.projects_api.list
    list_projects(client, URL, None, 20)
    assert listed.call_args.kwargs == {"page_size": 20, "sort": "-id"}
    list_projects(client, URL, "street", 500)
    assert listed.call_args.kwargs == {"page_size": 100, "sort": "-id", "search": "street"}


def test_get_project_details():
    client = _client(tasks=[_task(11), _task(12)])
    details = get_project(client, URL, 4)
    assert (details.id, details.name, details.dimension, details.task_count) == (
        4,
        "Street",
        "2d",
        3,
    )
    assert details.url == "http://cvat/projects/4"
    assert [(l.name, l.color) for l in details.labels] == [("car", "#ff0000"), ("person", "#00ff00")]
    assert [t.id for t in details.tasks] == [11, 12]
    assert details.tasks[0].frame_count == 3


def test_get_project_lists_tasks_in_its_org():
    client = _client(project=_project(organization=9))
    get_project(client, URL, 4)
    assert client.api_client.tasks_api.list.call_args.kwargs == {
        "project_id": 4,
        "page_size": 50,
        "sort": "-id",
        "org_id": 9,
    }
    client = _client(project=_project(organization=None))
    get_project(client, URL, 4)
    assert "org_id" not in client.api_client.tasks_api.list.call_args.kwargs
