import re
from unittest.mock import Mock

import pytest
from cvat_sdk.api_client.exceptions import ApiException
from fakes import LABELS, Obj
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.mcpserver.resolve import Elicit
from mcp_types import ClientCapabilities, ElicitationCapability, FormElicitationCapability

from cvat_mcp.confirm import YES
from cvat_mcp.errors import InvalidArgument, explain
from cvat_mcp.services.projects import (
    ProjectContents,
    ProjectList,
    ProjectSummary,
    SavedProject,
    create_project,
    delete_project,
    get_project,
    list_projects,
    update_project,
)
from cvat_mcp.services.task_edits import LabelSpec
from cvat_mcp.tools import projects as tools

URL = "http://cvat"


def _project(project_id=4, name="Street", owner="me", assignee=None, organization=None, tasks=()):
    """A project as the list endpoint and the SDK proxy show it (the proxy pages its tasks)."""
    return Obj(
        id=project_id,
        name=name,
        owner=Obj(id=1, username=owner) if owner else None,
        assignee=Obj(username=assignee) if assignee else None,
        status="annotation",
        tasks=Obj(count=3),
        dimension="2d",
        organization=organization,
        get_labels=lambda: list(LABELS),
        get_tasks=lambda: list(tasks),
        remove=Mock(),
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
        api_client=Obj(projects_api=Obj(list=listed), tasks_api=Obj(list=tasks_listed)),
        projects=Obj(retrieve=Mock(return_value=project)),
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
    assert [(l.name, l.color) for l in details.labels] == [
        ("car", "#ff0000"),
        ("person", "#00ff00"),
    ]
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


def _write_client(users=(), labels=None):
    labels = list(LABELS) if labels is None else labels
    project = Obj(id=4, name="Street", assignee=None, get_labels=lambda: labels)

    def created(request):
        project.name = request.name
        if "labels" in request:
            labels[:] = [Obj(name=l.name) for l in request.labels]
        return project

    def updated(request):
        project.name = request.get("name", project.name)

    project.update = Mock(side_effect=updated)
    client = Obj(
        projects=Obj(create=Mock(side_effect=created), retrieve=Mock(return_value=project)),
        users=Obj(list=Mock(return_value=list(users))),
    )
    return client, project


def _update(client, **kw):
    args = {"name": None, "assignee": None, "add_labels": None} | kw
    return update_project(client, URL, 4, **args)


def test_create_project_sends_name_labels_assignee():
    client, project = _write_client(users=[Obj(id=7, username="anna")], labels=[])
    project.assignee = Obj(username="anna")
    saved = create_project(client, URL, "Street", [LabelSpec(name="car")], "anna")
    (request,), _ = client.projects.create.call_args
    assert request.name == "Street"
    assert [l.name for l in request.labels] == ["car"]
    assert request.assignee_id == 7
    assert saved == SavedProject(
        project_id=4,
        name="Street",
        assignee="anna",
        labels=["car"],
        url="http://cvat/projects/4",
    )


def test_create_project_without_labels():
    client, _ = _write_client(labels=[])
    create_project(client, URL, "Street", None, None)
    (request,), _ = client.projects.create.call_args
    assert "labels" not in request
    assert "assignee_id" not in request


@pytest.mark.parametrize("name, labels", [("  ", None), ("Street", [])])
def test_create_project_argument_errors_need_no_requests(name, labels):
    client, _ = _write_client()
    with pytest.raises(InvalidArgument):
        create_project(client, URL, name, labels, None)
    client.projects.create.assert_not_called()


def test_update_project_changes_only_given_fields():
    client, project = _write_client()
    _update(client, name="New")
    (request,), _ = project.update.call_args
    assert request.to_dict() == {"name": "New"}
    _update(client, assignee="")
    (request,), _ = project.update.call_args
    assert request.to_dict() == {"assignee_id": None}
    client.users.list.assert_not_called()


def test_update_project_nothing_to_change():
    client, _ = _write_client()
    with pytest.raises(InvalidArgument, match="nothing to change"):
        _update(client)
    client.projects.retrieve.assert_not_called()


def test_update_project_refuses_existing_label_name():
    client, project = _write_client()
    with pytest.raises(InvalidArgument, match="already exists"):
        _update(client, add_labels=[LabelSpec(name="car")])
    project.update.assert_not_called()


def test_update_project_adds_labels():
    client, project = _write_client()
    saved = _update(client, add_labels=[LabelSpec(name="bus")])
    (request,), _ = project.update.call_args
    assert [l["name"] for l in request.to_dict()["labels"]] == ["bus"]
    assert saved.labels == ["car", "person"]  # what CVAT kept: the fake keeps its own labels


def _delete_client(project=None, tasks=()):
    project = project or _project(tasks=tasks)
    client = Obj(
        projects=Obj(retrieve=Mock(return_value=project)),
        users=Obj(retrieve_current_user=Mock(return_value=Obj(id=1, username="me"))),
    )
    return client, project


def test_delete_project_removes_own_project():
    client, project = _delete_client(tasks=[_task(11, size=3), _task(12, size=5)])
    assert delete_project(client, 4) == ProjectContents(
        project_id=4, name="Street", task_count=2, frame_count=8
    )
    project.remove.assert_called_once()
    client.projects.retrieve.assert_called_once()  # one fetch for the check and the delete
    client.users.retrieve_current_user.assert_called_once()


@pytest.mark.parametrize("owner, match", [("anna", "belongs to anna"), (None, "a deleted user")])
def test_delete_project_refuses_foreign_project(owner, match):
    project = _project(owner=owner)
    if owner:
        project.owner = Obj(id=2, username=owner)
    client, _ = _delete_client(project)
    with pytest.raises(InvalidArgument, match=match):
        delete_project(client, 4)
    project.remove.assert_not_called()


def test_delete_project_refuses_foreign_tasks():
    client, project = _delete_client(tasks=[_task(10), _task(11, "anna"), _task(12, "bob")])
    with pytest.raises(
        InvalidArgument, match=r"task #11 \(anna\), task #12 \(bob\); a project can be deleted here"
    ):
        delete_project(client, 4)
    project.remove.assert_not_called()


def test_delete_project_names_five_foreign_tasks_and_counts_the_rest():
    tasks = [_task(20 + i, f"u{i}") for i in range(7)] + [_task(30, None)]
    client, _ = _delete_client(tasks=tasks)
    with pytest.raises(InvalidArgument, match=r"task #24 \(u4\) and 3 more;") as raised:
        delete_project(client, 4)
    assert "#25" not in str(raised.value)


FORM_CTX = Obj(
    client_capabilities=ClientCapabilities(
        elicitation=ElicitationCapability(form=FormElicitationCapability())
    ),
    input_responses=None,
    request_state=None,
)


@pytest.mark.anyio
async def test_confirm_delete_project_asks_with_counts(monkeypatch):
    client, _ = _delete_client(tasks=[_task(11, size=3), _task(12, size=5)])
    monkeypatch.setattr(tools, "get_client", lambda _ctx: client)
    question = await tools._confirm_delete_project(FORM_CTX, 4)
    assert isinstance(question, Elicit)
    assert question.message == (
        "Delete project #4 'Street' with its 2 tasks (8 frames) and all their annotations? "
        "This can't be undone."
    )


@pytest.mark.anyio
async def test_confirm_delete_project_refusal_stops_the_call(monkeypatch):
    # a plain yes here would let the body delete unasked if the foreign task left meanwhile
    client, project = _delete_client(tasks=[_task(11, "anna")])
    monkeypatch.setattr(tools, "get_client", lambda _ctx: client)
    with pytest.raises(ToolError, match=r"task #11 \(anna\)"):
        await tools._confirm_delete_project(FORM_CTX, 4)
    project.remove.assert_not_called()


@pytest.mark.anyio
async def test_confirm_delete_project_explains_cvat_errors(monkeypatch):
    client = Obj(projects=Obj(retrieve=Mock(side_effect=ApiException(status=404))))
    monkeypatch.setattr(tools, "get_client", lambda _ctx: client)
    with pytest.raises(ToolError, match=re.escape(explain(ApiException(status=404)))):
        await tools._confirm_delete_project(FORM_CTX, 4)


@pytest.mark.anyio
@pytest.mark.parametrize(
    "tasks, frames, counts", [(1, 1, "1 task (1 frame)"), (0, 0, "0 tasks (0 frames)")]
)
async def test_confirm_delete_project_counts_read_right(monkeypatch, tasks, frames, counts):
    client, _ = _delete_client(tasks=[_task(11, size=frames)][:tasks])
    monkeypatch.setattr(tools, "get_client", lambda _ctx: client)
    question = await tools._confirm_delete_project(FORM_CTX, 4)
    assert f"with its {counts} and" in question.message


@pytest.mark.anyio
async def test_confirm_delete_project_without_form_sends_no_requests(monkeypatch):
    client = Mock()
    monkeypatch.setattr(tools, "get_client", lambda _ctx: client)
    no_form = Obj(client_capabilities=None, input_responses=None, request_state=None)
    assert await tools._confirm_delete_project(no_form, 4) == YES.data
    assert client.mock_calls == []
