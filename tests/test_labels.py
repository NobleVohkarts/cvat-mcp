from unittest.mock import Mock

import pytest
from fakes import Obj
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.mcpserver.resolve import Elicit
from mcp_types import ClientCapabilities, ElicitationCapability, FormElicitationCapability

from cvat_mcp.confirm import YES
from cvat_mcp.errors import InvalidArgument
from cvat_mcp.services.labels import (
    AttributeChange,
    LabelDeletion,
    check_label_delete,
    delete_label,
    update_label,
)
from cvat_mcp.services.task_edits import AttributeSpec
from cvat_mcp.tools import labels as tools


def _attr(attr_id, name, kind, values, default):
    return Obj(
        id=attr_id,
        name=name,
        input_type=Obj(value=kind),
        mutable=False,
        values=values,
        default_value=default,
    )


def _label(
    task_id=7, project_id=None, has_parent=False, type="rectangle"
):  # pylint: disable=redefined-builtin
    # CVAT leaves out the owner id that doesn't apply (no task_id on a project's label)
    owner = {k: v for k, v in {"task_id": task_id, "project_id": project_id}.items() if v}
    return Obj(
        id=1,
        name="car",
        color="#ff0000",
        type=type,
        has_parent=has_parent,
        **owner,
        attributes=[
            _attr(10, "parked", "checkbox", ["false"], "false"),
            _attr(11, "color", "select", ["red", "blue"], "red"),
            _attr(12, "size", "number", ["0", "10", "1"], "0"),
        ],
    )


def _client(label=None):
    label = label or _label()
    owner = Obj(tasks=Obj(count=3))  # a project as projects_api.retrieve shows it
    return Obj(
        api_client=Obj(
            labels_api=Obj(
                retrieve=Mock(return_value=(label, None)),
                partial_update=Mock(return_value=(label, None)),
                destroy=Mock(return_value=(None, None)),
            ),
            projects_api=Obj(retrieve=Mock(return_value=(owner, None))),
            tasks_api=Obj(retrieve=Mock(return_value=(owner, None))),
        )
    )


def _update(client, **kw):
    args = {
        "name": None,
        "color": None,
        "type_": None,
        "add_attributes": None,
        "change_attributes": None,
    } | kw
    return update_label(client, 1, **args)


def _sent(client):
    call = client.api_client.labels_api.partial_update.call_args
    return call.kwargs["patched_label_request"].to_dict(), call


def test_update_label_keeps_color():
    client = _client()
    _update(client, name="auto")
    sent, _ = _sent(client)
    assert sent == {"name": "auto", "color": "#ff0000"}


def test_update_label_changes_color_and_type():
    client = _client()
    _update(client, color="#00ff00", type_="polygon")
    sent, _ = _sent(client)
    assert sent == {"color": "#00ff00", "type": "polygon"}


def test_update_label_adds_and_changes_attributes():
    client = _client()
    _update(
        client,
        add_attributes=[AttributeSpec(name="plate", input_type="text")],
        change_attributes=[
            AttributeChange(
                name="color", new_name="paint", add_values=["green"], default_value="green"
            )
        ],
    )
    sent, _ = _sent(client)
    plate, paint = sent["attributes"]
    assert "id" not in plate and plate["name"] == "plate"
    assert paint == {
        "id": 11,
        "name": "paint",
        "input_type": "select",
        "mutable": False,
        "values": ["red", "blue", "green"],
        "default_value": "green",
    }
    assert sent["color"] == "#ff0000"


@pytest.mark.parametrize(
    "kw, match",
    [
        (
            {"change_attributes": [AttributeChange(name="weight", new_name="w")]},
            "parked, color, size",
        ),
        ({"change_attributes": [AttributeChange(name="color", new_name="parked")]}, "'parked'"),
        (
            {"change_attributes": [AttributeChange(name="parked", add_values=["x"])]},
            "select or radio",
        ),
        (
            {"change_attributes": [AttributeChange(name="size", add_values=["20"])]},
            "select or radio",
        ),
        ({"change_attributes": [AttributeChange(name="color", default_value="pink")]}, "'color'"),
        ({"change_attributes": [AttributeChange(name="color")]}, "nothing to change"),
        (
            {
                "change_attributes": [
                    AttributeChange(name="color", new_name="paint"),
                    AttributeChange(name="color", add_values=["green"]),
                ]
            },
            "'color' is listed twice",
        ),
        (
            {
                "change_attributes": [
                    AttributeChange(name="parked", new_name="x"),
                    AttributeChange(name="color", new_name="x"),
                ]
            },
            "'x'",
        ),
        ({"change_attributes": [AttributeChange(name="color", new_name=" ")]}, "empty"),
        ({"change_attributes": [AttributeChange(name="color", add_values=["red"])]}, "'red'"),
        (
            {"change_attributes": [AttributeChange(name="color", add_values=["green", "green"])]},
            "'green'",
        ),
        ({"add_attributes": [AttributeSpec(name="color", input_type="text")]}, "already has"),
        (
            {
                "add_attributes": [
                    AttributeSpec(name="plate", input_type="text"),
                    AttributeSpec(name="plate", input_type="text"),
                ]
            },
            "twice",
        ),
    ],
)
def test_update_label_refuses_bad_attribute_changes(kw, match):
    client = _client()
    with pytest.raises(InvalidArgument, match=match):
        _update(client, **kw)
    client.api_client.labels_api.partial_update.assert_not_called()


@pytest.mark.parametrize("kw, match", [({}, "nothing to change"), ({"name": "  "}, "empty")])
def test_update_label_argument_errors_need_no_requests(kw, match):
    client = _client()
    with pytest.raises(InvalidArgument, match=match):
        _update(client, **kw)
    client.api_client.labels_api.retrieve.assert_not_called()


@pytest.mark.parametrize(
    "call", [lambda c: _update(c, name="x"), lambda c: delete_label(c, 1, None)]
)
def test_label_tools_refuse_sublabels(call):
    client = _delete_client(_label(has_parent=True), [_annotated(7)])
    with pytest.raises(InvalidArgument, match="part of a skeleton"):
        call(client)
    client.api_client.labels_api.partial_update.assert_not_called()
    client.api_client.labels_api.destroy.assert_not_called()


def test_update_label_of_project_reports_shared_tasks():
    client = _client(_label(task_id=None, project_id=4))
    updated = _update(client, name="auto")
    assert (updated.project_id, updated.task_id, updated.shared_with_tasks) == (4, None, 3)
    client.api_client.tasks_api.retrieve.assert_not_called()


def test_update_label_of_task_has_no_shared_tasks():
    updated = _update(_client(), name="auto")
    assert (updated.task_id, updated.project_id, updated.shared_with_tasks) == (7, None, None)
    assert updated.attributes == ["parked", "color", "size"]


def test_label_writes_send_no_org_context():
    # the labels endpoints take only the id (an org_id is refused): CVAT finds the org itself
    client = _delete_client(tasks=[_annotated(7)])
    _update(client, name="auto")
    _, call = _sent(client)
    assert set(call.kwargs) == {"patched_label_request"}
    delete_label(client, 1, None)
    client.api_client.labels_api.destroy.assert_called_once_with(1)


def test_update_label_refuses_type_for_skeleton():
    client = _client(_label(type="skeleton"))
    with pytest.raises(InvalidArgument, match="skeleton"):
        _update(client, type_="rectangle")
    client.api_client.labels_api.partial_update.assert_not_called()


ME = Obj(id=1, username="me")


def _annotated(task_id, owner=ME, cars=1, people=0, tags=0, gt_cars=0):
    """A task proxy whose annotations hold `cars` car shapes, `tags` car tags, `people` others;
    its ground-truth job (kept apart from the task's annotations) holds `gt_cars` car shapes."""
    shapes = [Obj(label_id=1)] * cars + [Obj(label_id=2)] * people
    gt = Obj(
        type="ground_truth",
        get_annotations=lambda: Obj(shapes=[Obj(label_id=1)] * gt_cars, tracks=[], tags=[]),
    )
    return Obj(
        id=task_id,
        owner=owner,
        get_annotations=lambda: Obj(shapes=shapes, tracks=[], tags=[Obj(label_id=1)] * tags),
        get_jobs=lambda: [Obj(type="annotation"), gt] if gt_cars else [Obj(type="annotation")],
    )


def _delete_client(label=None, tasks=(), project_owner=ME):
    client = _client(label)
    client.users = Obj(retrieve_current_user=Mock(return_value=ME))
    client.tasks = Obj(retrieve=Mock(side_effect=lambda task_id: tasks[0]))
    client.projects = Obj(
        retrieve=Mock(
            return_value=Obj(
                id=4, owner=project_owner, organization=None, get_tasks=lambda: list(tasks)
            )
        )
    )
    return client


def test_delete_label_of_own_task():
    client = _delete_client(tasks=[_annotated(7, cars=2, people=1, tags=1)])
    deleted = LabelDeletion(
        label_id=1, name="car", attributes=[], task_id=7, project_id=None, tasks=1
    )
    assert check_label_delete(client, 1, None) == deleted.model_copy(update={"annotations": 3})
    client.api_client.labels_api.destroy.assert_not_called()
    assert delete_label(client, 1, None) == deleted  # the form counted; the delete doesn't again
    client.api_client.labels_api.destroy.assert_called_once_with(1)


def test_delete_label_downloads_no_annotations():
    task = _annotated(7)
    task.get_annotations = Mock(side_effect=AssertionError("counted again"))
    delete_label(_delete_client(tasks=[task]), 1, None)


def test_delete_label_refuses_foreign_task():
    client = _delete_client(tasks=[_annotated(7, owner=Obj(id=2, username="anna"))])
    with pytest.raises(InvalidArgument, match="belongs to anna"):
        delete_label(client, 1, None)
    client.api_client.labels_api.destroy.assert_not_called()


def test_delete_label_of_project_refuses_foreign_tasks():
    tasks = [_annotated(10), _annotated(11, owner=Obj(id=2, username="anna"))]
    client = _delete_client(_label(task_id=None, project_id=4), tasks)
    with pytest.raises(InvalidArgument, match=r"task #11 \(anna\);.*labels can be deleted here"):
        delete_label(client, 1, None)
    client.api_client.labels_api.destroy.assert_not_called()


def test_delete_label_counts_ground_truth_too():
    # deleting the label takes the GT job's objects too; task annotations leave them out
    client = _delete_client(tasks=[_annotated(7, cars=2, gt_cars=5)])
    assert check_label_delete(client, 1, None).annotations == 7


@pytest.mark.parametrize(
    "call", [lambda c: _update(c, name="x"), lambda c: delete_label(c, 1, None)]
)
def test_label_tools_refuse_a_label_without_owner(call):
    client = _delete_client(_label(task_id=None, project_id=None), [_annotated(7)])
    with pytest.raises(InvalidArgument, match="neither a task nor a project"):
        call(client)
    client.tasks.retrieve.assert_not_called()


def test_delete_label_of_project_counts_every_task():
    tasks = [_annotated(10, cars=1), _annotated(11, cars=2)]
    client = _delete_client(_label(task_id=None, project_id=4), tasks)
    found = check_label_delete(client, 1, None)
    assert (found.project_id, found.annotations, found.tasks) == (4, 3, 2)


def test_delete_label_attributes_only():
    client = _delete_client(tasks=[_annotated(7, cars=3)])
    deleted = delete_label(client, 1, ["color"])
    client.api_client.labels_api.destroy.assert_not_called()
    sent, _ = _sent(client)
    assert sent["color"] == "#ff0000"
    assert [(a["id"], a["deleted"]) for a in sent["attributes"]] == [(11, True)]
    assert deleted.attributes == ["color"]
    assert check_label_delete(client, 1, ["color"]).annotations == 3


@pytest.mark.parametrize(
    "attributes, match", [(["weight"], "parked, color, size"), ([], "at least one")]
)
def test_delete_label_refuses_bad_attributes(attributes, match):
    client = _delete_client(tasks=[_annotated(7)])
    with pytest.raises(InvalidArgument, match=match):
        delete_label(client, 1, attributes)
    client.api_client.labels_api.partial_update.assert_not_called()
    client.api_client.labels_api.destroy.assert_not_called()


FORM_CTX = Obj(
    client_capabilities=ClientCapabilities(
        elicitation=ElicitationCapability(form=FormElicitationCapability())
    ),
    input_responses=None,
    request_state=None,
)


async def _question(monkeypatch, client, attributes=None):
    monkeypatch.setattr(tools, "get_client", lambda _ctx: client)
    return await tools._confirm_delete_label(FORM_CTX, 1, attributes)


@pytest.mark.anyio
@pytest.mark.parametrize(
    "project, tasks, attributes, message",
    [
        (
            True,
            [_annotated(10, cars=1), _annotated(11, cars=2)],
            None,
            "Delete label 'car' of project #4 with its 3 annotations in 2 tasks?",
        ),
        (
            False,
            [_annotated(7, cars=1)],
            None,
            "Delete label 'car' of task #7 with its 1 annotation?",
        ),
        (
            False,
            [_annotated(7, cars=3)],
            ["color"],
            "Delete attribute 'color' of label 'car' of task #7 (its values on 3 annotations)?",
        ),
        (
            False,
            [_annotated(7, cars=3)],
            ["color", "parked"],
            "Delete attributes 'parked', 'color' of label 'car' of task #7 "
            "(their values on 3 annotations)?",
        ),
    ],
)
async def test_confirm_delete_label_asks_with_counts(
    monkeypatch, project, tasks, attributes, message
):
    label = _label(task_id=None, project_id=4) if project else _label()
    question = await _question(monkeypatch, _delete_client(label, tasks), attributes)
    assert isinstance(question, Elicit)
    assert question.message == f"{message} This can't be undone."


@pytest.mark.anyio
async def test_confirm_delete_label_refusal_stops_the_call(monkeypatch):
    client = _delete_client(tasks=[_annotated(7, owner=Obj(id=2, username="anna"))])
    with pytest.raises(ToolError, match="belongs to anna"):
        await _question(monkeypatch, client)


@pytest.mark.anyio
async def test_confirm_delete_label_without_form_sends_no_requests(monkeypatch):
    client = Mock()
    monkeypatch.setattr(tools, "get_client", lambda _ctx: client)
    no_form = Obj(client_capabilities=None, input_responses=None, request_state=None)
    assert await tools._confirm_delete_label(no_form, 1, None) == YES.data
    assert client.mock_calls == []
