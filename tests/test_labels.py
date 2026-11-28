from unittest.mock import Mock

import pytest
from fakes import Obj

from cvat_mcp.errors import InvalidArgument
from cvat_mcp.services.labels import AttributeChange, update_label
from cvat_mcp.services.task_edits import AttributeSpec


def _attr(attr_id, name, kind, values, default):
    return Obj(
        id=attr_id,
        name=name,
        input_type=Obj(value=kind),
        mutable=False,
        values=values,
        default_value=default,
    )


def _label(task_id=7, project_id=None, has_parent=False, type="rectangle"):  # pylint: disable=redefined-builtin
    return Obj(
        id=1,
        name="car",
        color="#ff0000",
        type=type,
        has_parent=has_parent,
        task_id=task_id,
        project_id=project_id,
        attributes=[
            _attr(10, "parked", "checkbox", ["false"], "false"),
            _attr(11, "color", "select", ["red", "blue"], "red"),
            _attr(12, "size", "number", ["0", "10", "1"], "0"),
        ],
    )


def _client(label=None, organization=None):
    label = label or _label()
    owner = Obj(id=4 if label.project_id else 7, organization=organization, tasks=Obj(count=3))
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
            AttributeChange(name="color", new_name="paint", add_values=["green"], default_value="green")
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
        ({"change_attributes": [AttributeChange(name="weight", new_name="w")]}, "parked, color, size"),
        ({"change_attributes": [AttributeChange(name="color", new_name="parked")]}, "'parked'"),
        ({"change_attributes": [AttributeChange(name="parked", add_values=["x"])]}, "select or radio"),
        ({"change_attributes": [AttributeChange(name="size", add_values=["20"])]}, "select or radio"),
        ({"change_attributes": [AttributeChange(name="color", default_value="pink")]}, "'color'"),
        ({"change_attributes": [AttributeChange(name="color")]}, "nothing to change"),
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


def test_label_tools_refuse_sublabels():
    client = _client(_label(has_parent=True))
    with pytest.raises(InvalidArgument, match="part of a skeleton"):
        _update(client, name="x")
    client.api_client.labels_api.partial_update.assert_not_called()


def test_update_label_of_project_reports_shared_tasks():
    client = _client(_label(task_id=None, project_id=4))
    updated = _update(client, name="auto")
    assert (updated.project_id, updated.task_id, updated.shared_with_tasks) == (4, None, 3)
    client.api_client.tasks_api.retrieve.assert_not_called()


def test_update_label_of_task_has_no_shared_tasks():
    updated = _update(_client(), name="auto")
    assert (updated.task_id, updated.project_id, updated.shared_with_tasks) == (7, None, None)
    assert updated.attributes == ["parked", "color", "size"]


@pytest.mark.parametrize("organization, org", [(9, {"org_id": 9}), (None, {})])
def test_update_label_sends_owner_org(organization, org):
    client = _client(organization=organization)
    _update(client, name="auto")
    _, call = _sent(client)
    assert {k: v for k, v in call.kwargs.items() if k != "patched_label_request"} == org


def test_update_label_refuses_type_for_skeleton():
    client = _client(_label(type="skeleton"))
    with pytest.raises(InvalidArgument, match="skeleton"):
        _update(client, type_="rectangle")
    client.api_client.labels_api.partial_update.assert_not_called()
