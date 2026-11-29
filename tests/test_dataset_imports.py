from unittest.mock import Mock

import pytest
from cvat_sdk.api_client.exceptions import ApiException
from cvat_sdk.core.exceptions import BackgroundRequestException
from fakes import Obj, cloud_storage, fake_cloudstorages_api

from cvat_mcp.errors import InvalidArgument
from cvat_mcp.services.dataset_imports import ImportedDataset, ImportedTask, import_dataset

URL = "http://cvat"
IMPORTERS = [
    Obj(name="COCO 1.0", enabled=True, dimension="2d"),
    Obj(name="Kitti Raw Format 1.0", enabled=True, dimension="3d"),
]
MISSING_LABEL = BackgroundRequestException("Target project does not have label with name car")


def _task(task_id, size=2):
    return Obj(id=task_id, name=f"subset {task_id}", size=size)


def _project(organization=None, labels=("car",), listings=((10,), (10, 11, 12)), dimension="2d"):
    """listings: what each get_tasks call returns (before the import, then after it)."""
    calls = iter(listings)
    return Obj(
        id=4,
        name="Street",
        organization=organization,
        dimension=dimension,
        get_tasks=lambda: [_task(i) for i in next(calls)],
        get_labels=lambda: [Obj(name=n) for n in labels],
        remove=Mock(),
    )


def _client(project=None, storage=None, wait_error=None, start_error=None):
    project = project or _project()
    started = Mock(return_value=(None, Obj(data=b'{"rq_id": "r1"}')), side_effect=start_error)
    return Obj(
        projects=Obj(retrieve=Mock(return_value=project), create=Mock(return_value=project)),
        wait_for_completion=Mock(side_effect=wait_error),
        api_client=Obj(
            projects_api=Obj(create_dataset=started),
            cloudstorages_api=fake_cloudstorages_api([storage or cloud_storage(1, "cvat")]),
            server_api=Obj(retrieve_annotation_formats=lambda: (Obj(importers=IMPORTERS), None)),
        ),
    )


def _import(client, **kw):
    args = {
        "cloud_storage_id": 1,
        "cloud_path": "datasets/street.zip",
        "format_name": "COCO 1.0",
        "project_id": None,
        "name": None,
    } | kw
    return import_dataset(client, URL, **args)


def test_import_dataset_into_project():
    client = _client()
    result = _import(client, project_id=4)
    client.api_client.projects_api.create_dataset.assert_called_once_with(
        4,
        format="COCO 1.0",
        location="cloud_storage",
        cloud_storage_id=1,
        filename="datasets/street.zip",
        _parse_response=False,
    )
    client.wait_for_completion.assert_called_once_with("r1", status_check_period=1)
    assert result.model_dump(exclude={"seconds"}) == ImportedDataset(
        project_id=4,
        name="Street",
        created=False,
        tasks=[
            ImportedTask(id=11, name="subset 11", frame_count=2),
            ImportedTask(id=12, name="subset 12", frame_count=2),
        ],
        labels=["car"],
        format="COCO 1.0",
        cloud_storage_id=1,
        cloud_path="datasets/street.zip",
        seconds=0,
        url="http://cvat/projects/4",
    ).model_dump(exclude={"seconds"})
    client.projects.create.assert_not_called()


def test_import_dataset_new_project():
    client = _client(_project(listings=[(11,)], dimension=None))  # new: nothing listed before
    result = _import(client, name=" Street ")
    (request,), _ = client.projects.create.call_args
    assert request.to_dict() == {"name": "Street"}  # no labels: CVAT takes the dataset's
    assert (result.created, [t.id for t in result.tasks], result.labels) == (True, [11], ["car"])


@pytest.mark.parametrize(
    "kw, match",
    [
        ({}, "exactly one of project_id"),
        ({"project_id": 4, "name": "Street"}, "exactly one of project_id"),
        ({"name": "  "}, "empty"),
        ({"name": "Street", "cloud_path": "data/"}, "one object"),
        ({"name": "Street", "cloud_path": "data/*.zip"}, "one object"),
        ({"name": "Street", "cloud_path": "labels.json"}, r"\.zip"),
    ],
)
def test_import_dataset_argument_errors_need_no_requests(kw, match):
    client = _client()
    with pytest.raises(InvalidArgument, match=match):
        _import(client, **kw)
    client.projects.create.assert_not_called()
    client.projects.retrieve.assert_not_called()
    client.api_client.projects_api.create_dataset.assert_not_called()


def test_import_dataset_new_project_needs_personal_storage():
    client = _client(storage=cloud_storage(1, "cvat", org=3))
    with pytest.raises(InvalidArgument, match="but a new project is in the personal workspace"):
        _import(client, name="Street")
    client.projects.create.assert_not_called()


def test_import_dataset_into_project_of_another_workspace_refused():
    client = _client(_project(organization=3))
    with pytest.raises(InvalidArgument, match="but project 4 is in organization #3"):
        _import(client, project_id=4)
    client.api_client.projects_api.create_dataset.assert_not_called()


def test_import_dataset_removes_the_project_it_made():
    project = _project(listings=[], dimension=None)
    client = _client(project, wait_error=MISSING_LABEL)
    with pytest.raises(InvalidArgument, match="project #4 that this call created was removed"):
        _import(client, name="Street")
    project.remove.assert_called_once()


def test_import_dataset_keeps_an_existing_project():
    project = _project()
    client = _client(project, wait_error=MISSING_LABEL)
    with pytest.raises(InvalidArgument) as raised:
        _import(client, project_id=4)
    project.remove.assert_not_called()
    assert "removed" not in str(raised.value)


def test_import_dataset_missing_label_hint():
    client = _client(wait_error=MISSING_LABEL)
    with pytest.raises(InvalidArgument, match="does not have label.*update_project add_labels"):
        _import(client, project_id=4)


def test_import_dataset_other_refusal_hint():
    client = _client(wait_error=BackgroundRequestException("Dataset must contain a file"))
    with pytest.raises(InvalidArgument, match="zip with the images"):
        _import(client, project_id=4)


def test_import_dataset_409():
    client = _client(start_error=ApiException(status=409))
    with pytest.raises(InvalidArgument, match="still running.*don't import again"):
        _import(client, project_id=4)


@pytest.mark.parametrize("error", [KeyboardInterrupt(), ApiException(status=502)])
def test_import_dataset_keeps_the_new_project_while_cvat_may_still_import(error):
    # waiting broke off, but CVAT's import may still be filling the project: never remove it
    project = _project(listings=[], dimension=None)
    client = _client(project, wait_error=error)
    with pytest.raises(type(error)) as raised:
        _import(client, name="Street")
    project.remove.assert_not_called()
    if isinstance(error, Exception):
        assert "may still be running in CVAT" in " ".join(raised.value.__notes__)


@pytest.mark.parametrize(
    "remove_error, says", [(None, "removed again"), (OSError(), "delete_project")]
)
def test_import_dataset_that_never_started_removes_the_new_project(remove_error, says):
    project = _project(listings=[], dimension=None)
    project.remove.side_effect = remove_error
    client = _client(project, start_error=ApiException(status=500))
    with pytest.raises(ApiException) as raised:
        _import(client, name="Street")
    project.remove.assert_called_once()
    assert says in " ".join(raised.value.__notes__)
