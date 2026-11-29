from typing import Annotated

from mcp.server.mcpserver import Context
from mcp.server.mcpserver.resolve import Resolve

from cvat_mcp.confirm import YES, Answer, ask, require_yes
from cvat_mcp.errors import InvalidArgument
from cvat_mcp.server import get_client, tool
from cvat_mcp.services import exports
from cvat_mcp.services.exports import ExportResult


async def _confirm_overwrite(ctx: Context, cloud_storage_id: int, cloud_path: str, overwrite: bool):
    try:
        key = exports.export_key(cloud_path)  # the object the export writes (.zip added)
    except InvalidArgument:
        return YES.data  # nothing to confirm: the body refuses the path before writing anything
    return ask(
        ctx,
        "export_dataset",
        {"overwrite": overwrite},
        f"Overwrite {key!r} in cloud storage {cloud_storage_id} if it exists?",
    )


# destructive: overwrite=true replaces an object; open world: CVAT writes into the bucket
@tool(write=True, destructive_hint=True, open_world_hint=True)
def export_dataset(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    ctx: Context,
    format: str,  # pylint: disable=redefined-builtin
    cloud_storage_id: int,
    cloud_path: str,
    task_id: int | None = None,
    project_id: int | None = None,
    include_images: bool = False,
    overwrite: bool = False,
    confirmation: Annotated[Answer, Resolve(_confirm_overwrite)] = YES,
) -> ExportResult:
    """Use to save a task's or a project's annotations (optionally with images) as a dataset in a
    CVAT format such as 'COCO 1.0' or 'YOLO 1.1' into a CVAT cloud storage, only when the user
    asks: pass exactly one of task_id and project_id (a project's dataset holds all its tasks).
    The storage must be in the same workspace as the task or project.
    cloud_storage_id comes from list_cloud_storages; cloud_path is the object key to write,
    from the bucket root also for a storage with a prefix, e.g. exports/task-7-coco.zip (.zip
    is added if missing). An existing object is refused: ask the user whether to replace it,
    then call again with overwrite=true. Waits for CVAT to prepare the file and upload it to
    the bucket; returns the key, not the contents. Big exports with images can take
    minutes."""
    require_yes(confirmation, f"nothing was exported to {exports.export_key(cloud_path)}")
    return exports.export_dataset(
        get_client(ctx),
        task_id,
        project_id,
        format,
        cloud_storage_id,
        cloud_path,
        include_images,
        overwrite,
    )
