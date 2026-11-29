"""Destructive calls ask the user to confirm through the client (MCP elicitation) when it can
show a form; clients that can't run them as before."""

from collections.abc import Callable, Mapping
from typing import Any

import anyio
from mcp.server.elicitation import AcceptedElicitation, ElicitationResult
from mcp.server.mcpserver import Context
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.mcpserver.resolve import Elicit
from mcp_types import ClientCapabilities, ElicitResult
from pydantic import BaseModel, Field, TypeAdapter, ValidationError

from cvat_mcp.errors import explain


class Confirm(BaseModel):
    confirm: bool = Field(default=False, title="Yes, go ahead")  # left out: a decline


def _always(_arguments: Mapping[str, Any]) -> bool:
    return True


def _replace(arguments: Mapping[str, Any]) -> bool:
    return arguments.get("mode", "append") == "replace"


_BOOL = TypeAdapter(bool)


def _overwrite(arguments: Mapping[str, Any]) -> bool:
    """Read as the tool reads it ("true" and 1 are true): the tasks hook sees raw arguments."""
    try:
        return _BOOL.validate_python(arguments.get("overwrite", False))
    except ValidationError:
        return False  # the tool refuses the value before anything is written


RISKY: dict[str, Callable[[Mapping[str, Any]], bool]] = {
    "delete_task": _always,
    "delete_project": _always,
    "delete_label": _always,
    "delete_gt_job": _always,
    "delete_cloud_storage": _always,
    "import_annotations": _replace,
    "auto_annotate": _replace,
    "export_dataset": _overwrite,
}

Answer = ElicitationResult[Confirm]  # as a parameter type, decline and cancel reach the tool body
YES: AcceptedElicitation[Confirm] = AcceptedElicitation(data=Confirm(confirm=True))  # the default


def needs_confirmation(tool: str, arguments: Mapping[str, Any]) -> bool:
    risky = RISKY.get(tool)
    return risky is not None and risky(arguments)


def can_show_form(capabilities: ClientCapabilities | None) -> bool:
    """The SDK's own rule (resolve._require_capability): bare `elicitation: {}` means form."""
    elicitation = capabilities.elicitation if capabilities is not None else None
    return elicitation is not None and (elicitation.form is not None or elicitation.url is None)


def ask(
    ctx: Context, tool: str, arguments: Mapping[str, Any], message: str
) -> Elicit[Confirm] | Confirm:
    """A resolver's answer: the question, or a yes without asking (the SDK wraps a plain value
    as accepted). An unknown tool name raises: a typo must not switch the form off."""
    return Elicit(message, Confirm) if asks(ctx, tool, arguments) else YES.data


def asks(ctx: Context, tool: str, arguments: Mapping[str, Any]) -> bool:
    """Whether ask() would show the form: a resolver checks it before costly work for the
    question's text."""
    if not RISKY[tool](arguments):
        return False
    # A 2026-07-28 retry carries the answer: the SDK reads it only if the question is asked again,
    # so a retry must never skip it (e.g. a retry whose capabilities went missing).
    retry = ctx.input_responses is not None or ctx.request_state is not None
    return retry or can_show_form(ctx.client_capabilities)


async def ask_after_check(
    ctx: Context,
    tool: str,
    arguments: Mapping[str, Any],
    check: Callable[[], Any],
    question: Callable[[Any], str],
):
    """ask() for a question whose text needs CVAT (counts): nothing is fetched when no form will
    show. A refused or failed check stops the call here, explained (resolvers run outside
    tool_errors): a plain yes would let the body run unasked if its own check passed later."""
    if not asks(ctx, tool, arguments):
        return YES.data
    try:
        found = await anyio.to_thread.run_sync(check)
    except Exception as exc:
        message = explain(exc)
        if message is None:
            raise
        raise ToolError(message) from exc
    return ask(ctx, tool, arguments, question(found))


def count(n: int, noun: str) -> str:
    return f"{n} {noun}" if n == 1 else f"{n} {noun}s"


def answered_yes(responses: Mapping[str, Any] | None) -> bool:
    """A retry's raw input responses (2026-07-28) say yes to every question asked."""
    return bool(responses) and all(
        isinstance(r, ElicitResult) and r.action == "accept" and (r.content or {}).get("confirm")
        for r in responses.values()
    )


def require_yes(answer: Answer, refusal: str) -> None:
    if not (isinstance(answer, AcceptedElicitation) and answer.data.confirm):
        raise ToolError(f"the user declined: {refusal}; don't call again unless the user asks")
