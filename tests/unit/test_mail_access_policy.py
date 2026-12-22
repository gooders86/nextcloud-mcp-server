"""Server-layer tests for the mail access policy (MAIL_* access settings).

Each test registers the Mail tools, installs a fake Mail client and a policy,
and checks that a tool refuses what the policy does not grant *before* the
call that would read or change the object reaches the Mail client, and that
it still works where the policy grants the operation.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx2
import pytest
from mcp.server.mcpserver import MCPServer
from mcp.shared.exceptions import MCPError

from nextcloud_mcp_server.models.mail import MailRecipient
from nextcloud_mcp_server.server.mail import configure_mail_tools
from nextcloud_mcp_server.utils.mail_policy import REDACTED, MailPolicy

pytestmark = pytest.mark.unit

ACCOUNTS = [
    {"id": 1, "emailAddress": "me@example.org", "draftsMailboxId": 42},
    {"id": 2, "emailAddress": "other@example.org"},
]
MAILBOXES = {
    1: [
        {"databaseId": 10, "name": "INBOX", "accountId": 1, "specialUse": []},
        {"databaseId": 42, "name": "Entwürfe", "accountId": 1, "specialUse": []},
        {"databaseId": 7, "name": "Sent", "accountId": 1, "specialUse": ["sent"]},
    ],
    2: [{"databaseId": 100, "name": "INBOX", "accountId": 2, "specialUse": []}],
}

# The case the feature was built for: an agent that may only see and clean up
# its own drafts about one subject, and never sees who a mail went to.
DRAFTS_ONLY = {
    "allowed_accounts": "me@example.org",
    "mailbox_permissions": "drafts=list,read,delete",
    "subject_scope": "Berufsschule",
    "redact_fields": "to,cc,bcc",
}


def _policy(**kwargs) -> MailPolicy:
    raw = dict.fromkeys(
        ("allowed_accounts", "mailbox_permissions", "subject_scope", "redact_fields"),
        "",
    )
    raw.update(kwargs)
    return MailPolicy.from_settings(**raw)


@pytest.fixture(autouse=True)
def basicauth_mode():
    """Pin ``require_scopes`` to the BasicAuth pass-through path."""
    with patch(
        "nextcloud_mcp_server.auth.scope_authorization.get_settings",
        return_value=SimpleNamespace(enable_login_flow=False),
    ):
        yield


@pytest.fixture
def tools() -> dict:
    mcp = MCPServer(name="test-mail-access-policy")
    configure_mail_tools(mcp)
    return {t.name: t for t in mcp._tool_manager.list_tools()}


@pytest.fixture
def mail(mocker):
    mail = AsyncMock()
    mail.list_accounts.return_value = ACCOUNTS
    mail.get_mailboxes.side_effect = lambda account_id: MAILBOXES[account_id]
    client = SimpleNamespace(mail=mail)

    async def fake_get_client(ctx):
        return client

    mocker.patch(
        "nextcloud_mcp_server.server.mail.get_client", side_effect=fake_get_client
    )
    return mail


@pytest.fixture
def use_policy(mocker):
    def install(**kwargs) -> MailPolicy:
        policy = _policy(**kwargs)
        mocker.patch(
            "nextcloud_mcp_server.server.mail_access.get_settings",
            return_value=SimpleNamespace(mail_policy=policy),
        )
        return policy

    return install


def _ctx() -> SimpleNamespace:
    return SimpleNamespace(request_context=SimpleNamespace())


def _envelope(message_id: int, mailbox_id: int, subject: str) -> dict:
    return {"databaseId": message_id, "mailboxId": mailbox_id, "subject": subject}


def _http_error(status: int) -> httpx2.HTTPStatusError:
    request = httpx2.Request("GET", "https://nc.example/apps/mail/api/messages/1")
    return httpx2.HTTPStatusError(
        "boom", request=request, response=httpx2.Response(status, request=request)
    )


# --- no policy: nothing changes ---------------------------------------------------


async def test_without_a_policy_no_lookup_is_made(tools, mail, use_policy):
    use_policy()
    mail.get_message.return_value = {"id": 5, "subject": "x", "to": []}
    mail.list_messages.return_value = []

    await tools["nc_mail_get_message"].fn(5, _ctx())
    await tools["nc_mail_list_messages"].fn(10, _ctx(), search_filter="is:unread")

    mail.get_envelope.assert_not_awaited()
    mail.list_accounts.assert_not_awaited()
    assert mail.list_messages.await_args.kwargs["search_filter"] == "is:unread"


# --- accounts ----------------------------------------------------------------------


async def test_list_accounts_shows_only_allowed_accounts(tools, mail, use_policy):
    use_policy(allowed_accounts="1")
    result = await tools["nc_mail_list_accounts"].fn(_ctx())
    assert [a.id for a in result.results] == [1]


@pytest.mark.parametrize("tool_name", ["nc_mail_save_draft", "nc_mail_send_message"])
async def test_writing_from_another_account_is_refused(
    tools, mail, use_policy, tool_name
):
    use_policy(**DRAFTS_ONLY)
    fn = tools[tool_name].fn
    to = [MailRecipient(email="boss@example.org")]
    with pytest.raises(MCPError, match="Access denied"):
        await fn(2, to, "Berufsschule", "body", _ctx())
    mail.save_draft.assert_not_awaited()
    mail.send_message.assert_not_awaited()


async def test_draft_in_the_allowed_account_is_saved(tools, mail, use_policy):
    use_policy(**DRAFTS_ONLY)
    mail.save_draft.return_value = {
        "draft": {"id": 9, "accountId": 1, "subject": "Berufsschule"},
        "response": {"status": "success", "data": "Message moved to IMAP"},
    }
    result = await tools["nc_mail_save_draft"].fn(
        1, [], "Berufsschule", "body", _ctx(), include_signature=False
    )
    assert result.success is True
    mail.save_draft.assert_awaited_once()


async def test_mailboxes_of_another_account_are_refused(tools, mail, use_policy):
    use_policy(**DRAFTS_ONLY)
    with pytest.raises(MCPError, match="Access denied"):
        await tools["nc_mail_list_mailboxes"].fn(2, _ctx())


async def test_list_mailboxes_shows_only_granted_mailboxes(tools, mail, use_policy):
    use_policy(**DRAFTS_ONLY)
    result = await tools["nc_mail_list_mailboxes"].fn(1, _ctx())
    assert [m.database_id for m in result.results] == [42]


# --- listing ------------------------------------------------------------------------


async def test_listing_an_ungranted_mailbox_is_refused(tools, mail, use_policy):
    use_policy(**DRAFTS_ONLY)
    for mailbox_id in (10, 7, 100, 999):
        with pytest.raises(MCPError, match="Access denied"):
            await tools["nc_mail_list_messages"].fn(mailbox_id, _ctx(), sync=False)
    mail.list_messages.assert_not_awaited()


async def test_listing_filters_by_subject_and_redacts(tools, mail, use_policy):
    use_policy(**DRAFTS_ONLY)
    mail.list_messages.return_value = [
        {
            "databaseId": 1,
            "subject": "Berufsschule Do 10.12.",
            "dateInt": 300,
            "to": [{"label": "Boss", "email": "boss@example.org"}],
        },
        {"databaseId": 2, "subject": "Urlaub", "dateInt": 200},
    ]

    result = await tools["nc_mail_list_messages"].fn(
        42, _ctx(), sync=False, limit=2, search_filter="is:unread"
    )

    assert mail.list_messages.await_args.kwargs["search_filter"] == (
        "is:unread subject:Berufsschule"
    )
    assert [m.database_id for m in result.results] == [1]
    assert result.results[0].to[0].email == REDACTED
    assert result.results[0].to[0].label == REDACTED
    # Paging describes the page Mail returned, so nothing is skipped.
    assert result.has_more is True
    assert result.next_cursor == 200


async def test_an_empty_filtered_page_still_pages_on(tools, mail, use_policy):
    use_policy(subject_scope="Ticket #")  # two words: filtered after the fact
    mail.list_messages.return_value = [
        {"databaseId": 3, "subject": "Newsletter", "dateInt": 111}
    ]
    result = await tools["nc_mail_list_messages"].fn(10, _ctx(), sync=False, limit=1)
    assert mail.list_messages.await_args.kwargs["search_filter"] is None
    assert result.results == []
    assert result.has_more is True
    assert result.next_cursor == 111


async def test_a_filter_on_a_redacted_field_is_refused(tools, mail, use_policy):
    use_policy(redact_fields="to")
    with pytest.raises(MCPError, match=r"MAIL_REDACT_FIELDS hides \(to:\)"):
        await tools["nc_mail_list_messages"].fn(
            10, _ctx(), sync=False, search_filter="is:unread to:boss@example.org"
        )
    mail.list_messages.assert_not_awaited()


# --- single messages -----------------------------------------------------------------


async def test_reading_a_message_outside_granted_mailboxes_is_refused(
    tools, mail, use_policy
):
    use_policy(**DRAFTS_ONLY)
    mail.get_envelope.return_value = _envelope(5, 10, "Berufsschule")
    with pytest.raises(MCPError, match="Access denied"):
        await tools["nc_mail_get_message"].fn(5, _ctx())
    mail.get_message.assert_not_awaited()


async def test_reading_a_message_outside_the_subject_scope_is_refused(
    tools, mail, use_policy
):
    use_policy(**DRAFTS_ONLY)
    mail.get_envelope.return_value = _envelope(5, 42, "Gehaltsabrechnung")
    with pytest.raises(MCPError, match="Access denied"):
        await tools["nc_mail_get_message"].fn(5, _ctx())
    mail.get_message.assert_not_awaited()


async def test_a_granted_message_is_returned_redacted(tools, mail, use_policy):
    use_policy(**DRAFTS_ONLY)
    mail.get_envelope.return_value = _envelope(5, 42, "Berufsschule Fr")
    mail.get_message.return_value = {
        "id": 5,
        "subject": "Berufsschule Fr",
        "from": [{"label": "Me", "email": "me@example.org"}],
        "to": [{"label": "Boss", "email": "boss@example.org"}],
        "cc": [{"email": "hr@example.org"}],
        "body": "Text",
    }
    result = await tools["nc_mail_get_message"].fn(5, _ctx())
    message = result.message
    assert message.subject == "Berufsschule Fr"
    assert message.body == "Text"
    assert [a.email for a in message.to + message.cc] == [REDACTED, REDACTED]
    assert message.from_[0].email == "me@example.org"


@pytest.mark.parametrize("tool", ["nc_mail_get_message", "nc_mail_drafts_read"])
@pytest.mark.parametrize("is_html", [True, False])
async def test_a_saved_draft_reads_back_without_its_signature(
    tools, mail, use_policy, tool, is_html
):
    """The signature goes into the draft, but never back to the caller."""
    use_policy(**{**DRAFTS_ONLY, "redact_fields": "from,to"})
    signature = "<p>Jane Doe | 0123 456</p>"
    mail.list_accounts.return_value = [{**ACCOUNTS[0], "signature": signature}]
    mail.save_draft.return_value = {}
    await tools["nc_mail_save_draft"].fn(
        1, [], "Berufsschule Fr", "Text", _ctx(), is_html=is_html
    )
    saved = mail.save_draft.await_args.kwargs["body"]
    assert "Jane Doe | 0123 456" in saved

    mail.get_envelope.return_value = _envelope(5, 42, "Berufsschule Fr")
    mail.get_message.return_value = {
        "id": 5,
        "subject": "Berufsschule Fr",
        "body": saved,
        "hasHtmlBody": is_html,
    }
    result = await tools[tool].fn(5, _ctx())
    assert "Text" in result.message.body
    assert "Jane" not in result.message.body
    assert "0123" not in result.message.body


async def test_an_unknown_message_reads_as_not_found(tools, mail, use_policy):
    use_policy(**DRAFTS_ONLY)
    mail.get_envelope.side_effect = _http_error(403)
    with pytest.raises(MCPError, match="not found"):
        await tools["nc_mail_get_message"].fn(5, _ctx())


@pytest.mark.parametrize(
    "error",
    [
        _http_error(500),
        httpx2.ConnectError("down"),
    ],
)
async def test_a_failed_envelope_lookup_refuses_the_call(
    tools, mail, use_policy, error
):
    use_policy(**DRAFTS_ONLY)
    mail.get_envelope.side_effect = error
    with pytest.raises(MCPError, match="could not be checked"):
        await tools["nc_mail_delete_message"].fn(5, _ctx())
    mail.delete_message.assert_not_awaited()


async def test_a_failed_scope_lookup_refuses_the_call(tools, mail, use_policy):
    use_policy(mailbox_permissions="drafts=list")
    mail.list_accounts.side_effect = httpx2.ConnectError("down")
    with pytest.raises(MCPError, match="could not be checked"):
        await tools["nc_mail_list_messages"].fn(42, _ctx(), sync=False)
    mail.list_messages.assert_not_awaited()


# --- write operations ------------------------------------------------------------------


async def test_a_granted_operation_goes_through(tools, mail, use_policy):
    use_policy(**DRAFTS_ONLY)
    mail.get_envelope.return_value = _envelope(5, 42, "Berufsschule alt")
    await tools["nc_mail_delete_message"].fn(5, _ctx())
    mail.delete_message.assert_awaited_once_with(5)


@pytest.mark.parametrize(
    ("tool_name", "args", "client_method"),
    [
        ("nc_mail_set_flags", {"seen": True}, "set_flags"),
        ("nc_mail_set_tag", {"tag": "x"}, "set_tag"),
        ("nc_mail_remove_tag", {"tag": "x"}, "remove_tag"),
        ("nc_mail_get_attachment", {"attachment_id": "2"}, "get_attachment"),
    ],
)
async def test_an_ungranted_operation_is_refused(
    tools, mail, use_policy, tool_name, args, client_method
):
    use_policy(mailbox_permissions="drafts=list,delete")
    mail.get_envelope.return_value = _envelope(5, 42, "x")
    fn = tools[tool_name].fn
    with pytest.raises(MCPError, match="Access denied"):
        await fn(message_id=5, ctx=_ctx(), **args)
    getattr(mail, client_method).assert_not_awaited()


async def test_moving_needs_the_grant_in_both_mailboxes(tools, mail, use_policy):
    use_policy(mailbox_permissions="drafts=move; trash=list")
    mail.get_envelope.return_value = _envelope(5, 42, "x")
    with pytest.raises(MCPError, match="mailbox 10"):
        await tools["nc_mail_move_message"].fn(5, 10, _ctx())
    mail.move_message.assert_not_awaited()

    use_policy(mailbox_permissions="drafts=move; inbox=move")
    await tools["nc_mail_move_message"].fn(5, 10, _ctx())
    mail.move_message.assert_awaited_once_with(5, 10)


async def test_raw_source_is_refused_while_addresses_are_redacted(
    tools, mail, use_policy
):
    use_policy(redact_fields="to")
    with pytest.raises(MCPError, match="raw message source"):
        await tools["nc_mail_get_message_source"].fn(5, _ctx())
    mail.get_message_raw.assert_not_awaited()


async def test_raw_source_follows_the_mailbox_grant(tools, mail, use_policy):
    use_policy(redact_fields="preview", mailbox_permissions="drafts=read")
    mail.get_envelope.return_value = _envelope(5, 42, "x")
    mail.get_message_raw.return_value = "Subject: x\r\n\r\nbody"
    result = await tools["nc_mail_get_message_source"].fn(5, _ctx())
    assert "body" in str(result)


async def test_creating_a_tag_is_not_restricted(tools, mail, use_policy):
    use_policy(**DRAFTS_ONLY)
    mail.ensure_tag.return_value = {
        "id": 3,
        "displayName": "x",
        "imapLabel": "$x",
        "color": "#fff",
    }
    await tools["nc_mail_create_tag"].fn("x", _ctx())
    mail.ensure_tag.assert_awaited_once()


# --- draft-only tools --------------------------------------------------------------


async def test_drafts_list_finds_the_drafts_mailbox(tools, mail, use_policy):
    use_policy()
    mail.list_messages.return_value = [
        {"databaseId": 1, "subject": "Berufsschule Fr", "dateInt": 5}
    ]
    result = await tools["nc_mail_drafts_list"].fn(1, _ctx())
    assert mail.list_messages.await_args.args[0] == 42
    assert [m.database_id for m in result.results] == [1]


async def test_drafts_list_follows_the_policy(tools, mail, use_policy):
    use_policy(**DRAFTS_ONLY)
    mail.list_messages.return_value = [
        {
            "databaseId": 1,
            "subject": "Berufsschule Fr",
            "dateInt": 5,
            "to": [{"email": "boss@example.org"}],
        },
        {"databaseId": 2, "subject": "Privat", "dateInt": 4},
    ]
    result = await tools["nc_mail_drafts_list"].fn(1, _ctx())
    assert [m.database_id for m in result.results] == [1]
    assert result.results[0].to[0].email == REDACTED
    with pytest.raises(MCPError, match="Access denied"):
        await tools["nc_mail_drafts_list"].fn(2, _ctx())


async def test_drafts_list_without_a_drafts_mailbox(tools, mail, use_policy):
    use_policy()
    with pytest.raises(MCPError, match="no drafts mailbox"):
        await tools["nc_mail_drafts_list"].fn(2, _ctx())
    mail.list_messages.assert_not_awaited()


@pytest.mark.parametrize("policy", [{}, DRAFTS_ONLY])
@pytest.mark.parametrize(
    ("tool_name", "client_method"),
    [
        ("nc_mail_drafts_read", "get_message"),
        ("nc_mail_drafts_delete", "delete_message"),
    ],
)
async def test_draft_tools_refuse_other_mailboxes(
    tools, mail, use_policy, policy, tool_name, client_method
):
    """Even without any policy, the draft tools touch drafts only."""
    use_policy(**policy)
    for mailbox_id in (10, 7, 100):
        mail.get_envelope.return_value = _envelope(5, mailbox_id, "Berufsschule")
        with pytest.raises(MCPError, match="Access denied"):
            await tools[tool_name].fn(5, _ctx())
    getattr(mail, client_method).assert_not_awaited()


async def test_draft_tools_work_on_a_granted_draft(tools, mail, use_policy):
    use_policy(**DRAFTS_ONLY)
    mail.get_envelope.return_value = _envelope(5, 42, "Berufsschule Fr")
    mail.get_message.return_value = {
        "id": 5,
        "subject": "Berufsschule Fr",
        "body": "Text",
        "to": [{"email": "boss@example.org"}],
    }
    result = await tools["nc_mail_drafts_read"].fn(5, _ctx())
    assert result.message.body == "Text"
    assert result.message.to[0].email == REDACTED

    await tools["nc_mail_drafts_delete"].fn(5, _ctx())
    mail.delete_message.assert_awaited_once_with(5)


async def test_draft_tools_still_apply_the_subject_scope(tools, mail, use_policy):
    use_policy(**DRAFTS_ONLY)
    mail.get_envelope.return_value = _envelope(5, 42, "Gehaltsabrechnung")
    for tool_name in ("nc_mail_drafts_read", "nc_mail_drafts_delete"):
        with pytest.raises(MCPError, match="Access denied"):
            await tools[tool_name].fn(5, _ctx())
    mail.get_message.assert_not_awaited()
    mail.delete_message.assert_not_awaited()


@pytest.mark.parametrize("tool_name", ["nc_mail_save_draft", "nc_mail_send_message"])
async def test_writing_outside_the_subject_scope_is_refused(
    tools, mail, use_policy, tool_name
):
    use_policy(**DRAFTS_ONLY)
    to = [MailRecipient(email="boss@example.org")]
    with pytest.raises(MCPError, match="MAIL_SUBJECT_SCOPE"):
        await tools[tool_name].fn(1, to, "Privat", "body", _ctx())
    mail.save_draft.assert_not_awaited()
    mail.send_message.assert_not_awaited()
    mail.list_accounts.assert_not_awaited()


async def test_writing_without_a_subject_scope_is_unrestricted(tools, mail, use_policy):
    use_policy()
    mail.save_draft.return_value = {
        "draft": {"id": 9, "accountId": 1, "subject": "Privat"},
        "response": {"status": "success", "data": "Message moved to IMAP"},
    }
    result = await tools["nc_mail_save_draft"].fn(
        1, [], "Privat", "body", _ctx(), include_signature=False
    )
    assert result.success is True
