"""A kept process and main's login and environment rules (#441 pool, #514 scrub), on the real CLI.

A kept Claude Code holds one login for its whole life: the one in the environment it was launched with. When the
profile's credential pool moves to another login, the next step must not reach upstream on the old one: the kept
process ends and the step starts a new process on the new login. Core moves a pool row by building a new client with
the new row (``_swap_credential``) and retiring the old client to the garbage collector: the old client's process
ends with it. A kept child is spawned from Hermes' own environment like a per-call one, so the Hermes-internal
credentials main scrubs never reach it either. Each test reads what the loopback upstream received and, on Linux,
the environment of the kept process itself.
"""
import gc
import os
import sys
import threading
import time
from http.server import ThreadingHTTPServer

import pytest

import directsdk
import directsdk_setup
from test_directsdk_session import CLAUDE, Upstream, converse, ended, home, learned, session_pids  # noqa: F401

pytestmark = pytest.mark.skipif(not CLAUDE, reason='needs the Claude Code CLI')

LOGIN_A, LOGIN_B = 'sk-ant-oat01-fixture-login-a', 'sk-ant-oat01-fixture-login-b'
# Names main's scrub drops from a child (tests/test_directsdk_internal_secret_scrub.py), and one it must keep.
SECRETS = dict(HERMES_CUSTOM_RELAY_API_KEY='hk1', HERMES_PROVIDER_ACME_API_KEY='hk2', GATEWAY_RELAY_EDGE_SECRET='gs1',
               GITHUB_TOKEN='ght', OPENAI_API_KEY='oak')
KEPT_VALUE = dict(MY_UNRELATED_VALUE='stay')


class Recording(Upstream):
    """The session tests' loopback upstream, also keeping the login each request came with."""

    def do_POST(self):
        self.server.logins.append(self.headers.get('Authorization'))
        super().do_POST()


@pytest.fixture
def upstream():
    server = ThreadingHTTPServer(('127.0.0.1', 0), Recording)
    server.bodies, server.logins, server.slow = [], [], 0
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


def hermes_client(home, upstream, monkeypatch, api_key=None):
    """A client as the gateway builds it: no explicit env (the child starts from Hermes' own environment, scrubbed and
    given the profile's login), core's pool row as ``api_key``; kept from its first step."""
    monkeypatch.setattr(directsdk, 'session_settings', lambda: (True, 4))
    monkeypatch.setattr(directsdk, 'session_min_rounds', lambda: 0)
    learned()
    for key in ('ANTHROPIC_BASE_URL', 'ANTHROPIC_API_KEY', 'ANTHROPIC_AUTH_TOKEN', 'CLAUDE_CODE_OAUTH_TOKEN', 'CLAUDE_CONFIG_DIR',
                'CLAUDE_SUBSCRIPTION_DIRECTSDK_CONFIG_DIR', 'HERMES_HOME'):
        monkeypatch.delenv(key, raising=False)
    for key, value in {**SECRETS, **KEPT_VALUE, 'HOME': home, 'NO_PROXY': '127.0.0.1',
                       'CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC': '1'}.items():
        monkeypatch.setenv(key, value)
    # An inherited ANTHROPIC_BASE_URL is refused on this path; the profile's gateway setting is how a route is chosen.
    loopback = directsdk_setup.Upstream(f'http://127.0.0.1:{upstream.server_port}', None, None, False)
    monkeypatch.setattr(directsdk, 'resolve_upstream', lambda: loopback)
    return directsdk.Client(command=CLAUDE, timeout=60, api_key=api_key)


def environ(pid):
    with open(f'/proc/{pid}/environ', 'rb') as f:
        return dict(entry.decode().partition('=')[::2] for entry in f.read().split(b'\0') if entry)


def wait_ended(pid, seconds=10):
    deadline = time.monotonic() + seconds
    while not ended(pid) and time.monotonic() < deadline:
        time.sleep(0.05)
    return ended(pid)


def test_a_pool_that_moves_to_another_login_ends_the_kept_process_on_the_old_one(home, upstream, monkeypatch, caplog):
    """Core hands this client no row and the pool's current login changes between two steps (another agent's 429
    benched it): the step after the move runs on a new process with the new login, and the old process ends."""
    current = ['token', LOGIN_A]
    monkeypatch.setattr(directsdk_setup, 'current_pool_login', lambda: tuple(current))
    c = hermes_client(home, upstream, monkeypatch)
    pids, moved_at = [], []

    def on_step():
        pids.append(session_pids(c))
        if len(pids) == 3:
            current[1] = LOGIN_B
            moved_at.append(len(upstream.logins))

    try:
        with caplog.at_level('DEBUG', logger=directsdk.logger.name):
            converse(c, on_step=on_step)
    finally:
        c.close()
    (before,), (after,) = pids[0], pids[-1]
    assert all(p == {before} for p in pids[:3]) and all(p == {after} for p in pids[3:]) and before != after
    assert ended(before)
    assert set(upstream.logins[:moved_at[0]]) == {f'Bearer {LOGIN_A}'}
    assert set(upstream.logins[moved_at[0]:]) == {f'Bearer {LOGIN_B}'}
    assert [r.getMessage() for r in caplog.records if 'session restart' in r.getMessage()] == [
        'Claude session restart (launch): replaying into a new process']


def test_a_rebuilt_client_on_the_next_pool_row_never_answers_on_the_old_login(home, upstream, monkeypatch):
    """Core's rotation: a new client with the next row serves the conversation from there, and the client it replaced
    (retired, left to the garbage collector) takes its kept process with it."""
    old = hermes_client(home, upstream, monkeypatch, api_key=LOGIN_A)
    messages = converse(old, turns=('go',))
    (first,) = session_pids(old)
    seen = len(upstream.logins)
    new = hermes_client(home, upstream, monkeypatch, api_key=LOGIN_B)
    try:
        new.create(model='claude-sonnet-5-5', messages=messages + [{'role': 'user', 'content': 'and now?'}],
                   tools=[{'type': 'function', 'function': {'name': 'read_file', 'description': 'Read a file',
                           'parameters': {'type': 'object', 'properties': {'path': {'type': 'string'}}}}}],
                   max_tokens=1000)
        (second,) = session_pids(new)
        assert second != first
        assert set(upstream.logins[:seen]) == {f'Bearer {LOGIN_A}'}
        assert set(upstream.logins[seen:]) == {f'Bearer {LOGIN_B}'}
        del old
        gc.collect()
        assert wait_ended(first)
    finally:
        new.close()


@pytest.mark.skipif(not sys.platform.startswith('linux'), reason="reads the kept process's environment from /proc")
def test_hermes_internal_secrets_never_reach_a_kept_process_and_mentions_are_off(home, upstream, monkeypatch):
    c = hermes_client(home, upstream, monkeypatch, api_key=LOGIN_A)
    try:
        converse(c, turns=('go',))
        (pid,) = session_pids(c)
        env = environ(pid)
    finally:
        c.close()
    assert sorted(k for k in SECRETS if k in env) == []
    assert {k: env.get(k) for k in KEPT_VALUE} == KEPT_VALUE
    assert env.get('CLAUDE_CODE_OAUTH_TOKEN') == LOGIN_A
    assert env.get('CLAUDE_CODE_DISABLE_FILE_MENTIONS') == '1'  # #467: no @path file read behind Hermes' back


def test_a_console_api_key_row_starts_no_kept_process(home, upstream, monkeypatch):
    # Main's #650: an Anthropic Console API key bills API usage, so the plugin refuses it before any process; a client
    # that would keep its process from the first step refuses it the same way, and nothing reaches upstream.
    c = hermes_client(home, upstream, monkeypatch, api_key='sk-ant-api03-' + 'k' * 40)
    try:
        with pytest.raises(directsdk.ClaudeCodeLoggedOut, match='Console API key'):
            converse(c)
        assert c._session is None and upstream.bodies == []
    finally:
        c.close()
