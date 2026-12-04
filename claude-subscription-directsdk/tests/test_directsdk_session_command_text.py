"""#550 on a kept process: a later user turn that opens with one of Claude Code's built-in command names (/help,
/cost, /skills) is Hermes' text there too, on the real CLI.

Per-call marks the queried frame ``text_not_typed`` (Claude Code's own SDK field for text not typed at its prompt);
a kept process gets each new user turn on its stdin, so that frame carries the mark as well. Unmarked, Claude Code
ran the line as a local command and sent no model request, so the kept step failed where per-call's passed.

Where Claude Code honours the mark, the turn's first request is per-call's byte for byte, from the same kept process,
and the kept process never sends a command's local output. A Claude Code that does not honour it (2.1.292) fails the
turn per-call, and the kept step fails the same way.
"""
import pytest

from test_directsdk_session import CLAUDE, client, converse, home, session_pids, upstream  # noqa: F401

pytestmark = pytest.mark.skipif(not CLAUDE, reason='needs the Claude Code CLI')
FIRST_TURN = 6  # requests of the opening turn: five tool rounds, then the answer


def run(c, turns, on_step=None):
    try:
        converse(c, turns=turns, on_step=on_step)
    except RuntimeError as error:
        return str(error)
    finally:
        c.close()
    return None


@pytest.mark.parametrize('text', ['/help', '/cost now', '/skills list mine'])
def test_a_kept_turn_opening_with_a_command_name_reaches_claude_as_per_call(home, upstream, monkeypatch, text):
    turns = ('go', text)
    per_call_error = run(client(home, upstream, monkeypatch, session=False), turns)
    expected, upstream.bodies = list(upstream.bodies), []
    kept, pids = client(home, upstream, monkeypatch, session=True), []
    kept_error = run(kept, turns, on_step=lambda: pids.append(session_pids(kept)))
    assert len(expected) > FIRST_TURN or per_call_error
    if per_call_error:
        # This Claude Code runs the line as a command whatever the mark says: per-call fails the turn, kept too.
        assert kept_error == per_call_error and upstream.bodies == expected == expected[:FIRST_TURN]
        return
    assert kept_error is None
    assert len(set().union(*pids)) == 1
    assert upstream.bodies[:FIRST_TURN + 1] == expected[:FIRST_TURN + 1]
    assert text.encode() in upstream.bodies[FIRST_TURN]
    assert not any(b'local-command-stdout' in body for body in upstream.bodies)
