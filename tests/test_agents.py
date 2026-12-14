import json

from aomma.dashboard import agents


def _event(kind, at, **part):
    return json.dumps({"type": kind, "timestamp": at * 1000, "part": part})


def _session(folder, events, run_log=None, info=None):
    folder.mkdir(parents=True)
    (folder / agents.SESSION).write_text("\n".join(events) + "\n")
    if run_log is not None:
        (folder / agents.RUN_LOG).write_text(run_log)
    if info is not None:
        (folder / agents.INFO).write_text(json.dumps(info))
    return folder


EVENTS = [
    _event("step_start", 100),
    _event("tool_use", 101, tool="read", state={"status": "completed", "input": {"path": "/w/spec.md"}}),
    _event("tool_use", 102, tool="read", state={"status": "completed", "input": {"path": "/w/spec.md"}}),
    _event("tool_use", 103, tool="read", state={"status": "completed", "input": {"path": "/w/src/endtoend.py"}}),
    _event("tool_use", 104, tool="read", state={"status": "completed", "input": {"path": "/w/lab/x-score2/brief.md"}}),
    _event("step_finish", 105, tokens={"input": 10, "output": 3, "cache": {"read": 50}}),
    _event("tool_use", 106, tool="edit", state={"status": "error", "input": {"path": "/w/a.py"}, "error": "no  match"}),
    _event("tool_use", 107, tool="edit", state={"status": "completed", "input": {"path": "/w/a.py"}}),
    _event("tool_use", 108, tool="read", state={"status": "completed", "input": {"path": "/w/spec.md"}}),
    _event("text", 109, text="Now   the tests."),
    _event("step_finish", 110, tokens={"input": 20, "output": 4, "cache": {"read": 0}}),
    '{"type": "tool_use", "timest',  # the line being written as it is read
]


def test_a_session_is_summed_up_from_its_log(tmp_path):
    folder = _session(tmp_path / "lab" / "x-score2", EVENTS, run_log="Sat starts; abc\n", info={
        "title": "the second scorer", "limit_s": 3600,
        "forbidden": ["endtoend", "lab/[^\"' ]*score"], "allowed": ["lab/x-score2/brief\\.md"]})
    got = agents.summary(folder, now=200)
    assert got["title"] == "the second scorer" and got["running"] and not got["quiet"]
    assert (got["started"], got["last_event"], got["limit_s"]) == (100, 110, 3600)
    assert got["steps"] == 2
    assert got["tokens"] == {"input": 30, "output": 7, "cache_read": 50}
    assert got["tools"] == {"read": 5, "edit": 2}
    assert (got["failed_calls"], got["file_changes"]) == (1, 1)
    # Read three times: listed; the rest are not.
    assert got["rereads"] == [{"path": "/w/spec.md", "times": 3}]
    # The first scorer is off limits; the session's own brief is allowed though its folder matches.
    assert [f["what"] for f in got["forbidden"]] == ["/w/src/endtoend.py"]
    # Newest first, text squeezed to one line, a failed call with its error.
    assert got["recent"][0] == {"at": 109, "kind": "text", "what": "Now the tests."}
    failed = next(r for r in got["recent"] if r.get("failed"))
    assert (failed["at"], failed["error"]) == (106, "no match")
    assert got["commits"] == [] and got["uncommitted"] is None


def test_a_session_is_running_until_its_last_start_has_an_end(tmp_path):
    assert agents.summary(_session(tmp_path / "a", EVENTS, run_log="x starts\n"), now=200)["running"]
    ended = agents.summary(_session(tmp_path / "b", EVENTS, run_log="x starts\nx ends rc=0\n"), now=200)
    assert not ended["running"] and ended["ended"]
    again = agents.summary(_session(tmp_path / "c", EVENTS, run_log="x starts\nx ends rc=1\nx starts\n"), now=200)
    stopped = agents.summary(_session(tmp_path / "s", EVENTS, run_log="x starts; abc\nx stopped by hand\n"), now=200)
    assert not stopped["running"]
    assert again["running"]
    assert not agents.summary(_session(tmp_path / "d", EVENTS), now=200)["running"]


def test_a_running_session_with_no_event_for_long_is_quiet(tmp_path):
    folder = _session(tmp_path / "a", EVENTS, run_log="x starts\n")
    assert not agents.summary(folder, now=110 + agents.QUIET_S - 1)["quiet"]
    assert agents.summary(folder, now=110 + agents.QUIET_S + 1)["quiet"]


def test_running_sessions_are_listed_first_then_newest(tmp_path):
    lab = tmp_path / "lab"
    _session(lab / "old-running", EVENTS, run_log="x starts\n")
    _session(lab / "new-ended", [_event("step_start", 500)], run_log="x starts\nx ends\n")
    _session(lab / "newer-ended", [_event("step_start", 900)], run_log="x starts\nx ends\n")
    assert [s["name"] for s in agents.sessions(lab, now=1000)] == ["old-running", "newer-ended", "new-ended"]


def test_a_call_is_shown_without_opencodes_preamble_and_from_its_worktree(tmp_path):
    shell = {"command": "export CI=true GIT_PAGER=cat PAGER=cat; git status --short"}
    assert agents._what("shell", shell) == "git status --short"
    assert agents._what("read", {"path": "/w/src/a.py"}, "/w") == "src/a.py"
    assert agents._what("grep", {"pattern": "def x", "path": "/w/src"}, "/w/") == "def x in src"


def test_a_summary_is_kept_until_its_log_changes_and_its_brief_is_small(tmp_path):
    folder = _session(tmp_path / "a", EVENTS, run_log="x starts\n")
    first = agents.summary(folder, now=200)
    assert agents.summary(folder, now=200) == first
    (folder / agents.SESSION).write_text("\n".join(EVENTS + [_event("step_finish", 120, tokens={"input": 1})]) + "\n")
    assert agents.summary(folder, now=200)["steps"] == 3
    short = agents.brief(agents.summary(folder, now=200))
    assert (short["steps"], short["commits"], short["forbidden"]) == (3, 0, 0)
    assert short["latest"]["what"] == "Now the tests."


def test_a_proposal_run_in_parts_lists_each_part_by_its_path(tmp_path):
    lab = tmp_path / "lab"
    _session(lab / "proposal" / "investigate", EVENTS, run_log="x starts\nx ends\n")
    _session(lab / "proposal" / "code", [_event("step_start", 900)], run_log="x starts\n")
    assert [s["name"] for s in agents.sessions(lab, now=1000)] == ["proposal/code", "proposal/investigate"]
