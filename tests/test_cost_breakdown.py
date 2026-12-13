"""`te cost`: what a repository's Claude Code sessions cost, by subagent, by skill and by prompt.

Each request is counted once (the transcript writes one entry per content block, each repeating
its message's usage, and a forked subagent replays its parent's entries), priced by its own model,
and charged to the prompt whose turn it was made in, the skill loaded when it was made, and the
agent that made it. Only logs written inside the range are opened."""
import json
import os
import time
from datetime import datetime, timezone

import pytest

from tokeneconomizer import pricing, trace
from tokeneconomizer.plugin import cli, costs, hosts
from tokeneconomizer.plugin.context import LiveContext

NOW = time.time()
USAGE = {"input_tokens": 100, "cache_read_input_tokens": 1000,
         "cache_creation_input_tokens": 0, "output_tokens": 10}
EFF = 100 * 1.0 + 1000 * 0.10 + 10 * 5.0            # USAGE on claude-opus-4-8: 250


def _iso(t):
    return datetime.fromtimestamp(t, timezone.utc).isoformat().replace("+00:00", "Z")


def prompt(text, t=NOW - 600, **extra):
    return dict({"type": "user", "timestamp": _iso(t), "uuid": f"u{text}",
                 "message": {"role": "user", "content": text}}, **extra)


def reply(mid, *tools, usage=USAGE, model="claude-opus-4-8", t=NOW - 600):
    content = [{"type": "tool_use", "id": tid, "name": name, "input": inp}
               for tid, name, inp in tools] or [{"type": "text", "text": "ok"}]
    return {"type": "assistant", "timestamp": _iso(t),
            "message": {"id": mid, "model": model, "role": "assistant", "usage": dict(usage),
                        "content": content}}


def result(tool_use_id, **extra):
    return dict({"type": "user", "timestamp": _iso(NOW - 600), "message": {"role": "user",
                 "content": [{"type": "tool_result", "tool_use_id": tool_use_id,
                              "content": "done"}]}}, **extra)


def write(path, entries, mtime=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(json.dumps(e) for e in entries) + "\n")
    if mtime is not None:
        os.utime(path, (mtime, mtime))
    return path


def subagent(main, agent_id, entries, meta=None):
    d = os.path.join(os.path.splitext(main)[0], "subagents")
    write(os.path.join(d, f"agent-{agent_id}.jsonl"), entries)
    if meta is not None:
        with open(os.path.join(d, f"agent-{agent_id}.meta.json"), "w", encoding="utf-8") as fh:
            json.dump(meta, fh)


def charged(rows):
    return sorted(((r["agent"], r["prompt"], r["skill"]) for r in rows),
                  key=lambda x: (x[0], -1 if x[1] is None else x[1], x[2] or ""))


# ---- the reader ------------------------------------------------------------------------------
def test_a_message_written_in_parts_is_one_request_with_its_final_usage(tmp_path):
    first = reply("m1", usage=dict(USAGE, output_tokens=1))
    path = write(tmp_path / "s.jsonl", [prompt("go"), first, reply("m1"), reply("m1")])
    rows = trace.claude_session_requests(str(path))["requests"]
    assert len(rows) == 1 and rows[0]["output_tokens"] == 10


def test_requests_after_a_skill_loads_are_charged_to_it_until_the_next_prompt(tmp_path):
    path = write(tmp_path / "s.jsonl", [
        prompt("one"), reply("m1", ("t1", "Skill", {"skill": "tdd", "args": "x"})),
        result("t1"), reply("m2"), prompt("two"), reply("m3")])
    s = trace.claude_session_requests(str(path))
    assert [p["text"] for p in s["prompts"]] == ["one", "two"]
    assert charged(s["requests"]) == [("main", 0, None), ("main", 0, "tdd"), ("main", 1, None)]


def test_a_slash_command_charges_its_turn_to_the_command(tmp_path):
    text = "<command-message>review is running</command-message>\n<command-name>/review</command-name>"
    path = write(tmp_path / "s.jsonl", [prompt(text), reply("m1")])
    s = trace.claude_session_requests(str(path))
    assert s["prompts"][0]["text"] == "/review"
    assert charged(s["requests"]) == [("main", 0, "review")]


def test_a_task_notification_and_a_local_command_start_no_prompt(tmp_path):
    caveat = prompt("<local-command-caveat>run directly</local-command-caveat>", isMeta=True)
    path = write(tmp_path / "s.jsonl", [
        prompt("one"), reply("m1"),
        prompt("<task-notification>done</task-notification>", origin={"kind": "task-notification"}),
        reply("m2"), caveat, prompt("<command-name>/clear</command-name>", parentUuid=caveat["uuid"])])
    s = trace.claude_session_requests(str(path))
    assert [p["text"] for p in s["prompts"]] == ["one"]
    assert charged(s["requests"]) == [("main", 0, None), ("main", 0, None)]


def test_a_subagent_is_charged_to_its_type_and_to_the_prompt_and_skill_that_spawned_it(tmp_path):
    main = str(tmp_path / "s.jsonl")
    write(main, [prompt("one"), reply("m1", ("t1", "Skill", {"skill": "review"})), result("t1"),
                 reply("m2", ("t2", "Agent", {"subagent_type": "Explore", "prompt": "look"})),
                 result("t2"), prompt("two"), reply("m3")])
    subagent(main, "a1", [reply("s1"), reply("s2")], meta={"agentType": "Explore",
                                                           "toolUseId": "t2", "spawnDepth": 1})
    rows = trace.claude_session_requests(main)["requests"]
    assert charged(rows) == [("Explore", 0, "review"), ("Explore", 0, "review"),
                             ("main", 0, None), ("main", 0, "review"), ("main", 1, None)]


def test_a_subagent_without_its_meta_file_is_linked_through_the_spawning_calls_result(tmp_path):
    main = str(tmp_path / "s.jsonl")
    write(main, [prompt("one"), reply("m1", ("t1", "Task", {"subagent_type": "Plan"})),
                 result("t1", toolUseResult={"agentId": "a9", "status": "completed"})])
    subagent(main, "a9", [reply("s1")])
    rows = trace.claude_session_requests(main)["requests"]
    assert ("Plan", 0, None) in charged(rows)


def test_a_nested_subagent_inherits_through_its_parent_subagent(tmp_path):
    main = str(tmp_path / "s.jsonl")
    write(main, [prompt("one"), reply("m1", ("t1", "Agent", {"subagent_type": "lead"}))])
    subagent(main, "b2", [reply("n1")], meta={"agentType": "helper", "toolUseId": "t5",
                                              "spawnDepth": 2})
    subagent(main, "a1", [reply("s1", ("t5", "Agent", {"subagent_type": "helper"}))],
             meta={"agentType": "lead", "toolUseId": "t1", "spawnDepth": 1})
    rows = trace.claude_session_requests(main)["requests"]
    assert charged(rows) == [("helper", 0, None), ("lead", 0, None), ("main", 0, None)]


def test_a_message_a_forked_subagent_replays_is_counted_once_where_it_was_first_made(tmp_path):
    main = str(tmp_path / "s.jsonl")
    write(main, [prompt("one"), reply("m1", ("t1", "Agent", {}))])
    subagent(main, "a1", [reply("m1", ("t1", "Agent", {})), reply("s1")],
             meta={"toolUseId": "t1"})
    rows = trace.claude_session_requests(main)["requests"]
    assert charged(rows) == [("main", 0, None), ("subagent", 0, None)]


def test_a_replayed_skill_or_spawn_changes_nothing_in_the_fork_that_replays_it(tmp_path):
    main = str(tmp_path / "s.jsonl")
    write(main, [prompt("one"), reply("m1", ("t1", "Skill", {"skill": "tdd"})), result("t1"),
                 prompt("two"), reply("m2", ("t2", "Agent", {"subagent_type": "Explore"})),
                 reply("m3", ("t3", "Agent", {"subagent_type": "Plan"}))])
    subagent(main, "a1", [reply("m1", ("t1", "Skill", {"skill": "tdd"})),
                          reply("m3", ("t3", "Agent", {"subagent_type": "Plan"})), reply("s1")],
             meta={"agentType": "Explore", "toolUseId": "t2"})
    subagent(main, "a2", [reply("p1")], meta={"agentType": "Plan", "toolUseId": "t3"})
    rows = trace.claude_session_requests(main)["requests"]
    assert ("Explore", 1, None) in charged(rows) and ("Plan", 1, None) in charged(rows)
    assert len(rows) == 5


def test_entries_of_an_unexpected_shape_are_skipped_not_fatal(tmp_path):
    odd_call = reply("m2", ("t1", "Skill", None), ("t2", "Agent", None))
    path = write(tmp_path / "s.jsonl", [
        prompt("one"), {"type": "assistant", "message": "oops"},
        {"type": "user", "message": "oops"}, {"type": "assistant", "message": None},
        {"type": "assistant", "message": {"id": "m0", "usage": None, "content": None}},
        reply("m1"), odd_call])
    s = trace.claude_session_requests(str(path))
    assert charged(s["requests"]) == [("main", 0, None), ("main", 0, None)]


def test_synthetic_notices_and_requests_before_the_range_are_left_out(tmp_path):
    path = write(tmp_path / "s.jsonl", [
        prompt("old", t=NOW - 9 * 86400), reply("m0", t=NOW - 9 * 86400),
        prompt("new"), reply("m1"), reply("m2", model="<synthetic>")])
    s = trace.claude_session_requests(str(path), since=NOW - 7 * 86400)
    assert [r["prompt"] for r in s["requests"]] == [1]


# ---- the breakdown ---------------------------------------------------------------------------
@pytest.fixture
def claude_home(tmp_path):
    d = tmp_path / "claude"
    (d / "projects").mkdir(parents=True)
    return d


@pytest.fixture
def env(tmp_path, claude_home):
    return {"TOKENECONOMIZER_HOME": str(tmp_path / "home"), "CLAUDE_CONFIG_DIR": str(claude_home),
            "GIT_CEILING_DIRECTORIES": str(tmp_path), "PATH": os.environ.get("PATH", "")}


def _repo(tmp_path, name):
    r = tmp_path / name
    (r / ".git" / "info").mkdir(parents=True)
    (r / ".git" / "HEAD").write_text("ref: refs/heads/main\n")
    (r / ".git" / "config").write_text(
        f'[remote "origin"]\n\turl = https://github.com/acme/{name}.git\n')
    return str(r)


@pytest.fixture
def repo(tmp_path):
    return _repo(tmp_path, "widget")


def session_log(claude_home, cwd, sid, entries, age_s=600):
    d = os.path.join(str(claude_home), "projects", trace.claude_project_folder(cwd))
    head = {"sessionId": sid, "cwd": cwd}
    return write(os.path.join(d, f"{sid}.jsonl"), [dict(head, **e) for e in entries],
                 mtime=NOW - age_s)


def ctx_for(env, repo):
    return LiveContext.build(hosts.ClaudeCode(), repo, env)


def test_each_request_is_priced_by_its_own_model_and_charged_to_its_skill_and_agent(
        env, repo, claude_home):
    main = session_log(claude_home, repo, "s1", [
        prompt("one"), reply("m1", ("t1", "Skill", {"skill": "tdd"})), result("t1"),
        reply("m2", ("t2", "Agent", {"subagent_type": "Explore"}), model="claude-opus-5-5")])
    subagent(main, "a1", [reply("x1")], meta={"agentType": "Explore", "toolUseId": "t2"})
    out = costs.breakdown(ctx_for(env, repo), days=7, top=5, now=NOW)
    opus55 = pricing.effective_tokens(dict(USAGE, model="claude-opus-5-5"))
    assert opus55 < EFF                                    # its cache hits cost 0.05x, not 0.1x
    assert out["sessions"] == 1 and out["requests"] == 3
    assert out["effective_tokens"] == pytest.approx(2 * EFF + opus55)
    assert out["by_agent"]["main"]["effective_tokens"] == pytest.approx(EFF + opus55)
    assert out["by_agent"]["Explore"]["requests"] == 1
    assert out["by_skill"]["tdd"]["effective_tokens"] == pytest.approx(opus55 + EFF)
    assert out["by_skill"][costs.NO_SKILL]["requests"] == 1
    [top] = out["top_prompts"]
    assert top["text"] == "one" and top["subagent_requests"] == 1 and top["session"] == "s1"


def test_only_the_most_expensive_prompts_are_kept(env, repo, claude_home):
    session_log(claude_home, repo, "s1", [prompt("cheap"), reply("m1"),
                                          prompt("dear"), reply("m2"), reply("m3"), reply("m4")])
    session_log(claude_home, repo, "s2", [prompt("middle"), reply("n1"), reply("n2")])
    out = costs.breakdown(ctx_for(env, repo), days=7, top=2, now=NOW)
    assert [p["text"] for p in out["top_prompts"]] == ["dear", "middle"]


def test_logs_last_written_before_the_range_are_never_opened(env, repo, claude_home,
                                                             monkeypatch):
    session_log(claude_home, repo, "new", [prompt("one"), reply("m1")])
    old = session_log(claude_home, repo, "old", [prompt("two"), reply("m2")], age_s=30 * 86400)
    opened = []
    real = hosts.ClaudeCode.log_head
    monkeypatch.setattr(hosts.ClaudeCode, "log_head",
                        lambda self, p: opened.append(p) or real(self, p))
    read = trace.claude_session_requests
    monkeypatch.setattr(trace, "claude_session_requests",
                        lambda p, since=None: opened.append(p) or read(p, since=since))
    out = costs.breakdown(ctx_for(env, repo), days=7, top=5, now=NOW)
    assert out["sessions"] == 1 and opened and old not in opened


def test_another_repositorys_sessions_are_left_out(env, repo, claude_home, tmp_path):
    other = _repo(tmp_path, "gadget")
    session_log(claude_home, repo, "mine", [prompt("one"), reply("m1")])
    session_log(claude_home, other, "theirs", [prompt("two"), reply("m2"), reply("m3")])
    out = costs.breakdown(ctx_for(env, repo), days=7, top=5, now=NOW)
    assert out["requests"] == 1


# ---- the command -----------------------------------------------------------------------------
def _run(monkeypatch, env, argv, capsys):
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    code = cli.main(argv)
    return code, capsys.readouterr().out


def test_te_cost_prints_the_breakdown(env, repo, claude_home, monkeypatch, capsys):
    session_log(claude_home, repo, "s1", [prompt("fix the flaky test"),
                                          reply("m1", ("t1", "Skill", {"skill": "tdd"})),
                                          reply("m2")])
    code, out = _run(monkeypatch, env, ["--cwd", repo, "--host", "claude", "cost"], capsys)
    assert code == 0
    assert "2 requests" in out and "by subagent" in out and "tdd" in out
    assert "fix the flaky test" in out
    code, out = _run(monkeypatch, env, ["--cwd", repo, "--host", "claude", "cost", "--json",
                                        "--days", "3", "--top", "1"], capsys)
    doc = json.loads(out)
    assert code == 0 and doc["days"] == 3 and len(doc["top_prompts"]) == 1


def test_te_cost_says_when_nothing_ran_in_the_range(env, repo, monkeypatch, capsys):
    code, out = _run(monkeypatch, env, ["--cwd", repo, "--host", "claude", "cost"], capsys)
    assert code == 0 and "no Claude Code requests" in out


def test_te_cost_is_for_claude_code_only(env, repo, monkeypatch, capsys):
    code, out = _run(monkeypatch, env, ["--cwd", repo, "--host", "codex", "cost"], capsys)
    assert code == 1 and "not available on codex" in out


def test_te_cost_refuses_a_range_or_count_below_one(env, repo, monkeypatch, capsys):
    with pytest.raises(SystemExit):
        _run(monkeypatch, env, ["--cwd", repo, "--host", "claude", "cost", "--days", "0"], capsys)
