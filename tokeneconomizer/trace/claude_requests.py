"""Each request a Claude Code session made, and what it is charged to: the prompt whose turn it
was made in, the skill loaded when it was made, and the agent that made it (the main conversation,
or a subagent's type).

A session is its log and its subagents' logs (`<session>/subagents/agent-<id>.jsonl`). A
subagent's requests are charged to the prompt and the skill that were current when it was
spawned: Claude Code names the spawning call and the subagent's type in `agent-<id>.meta.json`
(`toolUseId`, `agentType`); without that file, the spawning call's result names the agent
(`toolUseResult.agentId`). A subagent spawned by a subagent inherits through its parent, read
first (`spawnDepth`).

A request is counted once, by message id across all of a session's files, as
`claude_session_usage` counts it: the transcript writes one entry per content block, each
repeating the message's usage, and a forked subagent replays its parent's entries. The entry that
first names a message fixes what it is charged to; the last one in the same file carries its
final usage, and a replay in another file changes nothing, not even the current skill. A skill
is current from the request after the one that loaded it (a `Skill` call, or a slash command as
the prompt) until the next prompt.

The attribution rules follow Anthropic's session-report plugin (anthropics/claude-plugins-official,
`plugins/session-report`, Apache-2.0).
"""
import json
import os
import re

from .claude import (_CLAUDE_1H, _CLAUDE_KEYS, SYNTHETIC_MODEL, _cache_write_1h, _epoch,
                     _is_local_command_caveat, _is_notification, _is_prompt,
                     claude_subagent_files)
from .jsonl import lines as _lines

MAIN_AGENT = "main"
UNNAMED_AGENT = "subagent"          # a subagent whose type neither its meta file nor its spawn names
SPAWN_TOOLS = ("Agent", "Task")
PREVIEW_CHARS = 200
_COMMAND_RE = re.compile(r"<command-name>/?([^<]+)</command-name>")
_TAG_RE = re.compile(r"<[^>]+>")


def claude_session_requests(transcript_path, since=None):
    """{"prompts": [{"text", "at"}], "requests": [row]} for a Claude Code session and its
    subagents. A row holds the four usage fields and `cache_creation_1h_input_tokens` (what
    `pricing.effective_tokens` reads), `model`, `at` (epoch seconds, or None), `agent`, `prompt`
    (an index into `prompts`, or None before the first prompt or for an unlinked subagent) and
    `skill` (or None). With `since`, a request made before it is left out; one that says no time
    is kept. `<synthetic>` notices are no requests."""
    session = _Session()
    session.read(transcript_path, MAIN_AGENT)
    for path, meta in _subagents(transcript_path):
        agent_id = os.path.basename(path)[:-len(".jsonl")].removeprefix("agent-")
        spawn = meta.get("toolUseId") or session.results.get(agent_id)
        prompt, skill, kind = session.spawns.get(spawn, (None, None, None))
        agent = meta.get("agentType") if isinstance(meta.get("agentType"), str) else None
        session.read(path, agent or kind or UNNAMED_AGENT, prompt, skill)
    rows = [r for r in session.requests.values()
            if since is None or r["at"] is None or r["at"] >= since]
    return {"prompts": session.prompts, "requests": rows}


def _subagents(transcript_path):
    """[(path, meta)] for a session's subagents, parents before the subagents they spawned."""
    found = []
    for path in claude_subagent_files(transcript_path):
        try:
            with open(path[:-len(".jsonl")] + ".meta.json", encoding="utf-8") as fh:
                meta = json.load(fh)
        except (OSError, ValueError):
            meta = {}
        meta = meta if isinstance(meta, dict) else {}
        depth = meta.get("spawnDepth")
        found.append((depth if isinstance(depth, int) and not isinstance(depth, bool) else 1,
                      path, meta))
    found.sort(key=lambda x: (x[0], x[1]))
    return [(path, meta) for _, path, meta in found]


def _text(content):
    if isinstance(content, list):
        return " ".join(b.get("text") or "" for b in content
                        if isinstance(b, dict) and b.get("type") == "text")
    return content if isinstance(content, str) else ""


def _preview(text, command):
    if command:
        return "/" + command
    text = " ".join(_TAG_RE.sub(" ", text).split())
    return text if len(text) <= PREVIEW_CHARS else text[:PREVIEW_CHARS - 3] + "..."


class _Session:
    """What reading a session's files has found so far; one session at a time."""

    def __init__(self):
        self.prompts = []
        self.requests = {}      # message id -> row
        self.made_in = {}       # message id -> the file that first wrote it
        self.spawns = {}        # spawning call's id -> (prompt, skill, subagent type)
        self.results = {}       # agent id -> spawning call's id, from the call's result
        self.caveats = set()    # local commands' caveat entries, whose child is no prompt
        self.anon = 0

    def read(self, path, agent, prompt=None, skill=None):
        for line in _lines(path):
            try:
                ev = json.loads(line)
            except ValueError:
                continue
            if not isinstance(ev, dict) or not isinstance(ev.get("message"), dict):
                continue        # a conversation entry always carries its message as an object
            if ev.get("type") == "user":
                if agent == MAIN_AGENT:
                    prompt, skill = self._user(ev, prompt, skill)
                self._link(ev)
            elif ev.get("type") == "assistant":
                skill = self._assistant(ev, path, agent, prompt, skill)

    def _user(self, ev, prompt, skill):
        if _is_local_command_caveat(ev) and isinstance(ev.get("uuid"), str):
            self.caveats.add(ev["uuid"])
        parent = ev.get("parentUuid")
        if (not _is_prompt(ev) or _is_notification(ev)
                or (isinstance(parent, str) and parent in self.caveats)):
            return prompt, skill
        text = _text((ev.get("message") or {}).get("content"))
        m = _COMMAND_RE.search(text)
        command = m.group(1).strip() if m else None
        self.prompts.append({"text": _preview(text, command), "at": _epoch(ev.get("timestamp"))})
        return len(self.prompts) - 1, command or None

    def _link(self, ev):
        res = ev.get("toolUseResult")
        content = ev["message"].get("content")
        if not (isinstance(res, dict) and isinstance(res.get("agentId"), str)
                and isinstance(content, list)):
            return
        for b in content:
            if isinstance(b, dict) and b.get("type") == "tool_result" and b.get("tool_use_id"):
                self.results[res["agentId"]] = b["tool_use_id"]

    def _assistant(self, ev, path, agent, prompt, skill):
        msg = ev["message"]
        mid = msg.get("id")
        if mid and self.made_in.setdefault(mid, path) != path:
            return skill        # a forked subagent replaying its parent: not its own calls
        usage = msg.get("usage")
        if isinstance(usage, dict) and msg.get("model") != SYNTHETIC_MODEL:
            if not mid:
                self.anon += 1
                mid = f"anon-{path}-{self.anon}"
            row = self.requests.setdefault(mid, {
                "model": msg.get("model") or None, "at": _epoch(ev.get("timestamp")),
                "agent": agent, "prompt": prompt, "skill": skill})
            row.update({k: int(usage.get(k) or 0) for k in _CLAUDE_KEYS})
            row[_CLAUDE_1H] = _cache_write_1h(usage, row)
        content = msg.get("content")
        for b in content if isinstance(content, list) else ():
            if not isinstance(b, dict) or b.get("type") != "tool_use":
                continue
            inp = b.get("input")
            inp = inp if isinstance(inp, dict) else {}
            if b.get("name") == "Skill" and isinstance(inp.get("skill"), str) \
                    and inp["skill"].strip():
                skill = inp["skill"].strip()
            elif b.get("name") in SPAWN_TOOLS and b.get("id"):
                kind = inp.get("subagent_type")
                self.spawns[b["id"]] = (prompt, skill, kind if isinstance(kind, str) and kind
                                        else None)
        return skill
