"""`te cost`: what this repository's Claude Code sessions cost over the last days, by subagent,
by skill and by prompt.

Cost is the ledger's (`accounting.effective`): fresh-input-token equivalents, each request priced
by its own model, on the labelled fallback curve where that model is in no price table. What a
request is charged to is `trace.claude_session_requests`'s reading.

Only logs last written inside the range are opened, and of those only this repository's; the
requests a log holds from before the range are left out. One session's requests are held at a
time, with the `top` most expensive prompts seen so far.
"""
import heapq
import time

from .. import trace
from ..trace.claude_requests import MAIN_AGENT
from . import accounting, history

NO_SKILL = "(none)"


def logs_in_range(ctx, since):
    """The agent's session logs last written at or after `since` that are this repository's.
    The modification time is checked before a log is opened."""
    cache = {}
    for log in ctx.host.history(ctx.env, ctx.config.history_dirs):
        if log["mtime"] < since:
            continue
        head = ctx.host.log_head(log["path"])
        if history.is_this_repository(ctx, log["folder"], head.get("cwd"), cache):
            yield log


def _charge(buckets, key, eff):
    b = buckets.setdefault(key, {"effective_tokens": 0.0, "requests": 0})
    b["effective_tokens"] += eff
    b["requests"] += 1


def breakdown(ctx, days=7, top=10, now=None):
    """The cost of the requests this repository's sessions made in the last `days` days:
    totals, `by_agent` and `by_skill` ({name: {effective_tokens, requests}}), and `top_prompts`,
    the `top` most expensive prompts, subagents' requests included, most expensive first."""
    now = time.time() if now is None else now
    since = now - days * 86400
    out = {"days": days, "since": since, "sessions": 0, "requests": 0, "effective_tokens": 0.0,
           "fallback_requests": 0, "input_tokens": 0, "cache_read_input_tokens": 0,
           "cache_creation_input_tokens": 0, "by_agent": {}, "by_skill": {}}
    heap, order = [], 0
    for log in logs_in_range(ctx, since):
        session = trace.claude_session_requests(log["path"], since=since)
        if not session["requests"]:
            continue
        out["sessions"] += 1
        prompts = {}
        for r in session["requests"]:
            eff, priced_by = accounting.effective(r)
            out["requests"] += 1
            out["effective_tokens"] += eff
            out["fallback_requests"] += priced_by == "fallback"
            for k in ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"):
                out[k] += r[k]
            _charge(out["by_agent"], r["agent"], eff)
            _charge(out["by_skill"], r["skill"] or NO_SKILL, eff)
            if r["prompt"] is not None:
                p = prompts.setdefault(r["prompt"], [0.0, 0, 0])
                p[0] += eff
                p[1] += 1
                p[2] += r["agent"] != MAIN_AGENT
        for i, (eff, n, sub) in prompts.items():
            item = (eff, -order, {"session": log["session_id"], "at": session["prompts"][i]["at"],
                                  "text": session["prompts"][i]["text"], "effective_tokens": eff,
                                  "requests": n, "subagent_requests": sub})
            order += 1
            if len(heap) < top:
                heapq.heappush(heap, item)
            elif top:
                heapq.heappushpop(heap, item)
    out["top_prompts"] = [x[2] for x in sorted(heap, reverse=True)]
    return out


def render(out, title):
    """The breakdown as `te cost` prints it."""
    total = out["effective_tokens"]
    if not out["requests"]:
        return [title, f"  no Claude Code requests in this repository in the last "
                       f"{out['days']} days"]
    fresh = (out["input_tokens"] + out["cache_read_input_tokens"]
             + out["cache_creation_input_tokens"])
    hits = f"; cache hits {out['cache_read_input_tokens'] / fresh:.1%} of input" if fresh else ""
    lines = [title, f"  total        {out['sessions']} sessions, {out['requests']} requests, "
                    f"{accounting.fmt_tokens(total)} effective tokens{hits}"]
    if out["fallback_requests"]:
        lines.append(f"  pricing      {out['fallback_requests']} of {out['requests']} requests "
                     "use the fallback curve (model not in the price table), so the total is "
                     "approximate")
    for name, key in (("by subagent", "by_agent"), ("by skill", "by_skill")):
        lines.append(f"  {name}")
        rows = sorted(out[key].items(), key=lambda kv: -kv[1]["effective_tokens"])
        width = max(len(k) for k, _ in rows)
        for k, b in rows:
            lines.append(f"    {k:<{width}}  {accounting.fmt_tokens(b['effective_tokens']):>7}  "
                         f"{b['effective_tokens'] / total if total else 0:6.1%}  "
                         f"{b['requests']} requests")
    if out["top_prompts"]:
        lines.append("  top prompts")
    for p in out["top_prompts"]:
        when = time.strftime("%Y-%m-%d %H:%M", time.localtime(p["at"])) if p["at"] else "?"
        sub = f" (+{p['subagent_requests']} by subagents)" if p["subagent_requests"] else ""
        text = p["text"] if len(p["text"]) <= 70 else p["text"][:67] + "..."
        lines.append(f"    {accounting.fmt_tokens(p['effective_tokens']):>7}  "
                     f"{p['effective_tokens'] / total if total else 0:6.1%}  {when}  "
                     f"{p['requests']} requests{sub}  {text}")
    return lines
