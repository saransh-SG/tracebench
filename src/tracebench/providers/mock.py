"""A scripted, fully deterministic provider.

This exists so the harness can be demonstrated, tested and reasoned about
with no API key and no network. A mock script is an ordered list of rules;
the first rule whose ``when`` clause matches the conversation so far wins.

It is also how a regression is *staged* for a demo: ship two scripts that
differ the way a prompt edit would, and the harness's job is to tell you
exactly which case changed behaviour.

Flakiness is modelled deterministically. A rule may restrict itself to
particular sample indices, so "fails one run in three" is reproducible
rather than something you have to catch in the wild.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from ..matchers import MISSING, dotted_get
from ..models import ToolCall
from .base import CompletionRequest, CompletionResponse, Provider, ProviderError, estimate_usage


class MockScriptError(ValueError):
    """A malformed mock script."""


_WHEN_KEYS = {
    "turn",
    "prompt_contains",
    "prompt_matches",
    "after_tool",
    "tools_called",
    "tool_count",
    "sample",
    "last_result_has",
}
_RESPOND_KEYS = {"text", "tool_calls", "stop_reason"}


@dataclass
class _Rule:
    when: dict[str, Any] = field(default_factory=dict)
    respond: dict[str, Any] = field(default_factory=dict)
    label: str = ""


@dataclass
class _Situation:
    """Everything a rule is allowed to look at."""

    prompt: str
    turn: int
    tools_called: list[str]
    last_tool: str
    last_result: Any
    sample: int


class MockProvider(Provider):
    name = "mock"

    def __init__(self, rules: list[_Rule], model: str = "mock", script_name: str = ""):
        self.rules = rules
        self.model = model
        self.script_name = script_name
        self.calls_served = 0
        self._fingerprint = hashlib.sha256(
            json.dumps(
                [{"when": r.when, "respond": r.respond} for r in rules],
                sort_keys=True,
                default=str,
            ).encode()
        ).hexdigest()[:16]

    @property
    def fingerprint(self) -> str:
        """The rules themselves. Editing a script must invalidate its cache."""
        return self._fingerprint

    # --- loading -------------------------------------------------------

    @staticmethod
    def from_file(path: str | Path, model: str = "") -> "MockProvider":
        p = Path(path)
        if not p.is_file():
            raise MockScriptError(f"mock script not found: {p}")
        try:
            raw = yaml.safe_load(p.read_text(encoding="utf-8"))
        except yaml.YAMLError as exc:
            raise MockScriptError(f"{p}: invalid YAML: {exc}") from exc
        return MockProvider.from_dict(raw, model=model, script_name=p.name)

    @staticmethod
    def from_dict(raw: Any, model: str = "", script_name: str = "") -> "MockProvider":
        if not isinstance(raw, dict):
            raise MockScriptError("a mock script must be a mapping")
        unknown = sorted(set(raw) - {"model", "rules"})
        if unknown:
            raise MockScriptError(f"unknown key(s) in mock script: {unknown}")
        rules_raw = raw.get("rules")
        if not isinstance(rules_raw, list) or not rules_raw:
            raise MockScriptError("a mock script needs a non-empty 'rules' list")
        rules: list[_Rule] = []
        for i, r in enumerate(rules_raw):
            where = f"rules[{i}]"
            if not isinstance(r, dict):
                raise MockScriptError(f"{where}: must be a mapping")
            unknown = sorted(set(r) - {"when", "respond", "label"})
            if unknown:
                raise MockScriptError(f"{where}: unknown key(s) {unknown}")
            when = r.get("when") or {}
            if not isinstance(when, dict):
                raise MockScriptError(f"{where}.when: must be a mapping")
            bad = sorted(set(when) - _WHEN_KEYS)
            if bad:
                raise MockScriptError(f"{where}.when: unknown condition(s) {bad}; allowed: {sorted(_WHEN_KEYS)}")
            respond = r.get("respond") or {}
            if not isinstance(respond, dict):
                raise MockScriptError(f"{where}.respond: must be a mapping")
            bad = sorted(set(respond) - _RESPOND_KEYS)
            if bad:
                raise MockScriptError(f"{where}.respond: unknown key(s) {bad}; allowed: {sorted(_RESPOND_KEYS)}")
            if not respond.get("text") and not respond.get("tool_calls"):
                raise MockScriptError(f"{where}.respond: needs 'text' or 'tool_calls'")
            calls = respond.get("tool_calls") or []
            if not isinstance(calls, list):
                raise MockScriptError(f"{where}.respond.tool_calls: must be a list")
            for j, c in enumerate(calls):
                if not isinstance(c, dict) or not c.get("name"):
                    raise MockScriptError(f"{where}.respond.tool_calls[{j}]: needs a 'name'")
            rules.append(_Rule(when=when, respond=respond, label=str(r.get("label") or f"rule {i}")))
        return MockProvider(rules, model=model or str(raw.get("model") or "mock"), script_name=script_name)

    # --- serving -------------------------------------------------------

    def complete(self, request: CompletionRequest) -> CompletionResponse:
        situation = self._read_situation(request)
        for rule in self.rules:
            if self._matches(rule.when, situation):
                self.calls_served += 1
                return self._render(rule, situation, request)
        raise ProviderError(
            f"mock script {self.script_name or '<inline>'} has no rule for turn "
            f"{situation.turn} after tool {situation.last_tool!r}; add a fallback rule with an empty 'when'"
        )

    def _read_situation(self, request: CompletionRequest) -> _Situation:
        prompt = ""
        for m in request.messages:
            if m.get("role") == "user" and m.get("text"):
                prompt = str(m["text"])
                break
        tools_called: list[str] = []
        last_result: Any = None
        turn = 0
        for m in request.messages:
            if m.get("role") == "assistant":
                turn += 1
                for c in m.get("tool_calls") or []:
                    tools_called.append(c.get("name", "") if isinstance(c, dict) else c.name)
            for r in m.get("tool_results") or []:
                last_result = r.get("content") if isinstance(r, dict) else r.content
        # Tags are plain indices for agent samples ("2") and prefixed for judge
        # votes ("judge-2"). Reading the trailing integer covers both, so a
        # script can model a split jury as well as a flaky agent.
        found = re.search(r"(\d+)$", str(request.sample_tag or ""))
        sample = int(found.group(1)) if found else 0
        return _Situation(
            prompt=prompt,
            turn=turn,
            tools_called=tools_called,
            last_tool=tools_called[-1] if tools_called else "",
            last_result=last_result,
            sample=sample,
        )

    @staticmethod
    def _matches(when: dict, s: _Situation) -> bool:
        if "turn" in when and int(when["turn"]) != s.turn:
            return False
        if "sample" in when:
            want = when["sample"]
            allowed = want if isinstance(want, list) else [want]
            if s.sample not in [int(x) for x in allowed]:
                return False
        if "prompt_contains" in when:
            needles = when["prompt_contains"]
            needles = needles if isinstance(needles, list) else [needles]
            low = s.prompt.casefold()
            if not all(str(n).casefold() in low for n in needles):
                return False
        if "prompt_matches" in when:
            try:
                if not re.search(str(when["prompt_matches"]), s.prompt, re.IGNORECASE):
                    return False
            except re.error as exc:
                raise MockScriptError(f"bad regex in 'prompt_matches': {exc}") from exc
        if "after_tool" in when and str(when["after_tool"]) != s.last_tool:
            return False
        if "tools_called" in when:
            want = when["tools_called"]
            want = want if isinstance(want, list) else [want]
            if not all(str(t) in s.tools_called for t in want):
                return False
        if "tool_count" in when and int(when["tool_count"]) != len(s.tools_called):
            return False
        if "last_result_has" in when:
            if dotted_get(s.last_result, str(when["last_result_has"])) is MISSING:
                return False
        return True

    def _render(self, rule: _Rule, s: _Situation, request: CompletionRequest) -> CompletionResponse:
        calls: list[ToolCall] = []
        for i, spec in enumerate(rule.respond.get("tool_calls") or []):
            args = self._resolve(spec.get("args") or {}, s)
            calls.append(ToolCall(name=spec["name"], args=args, id=f"mock_{s.turn}_{i}"))
        text = str(rule.respond.get("text") or "")
        stop = rule.respond.get("stop_reason") or ("tool_use" if calls else "end_turn")
        return CompletionResponse(
            text=text,
            tool_calls=calls,
            stop_reason=stop,
            usage=estimate_usage(request, text, calls),
            meta={"rule": rule.label, "script": self.script_name, "model": self.model},
        )

    def _resolve(self, args: Any, s: _Situation) -> Any:
        """Expand ``{from_last_result: path}`` references inside call arguments."""
        if isinstance(args, dict):
            if set(args) == {"from_last_result"}:
                value = dotted_get(s.last_result, str(args["from_last_result"]))
                if value is MISSING:
                    raise ProviderError(
                        f"mock script referenced {args['from_last_result']!r} in the last tool "
                        f"result, which is not there; got: {s.last_result!r}"
                    )
                return value
            return {k: self._resolve(v, s) for k, v in args.items()}
        if isinstance(args, list):
            return [self._resolve(v, s) for v in args]
        return args
