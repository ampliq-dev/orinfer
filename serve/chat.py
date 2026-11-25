"""Inkling-2 chat format for the orinfer server.

- render(): the model's real Jinja chat template (chat_template.jinja shipped with the original
  checkpoint), rendered with jinja2 the way llama.cpp's own template engine renders it
  (checked token for token by tests/check_template.py against llama.cpp).
- normalize_openai() / normalize_anthropic(): API messages -> template messages, with clear errors.
- OutputParser: the generated token stream -> reasoning, content and tool calls.

The model's turn is a list of blocks, each closed by <|end_message|>:
    <|message_model|><|content_thinking|>...<|end_message|>
    <|message_model|><|content_text|>...<|end_message|>
    <|message_model|>NAME<|content_invoke_tool_json|>{"name":"NAME","args":{...}}<|end_message|>
and ends with <|content_model_end_sampling|> (the EOG token). The generation prompt is <|message_model|>.
"""
import json
import uuid

import jinja2
from jinja2 import nodes
from jinja2.ext import Extension

HEADER = "<|message_model|>"
THINK = "<|content_thinking|>"
TEXT = "<|content_text|>"
TOOL_JSON = "<|content_invoke_tool_json|>"
END = "<|end_message|>"
EOS = "<|content_model_end_sampling|>"

EFFORT_NAMES = ("none", "minimal", "low", "medium", "high", "xhigh", "max")


class BadRequest(Exception):
    """A client error; the message is returned to the client with HTTP 400."""

    def __init__(self, message, code="invalid_request_error", param=None):
        super().__init__(message)
        self.code = code
        self.param = param


class _TemplateError(Exception):
    pass


class _GenerationExt(Extension):
    """{% generation %}...{% endgeneration %} (a transformers extension): renders its body unchanged."""

    tags = {"generation"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
        return nodes.Scope(body).set_lineno(lineno)


def _raise(msg):
    raise _TemplateError(msg)


def _tojson(value, indent=None, separators=None, sort_keys=False, ensure_ascii=False):
    return json.dumps(value, indent=indent, separators=separators, sort_keys=sort_keys, ensure_ascii=ensure_ascii)


class ChatTemplate:
    def __init__(self, path):
        with open(path, encoding="utf-8") as f:
            src = f.read()
        env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True, extensions=[_GenerationExt, "jinja2.ext.loopcontrols"])
        env.filters["tojson"] = _tojson
        env.globals["raise_exception"] = _raise
        self.template = env.from_string(src)
        self.path = path

    def render(self, messages, tools=None, reasoning_effort=None, add_generation_prompt=True):
        kw = {"messages": messages, "add_generation_prompt": add_generation_prompt}
        if tools:
            kw["tools"] = tools
        if reasoning_effort is not None:
            kw["reasoning_effort"] = reasoning_effort
        try:
            return self.template.render(**kw)
        except _TemplateError as e:
            raise BadRequest(str(e))


# ----------------------------------------------------------------------------- request normalization

def parse_effort(v):
    """reasoning_effort: a name from the template's map or a number in [0, 0.99]; None = template default."""
    if v is None:
        return None
    if isinstance(v, bool):
        raise BadRequest("reasoning_effort must be a string or a number", param="reasoning_effort")
    if isinstance(v, (int, float)):
        if not 0.0 <= float(v) <= 0.99:
            raise BadRequest("reasoning_effort must be in [0.0, 0.99]", param="reasoning_effort")
        return float(v)
    if isinstance(v, str):
        s = v.strip()
        if s in EFFORT_NAMES:
            return s
        try:
            return parse_effort(float(s))
        except ValueError:
            pass
    raise BadRequest("reasoning_effort must be one of %s or a number in [0, 0.99]" % ", ".join(EFFORT_NAMES), param="reasoning_effort")


def _image_error():
    return BadRequest("image input is not supported yet: the orinfer engine has no vision path in this build", code="unsupported_content")


def _text_parts(content, where):
    """Content (string or list of parts) -> string or list of {"type":"text","text":...}; images rejected."""
    if content is None or isinstance(content, str):
        return content
    if not isinstance(content, list):
        raise BadRequest("%s: content must be a string or an array of content parts" % where)
    out = []
    for part in content:
        if isinstance(part, str):
            out.append({"type": "text", "text": part})
            continue
        if not isinstance(part, dict):
            raise BadRequest("%s: content parts must be objects" % where)
        t = part.get("type", "text")
        if t in ("text", "input_text"):
            txt = part.get("text", "")
            if not isinstance(txt, str):
                raise BadRequest("%s: text part must have a string 'text'" % where)
            out.append({"type": "text", "text": txt})
        elif t in ("image", "image_url", "input_image"):
            raise _image_error()
        elif t in ("input_audio", "audio", "audio_url"):
            raise BadRequest("audio input is not supported", code="unsupported_content")
        else:
            raise BadRequest("%s: unsupported content part type %r" % (where, t))
    # one text part is the same as a plain string; several stay separate parts (the template renders one
    # block per part, as llama.cpp does)
    if len(out) == 1:
        return out[0]["text"]
    return out if out else ""


def _parse_args(args, where):
    if args is None or args == "":
        return {}
    if isinstance(args, dict):
        return args
    if isinstance(args, str):
        try:
            v = json.loads(args)
        except ValueError:
            raise BadRequest("%s: tool call arguments are not valid JSON" % where)
        if not isinstance(v, dict):
            raise BadRequest("%s: tool call arguments must be a JSON object" % where)
        return v
    raise BadRequest("%s: tool call arguments must be a JSON object or a JSON string" % where)


def normalize_tools(tools):
    if tools is None:
        return None
    if not isinstance(tools, list):
        raise BadRequest("'tools' must be an array", param="tools")
    out = []
    for i, t in enumerate(tools):
        if not isinstance(t, dict):
            raise BadRequest("tools[%d] must be an object" % i, param="tools")
        fn = t.get("function", t)
        if not isinstance(fn, dict) or not isinstance(fn.get("name"), str) or not fn["name"]:
            raise BadRequest("tools[%d] needs a function name" % i, param="tools")
        params = fn.get("parameters") or {}
        if not isinstance(params, dict):
            raise BadRequest("tools[%d].parameters must be an object" % i, param="tools")
        out.append({"type": "function", "function": {"name": fn["name"], "description": fn.get("description") or "",
                                                     "parameters": params}})
    return out or None


def normalize_openai(messages):
    """OpenAI chat messages -> template messages."""
    if not isinstance(messages, list) or not messages:
        raise BadRequest("'messages' must be a non-empty array", param="messages")
    out = []
    for i, m in enumerate(messages):
        where = "messages[%d]" % i
        if not isinstance(m, dict):
            raise BadRequest("%s must be an object" % where, param="messages")
        role = m.get("role")
        if role == "developer":
            role = "system"
        if role not in ("system", "user", "assistant", "tool"):
            raise BadRequest("%s: unknown role %r" % (where, role), param="messages")
        msg = {"role": role}
        content = _text_parts(m.get("content"), where)
        msg["content"] = content if content is not None else ""
        if role == "assistant":
            rc = m.get("reasoning_content", m.get("reasoning"))
            if rc:
                if not isinstance(rc, str):
                    raise BadRequest("%s: reasoning_content must be a string" % where)
                msg["reasoning_content"] = rc
            tcs = m.get("tool_calls")
            if tcs:
                if not isinstance(tcs, list):
                    raise BadRequest("%s: tool_calls must be an array" % where)
                calls = []
                for j, tc in enumerate(tcs):
                    fn = tc.get("function") if isinstance(tc, dict) else None
                    if not isinstance(fn, dict) or not isinstance(fn.get("name"), str):
                        raise BadRequest("%s.tool_calls[%d] needs function.name" % (where, j))
                    calls.append({"id": tc.get("id") or "", "type": "function",
                                  "function": {"name": fn["name"], "arguments": _parse_args(fn.get("arguments"), where)}})
                msg["tool_calls"] = calls
        if role == "tool":
            if m.get("tool_call_id"):
                msg["tool_call_id"] = str(m["tool_call_id"])
            if m.get("name"):
                msg["name"] = str(m["name"])
        if role == "assistant" and m.get("name"):
            msg["name"] = str(m["name"])
        out.append(msg)
    return out


def normalize_anthropic(body):
    """Anthropic /v1/messages body -> (template messages, tools)."""
    msgs = []
    system = body.get("system")
    if system:
        if isinstance(system, list):
            system = "\n\n".join(b.get("text", "") for b in system if isinstance(b, dict) and b.get("type") == "text")
        if not isinstance(system, str):
            raise BadRequest("'system' must be a string or an array of text blocks", param="system")
        msgs.append({"role": "system", "content": system})
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise BadRequest("'messages' must be a non-empty array", param="messages")
    for i, m in enumerate(messages):
        where = "messages[%d]" % i
        if not isinstance(m, dict) or m.get("role") not in ("user", "assistant"):
            raise BadRequest("%s: role must be 'user' or 'assistant'" % where, param="messages")
        content = m.get("content")
        if isinstance(content, str):
            msgs.append({"role": m["role"], "content": content})
            continue
        if not isinstance(content, list):
            raise BadRequest("%s: content must be a string or an array of blocks" % where)
        if m["role"] == "user":
            texts = []
            for b in content:
                if not isinstance(b, dict):
                    raise BadRequest("%s: content blocks must be objects" % where)
                t = b.get("type")
                if t == "text":
                    texts.append(b.get("text", ""))
                elif t == "tool_result":
                    if texts:
                        msgs.append({"role": "user", "content": "\n\n".join(texts)})
                        texts = []
                    rc = b.get("content", "")
                    if isinstance(rc, list):
                        parts = []
                        for x in rc:
                            if isinstance(x, dict) and x.get("type") == "image":
                                raise _image_error()
                            if isinstance(x, dict) and x.get("type") == "text":
                                parts.append(x.get("text", ""))
                        rc = "\n\n".join(parts)
                    if b.get("is_error"):
                        rc = "Error: " + str(rc)
                    msgs.append({"role": "tool", "tool_call_id": str(b.get("tool_use_id", "")), "content": str(rc)})
                elif t in ("image", "document"):
                    raise _image_error() if t == "image" else BadRequest("document blocks are not supported", code="unsupported_content")
                else:
                    raise BadRequest("%s: unsupported block type %r" % (where, t))
            if texts:
                msgs.append({"role": "user", "content": "\n\n".join(texts)})
        else:
            a = {"role": "assistant", "content": ""}
            texts, calls = [], []
            for b in content:
                if not isinstance(b, dict):
                    raise BadRequest("%s: content blocks must be objects" % where)
                t = b.get("type")
                if t == "text":
                    texts.append(b.get("text", ""))
                elif t == "thinking":
                    if b.get("thinking"):
                        a["reasoning_content"] = b["thinking"]
                elif t == "redacted_thinking":
                    pass
                elif t == "tool_use":
                    inp = b.get("input") or {}
                    if not isinstance(inp, dict):
                        raise BadRequest("%s: tool_use input must be an object" % where)
                    calls.append({"id": str(b.get("id", "")), "type": "function", "function": {"name": str(b.get("name", "")), "arguments": inp}})
                else:
                    raise BadRequest("%s: unsupported block type %r" % (where, t))
            a["content"] = "\n\n".join(texts)
            if calls:
                a["tool_calls"] = calls
            msgs.append(a)
    tools = None
    if body.get("tools"):
        if not isinstance(body["tools"], list):
            raise BadRequest("'tools' must be an array", param="tools")
        tools = []
        for i, t in enumerate(body["tools"]):
            if not isinstance(t, dict) or not isinstance(t.get("name"), str):
                raise BadRequest("tools[%d] needs a name" % i, param="tools")
            tools.append({"type": "function", "function": {"name": t["name"], "description": t.get("description") or "",
                                                           "parameters": t.get("input_schema") or {}}})
    return msgs, tools


# ----------------------------------------------------------------------------- output parsing

class StopMatcher:
    """Holds back text that could be the start of a stop sequence; never releases text past a stop."""

    def __init__(self, stops):
        self.stops = [s for s in (stops or []) if s]
        self.buf = ""
        self.hit = False
        self.matched = None

    def feed(self, text):
        if self.hit:
            return ""
        if not self.stops:
            return text
        self.buf += text
        cut = None
        for s in self.stops:
            k = self.buf.find(s)
            if k >= 0 and (cut is None or k < cut):
                cut, self.matched = k, s
        if cut is not None:
            out, self.buf, self.hit = self.buf[:cut], "", True
            return out
        hold = 0
        for s in self.stops:
            for n in range(min(len(s) - 1, len(self.buf)), 0, -1):
                if self.buf.endswith(s[:n]):
                    hold = max(hold, n)
                    break
        out = self.buf[:len(self.buf) - hold]
        self.buf = self.buf[len(self.buf) - hold:]
        return out

    def flush(self):
        out, self.buf = ("" if self.hit else self.buf), ""
        return out


class OutputParser:
    """Feeds generated (token text, is_special) pairs; returns a list of events:
    ("reasoning", text) | ("content", text) | ("tool_call", {"id","name","arguments"}) | ("stop",) when a
    content stop sequence matched (the caller cancels the generation)."""

    def __init__(self, stops=None, tools_enabled=False):
        self.mode = "content_start"  # the prompt ends with <|message_model|>: a block's marker comes next
        self.header = ""
        self.tool_buf = ""
        self.tools_enabled = tools_enabled
        self.stop = StopMatcher(stops)
        self.reasoning_tokens = 0
        self.content = ""
        self.reasoning = ""
        self.tool_calls = []
        self.stopped = False

    def _content(self, text, ev):
        out = self.stop.feed(text)
        if out:
            self.content += out
            ev.append(("content", out))
        if self.stop.hit and not self.stopped:
            self.stopped = True
            ev.append(("stop",))

    def feed_event(self, ev):
        """A 'tok' event from the engine. The final (EOG) token carries no text of its own."""
        if ev.get("final"):
            return self.feed(ev["s"], False) if ev.get("s") else []
        return self.feed(ev["s"], ev.get("sp", False))

    def feed(self, text, special):
        ev = []
        if self.stopped:
            return ev
        if special:
            if text == THINK:
                self.mode = "reasoning"
            elif text == TEXT:
                self.mode = "content"
            elif text == TOOL_JSON:
                self.mode = "tool"
                self.tool_buf = ""
            elif text == END:
                if self.mode == "tool":
                    self._finish_tool(ev)
                self.mode = "between"
            elif text == HEADER:
                self.mode = "content_start"
                self.header = ""
            elif text == EOS:
                pass
            else:  # other control tokens: keep them visible where they occur
                self._route(text, ev)
            return ev
        self._route(text, ev)
        return ev

    def _route(self, text, ev):
        if self.mode == "reasoning":
            self.reasoning_tokens += 1
            self.reasoning += text
            ev.append(("reasoning", text))
        elif self.mode == "content":
            self._content(text, ev)
        elif self.mode == "tool":
            self.tool_buf += text
        elif self.mode == "content_start":
            self.header += text  # a tool name before <|content_invoke_tool_json|>
        else:  # text outside any block: show it as content rather than lose it
            self._content(text, ev)

    def _finish_tool(self, ev):
        raw = self.tool_buf
        name = self.header.strip()
        args = None
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict):
                name = obj.get("name") or name
                args = obj.get("args", obj.get("arguments", {}))
        except ValueError:
            obj = None
        if self.tools_enabled and isinstance(args, dict) and name:
            call = {"id": "call_" + uuid.uuid4().hex[:24], "name": name, "arguments": json.dumps(args, ensure_ascii=False)}
            self.tool_calls.append(call)
            ev.append(("tool_call", call))
        else:  # not parseable (or tools not offered): surface the raw block as content
            self._content(raw, ev)
        self.header = ""

    def finish(self):
        """End of generation: flush held-back text (a dangling header counts as content)."""
        ev = []
        if self.mode == "content_start" and self.header and not self.stopped:
            self._content(self.header, ev)
            self.header = ""
        if self.mode == "tool" and self.tool_buf and not self.stopped:
            self._content(self.tool_buf, ev)
        tail = self.stop.flush()
        if tail:
            self.content += tail
            ev.append(("content", tail))
        return ev
