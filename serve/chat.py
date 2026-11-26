"""Inkling-2 chat format for the orinfer server.

- render(): the model's real Jinja chat template (chat_template.jinja shipped with the original
  checkpoint), rendered with jinja2 the way llama.cpp's own template engine renders it
  (checked token for token by tests/check_template.py against llama.cpp).
- normalize_openai() / normalize_anthropic(): API messages -> template messages, with clear errors.
- ImageLoader / prompt_segments(): image content parts (data: URLs, Anthropic base64 sources) -> engine input
  segments. The template renders each image part as <|content_image|><|unused_200054|><|end_message|>; the
  placeholder token is replaced by the image's embedding rows in the engine (as llama-server does with --mmproj).
- OutputParser: the generated token stream -> reasoning, content and tool calls.

The model's turn is a list of blocks, each closed by <|end_message|>:
    <|message_model|><|content_thinking|>...<|end_message|>
    <|message_model|><|content_text|>...<|end_message|>
    <|message_model|>NAME<|content_invoke_tool_json|>{"name":"NAME","args":{...}}<|end_message|>
and ends with <|content_model_end_sampling|> (the EOG token). The generation prompt is <|message_model|>.
"""
import base64
import binascii
import hashlib
import json
import re
import urllib.parse
import urllib.request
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


# ----------------------------------------------------------------------------- images

IMAGE_PLACEHOLDER = "<|unused_200054|>"  # what the template renders for an image part
_B64_RE = re.compile(r"^[A-Za-z0-9+/]*={0,2}$")
_B64URL_RE = re.compile(r"^[A-Za-z0-9_-]*={0,2}$")


class ImageRef:
    """One image of a request: validated base64 text, its SHA-256, and an optional per-image token cap."""

    def __init__(self, b64, raw, media_type=None, max_tokens=0):
        self.b64 = b64
        self.nbytes = len(raw)
        self.sha256 = hashlib.sha256(raw).hexdigest()
        self.media_type = media_type
        self.max_tokens = max_tokens

    def segment(self):
        im = {"data": self.b64, "sha256": self.sha256}
        if self.max_tokens:
            im["max_tokens"] = self.max_tokens
        return {"image": im}


class ImageLoader:
    """Turns API image references into ImageRefs. Remote http(s) URLs are refused unless allow_remote."""

    def __init__(self, allow_remote=False, max_bytes=20 << 20, low_detail_tokens=256, remote_timeout=15):
        self.allow_remote = allow_remote
        self.max_bytes = max_bytes
        self.low_detail_tokens = low_detail_tokens
        self.remote_timeout = remote_timeout

    def _check_size(self, n, where):
        if n == 0:
            raise BadRequest("%s: the image is empty" % where, code="invalid_image")
        if n > self.max_bytes:
            raise BadRequest("%s: the image is %.1f MB; the limit is %.0f MB" % (where, n / 1e6, self.max_bytes / 1e6), code="image_too_large")

    def from_base64(self, data, where, media_type=None, max_tokens=0):
        if not isinstance(data, str):
            raise BadRequest("%s: image data must be a base64 string" % where, code="invalid_image")
        b64 = "".join(data.split())
        if len(b64) * 3 // 4 > self.max_bytes + 3:
            self._check_size(len(b64) * 3 // 4, where)
        try:
            if _B64_RE.match(b64):
                raw = base64.b64decode(b64 + "=" * (-len(b64) % 4), validate=True)
            elif _B64URL_RE.match(b64):
                raw = base64.urlsafe_b64decode(b64 + "=" * (-len(b64) % 4))
            else:
                raise ValueError("bad character")
        except (binascii.Error, ValueError):
            raise BadRequest("%s: the image data is not valid base64" % where, code="invalid_image")
        self._check_size(len(raw), where)
        if media_type and not str(media_type).lower().startswith("image/"):
            raise BadRequest("%s: media type %r is not an image" % (where, media_type), code="invalid_image")
        return ImageRef(b64, raw, media_type, max_tokens)

    def from_url(self, url, where, detail=None):
        if not isinstance(url, str) or not url:
            raise BadRequest("%s: image_url needs a 'url' string" % where, code="invalid_image")
        max_tokens = self.low_detail_tokens if detail == "low" else 0
        if url.startswith("data:"):
            head, sep, data = url[5:].partition(",")
            if not sep:
                raise BadRequest("%s: malformed data: URL (no comma)" % where, code="invalid_image")
            params = head.split(";")
            media = params[0] or None
            if "base64" in [p.strip().lower() for p in params[1:]]:
                return self.from_base64(data, where, media, max_tokens)
            raw = urllib.parse.unquote_to_bytes(data)
            self._check_size(len(raw), where)
            return ImageRef(base64.b64encode(raw).decode("ascii"), raw, media, max_tokens)
        scheme = url.split(":", 1)[0].lower() if ":" in url else ""
        if scheme in ("http", "https"):
            if not self.allow_remote:
                raise BadRequest("%s: this server does not fetch remote image URLs; send the image inline as a data: URL with base64 "
                                 "content (data:image/png;base64,...). The operator can enable fetching with "
                                 "\"allow_remote_images\": true in serve/orinfer.json." % where, code="remote_image_url_disabled")
            return self._fetch(url, where, max_tokens)
        raise BadRequest("%s: unsupported image URL scheme %r (use a data: URL with base64 content)" % (where, scheme or url[:16]),
                         code="invalid_image")

    def _fetch(self, url, where, max_tokens):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "orinfer-serve"})
            with urllib.request.urlopen(req, timeout=self.remote_timeout) as r:
                raw = r.read(self.max_bytes + 1)
                media = r.headers.get_content_type()
        except Exception as e:  # noqa: BLE001 -- any fetch failure is the client's problem
            raise BadRequest("%s: could not fetch the image URL: %s" % (where, e), code="invalid_image")
        self._check_size(len(raw), where)
        return ImageRef(base64.b64encode(raw).decode("ascii"), raw, media, max_tokens)

    def from_anthropic(self, source, where):
        if not isinstance(source, dict):
            raise BadRequest("%s: image block needs a 'source' object" % where, code="invalid_image")
        st = source.get("type")
        if st == "base64":
            return self.from_base64(source.get("data"), where, source.get("media_type"))
        if st == "url":
            return self.from_url(source.get("url"), where)
        raise BadRequest("%s: image source type %r is not supported (use 'base64')" % (where, st), code="invalid_image")


def _image_part(part, where, loader):
    if loader is None:
        raise BadRequest("image input is disabled on this server", code="unsupported_content")
    t = part.get("type")
    if t == "image" and isinstance(part.get("source"), dict):
        ref = loader.from_anthropic(part["source"], where)
    else:
        iu = part.get("image_url", part.get("url"))
        detail = part.get("detail")
        if isinstance(iu, dict):
            detail = iu.get("detail", detail)
            iu = iu.get("url")
        ref = loader.from_url(iu, where, detail)
    return {"type": "image", "image": ref}


def collect_images(messages):
    """The ImageRefs of template messages, in the order the template renders them."""
    out = []
    for m in messages:
        c = m.get("content")
        if isinstance(c, list):
            out += [p["image"] for p in c if isinstance(p, dict) and p.get("type") == "image" and "image" in p]
    return out


def prompt_segments(prompt, images):
    """A rendered prompt with image placeholders -> engine input segments [{"text"}, {"image"}, ...]."""
    pieces = prompt.split(IMAGE_PLACEHOLDER)
    if len(pieces) - 1 != len(images):
        raise BadRequest("the message text contains the reserved image placeholder %s" % IMAGE_PLACEHOLDER)
    segs = []
    for i, txt in enumerate(pieces):
        if txt:
            segs.append({"text": txt})
        if i < len(images):
            segs.append(images[i].segment())
    return segs


def _text_parts(content, where, loader=None):
    """Content (string or list of parts) -> string or list of parts ({"type":"text"} / {"type":"image"})."""
    if content is None or isinstance(content, str):
        return content
    if not isinstance(content, list):
        raise BadRequest("%s: content must be a string or an array of content parts" % where)
    out = []
    for j, part in enumerate(content):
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
            out.append(_image_part(part, "%s.content[%d]" % (where, j), loader))
        elif t in ("input_audio", "audio", "audio_url"):
            raise BadRequest("audio input is not supported", code="unsupported_content")
        else:
            raise BadRequest("%s: unsupported content part type %r" % (where, t))
    # one text part is the same as a plain string; several stay separate parts (the template renders one
    # block per part, as llama.cpp does)
    if len(out) == 1 and out[0]["type"] == "text":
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


def normalize_openai(messages, loader=None):
    """OpenAI chat messages -> template messages (image parts carry an ImageRef under "image")."""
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
        content = _text_parts(m.get("content"), where, loader)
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


def _join_parts(parts):
    """Anthropic user blocks -> a string (text only: blocks joined by blank lines, as before) or a part list."""
    if not any(p["type"] == "image" for p in parts):
        return "\n\n".join(p["text"] for p in parts)
    out = []
    for p in parts:
        if p["type"] == "text" and out and out[-1]["type"] == "text":
            out[-1] = {"type": "text", "text": out[-1]["text"] + "\n\n" + p["text"]}
        else:
            out.append(p)
    return out


def normalize_anthropic(body, loader=None):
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
            parts = []
            for j, b in enumerate(content):
                if not isinstance(b, dict):
                    raise BadRequest("%s: content blocks must be objects" % where)
                t = b.get("type")
                bw = "%s.content[%d]" % (where, j)
                if t == "text":
                    parts.append({"type": "text", "text": b.get("text", "")})
                elif t == "image":
                    parts.append(_image_part(b, bw, loader))
                elif t == "tool_result":
                    if parts:
                        msgs.append({"role": "user", "content": _join_parts(parts)})
                        parts = []
                    rc = b.get("content", "")
                    if isinstance(rc, list):
                        tparts = []
                        for k, x in enumerate(rc):
                            if isinstance(x, dict) and x.get("type") == "image":
                                tparts.append(_image_part(x, "%s.content[%d]" % (bw, k), loader))
                            elif isinstance(x, dict) and x.get("type") == "text":
                                tparts.append({"type": "text", "text": x.get("text", "")})
                        rc = _join_parts(tparts)
                    if b.get("is_error"):
                        rc = ("Error: " + rc) if isinstance(rc, str) else [{"type": "text", "text": "Error:"}] + rc
                    msgs.append({"role": "tool", "tool_call_id": str(b.get("tool_use_id", "")), "content": rc if isinstance(rc, list) else str(rc)})
                elif t == "document":
                    raise BadRequest("document blocks are not supported", code="unsupported_content")
                else:
                    raise BadRequest("%s: unsupported block type %r" % (where, t))
            if parts:
                msgs.append({"role": "user", "content": _join_parts(parts)})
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
