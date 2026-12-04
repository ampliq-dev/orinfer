"""Qwen4-35B-A3B chat format for the orinfer HTTP server (the "qwen4" model profile).

Written for the server of branch gigachat4-serve (/data/orinfer-gserve/serve) without changing it: this module
registers itself in profiles.PROFILES when imported (run_server.py imports it before starting server.py). Adapted from
tools/orn/serve/ornith.py (same tokenizer family, same tool-call format).

Prompt: the publisher's chat_template.jinja (copied here as Qwen4.jinja), rendered with the server's jinja environment
(chat.ChatTemplate). The template always opens with a system turn that states the reasoning effort; for one user turn:

    <|im_start|>system\\nReasoning effort is set to {effort}.<|im_end|>\\n[<|im_start|>system\\n{system}<|im_end|>\\n]
    <|im_start|>user\\n{text}<|im_end|>\\n<|im_start|>assistant\\n<think>
    effort "off": ... <|im_start|>assistant\\n<think></think>

Efforts of the template: xhigh, high (default), low, off. API values map onto them: reasoning_effort none -> off,
minimal / low -> low, medium / high -> high, xhigh / max -> xhigh (numbers: 0 -> off, < 0.34 low, < 0.67 high, else
xhigh); chat_template_kwargs.enable_thinking false -> off; Anthropic thinking disabled -> off.

No BOS. Past assistant turns are rendered as <think>{reasoning}</think>{content}<|im_end|> (both trimmed). A turn ends
with <|im_end|> (248046, end of generation); the profile also sends it as a stop id.

Output (after the generation prompt):
    reasoning on:   {reasoning}</think>{content}[<tool_call>...]
    reasoning off:  {content}[<tool_call>...]
Tool calls (Qwen3 XML): <tool_call>\\n<function=NAME>\\n<parameter=ARG>\\nVALUE\\n</parameter>\\n...</function>\\n</tool_call>

Images (engine started with --mmproj): a message whose content holds image parts is flattened as llama-server does
with --mmproj (common/chat.cpp: text parts joined by a newline, none next to an image), every image part becoming
<|vision_start|>{placeholder}<|vision_end|> (mtmd's img_beg / img_end for this projector); the server splits the
rendered prompt at the placeholder (chat.prompt_segments) and the engine puts the image's embedding rows there.
"""
import json
import os
import re
import uuid

import chat
import profiles
from chat import BadRequest

IM_START, IM_END = "<|im_start|>", "<|im_end|>"
THINK_S, THINK_E = "<think>", "</think>"
TC_S, TC_E = "<tool_call>", "</tool_call>"
GEN = IM_START + "assistant\n"
IM_END_ID, ENDOFTEXT_ID = 248046, 248044
VOCAB = 248320

TEMPLATE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Qwen4.jinja")
EFFORTS = ("off", "low", "high", "xhigh")


class Qwen4Template(chat.ChatTemplate):
    def render_vars(self, **kw):
        try:
            return self.template.render(**kw)
        except chat._TemplateError as e:
            raise BadRequest(str(e))
        except Exception as e:  # noqa: BLE001
            raise BadRequest("the chat template could not render this conversation: %s" % e)


# ----------------------------------------------------------------------------- reasoning effort

def _switch(v, name):
    if v is None:
        return None
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)) and v in (0, 1):
        return bool(v)
    raise BadRequest("chat_template_kwargs.%s must be true or false (got %s)" % (name, json.dumps(v)), param="chat_template_kwargs")


_NAMES = {"none": "off", "minimal": "low", "low": "low", "medium": "high", "high": "high", "xhigh": "xhigh", "max": "xhigh"}


def _effort(v):
    """An API reasoning_effort value -> a template effort, None when absent."""
    if v is None:
        return None
    if isinstance(v, str) and v.strip() == "off":
        return "off"
    e = chat.parse_effort(v)
    if e is None:
        return None
    if isinstance(e, float):
        return "off" if e == 0.0 else "low" if e < 0.34 else "high" if e < 0.67 else "xhigh"
    return _NAMES[e]


def resolve_reasoning(body, defaults, anthropic=False):
    """A template effort (off | low | high | xhigh). Precedence: chat_template_kwargs.enable_thinking false (off),
    reasoning_effort (body, then chat_template_kwargs), Anthropic thinking.type, config defaults, the template default
    (high)."""
    kw = body.get("chat_template_kwargs")
    if kw is None:
        kw = {}
    if not isinstance(kw, dict):
        raise BadRequest("'chat_template_kwargs' must be an object", param="chat_template_kwargs")
    on = _switch(kw.get("enable_thinking"), "enable_thinking")
    if on is None:
        on = _switch(kw.get("reasoning"), "reasoning")
    if on is False:
        return "off"
    e = _effort(body.get("reasoning_effort", kw.get("reasoning_effort")))
    if e is None and anthropic:
        th = body.get("thinking")
        if isinstance(th, dict) and th.get("type") in ("disabled", "enabled", "adaptive"):
            e = "off" if th["type"] == "disabled" else "high"
    if e is None:
        if on is None and defaults.get("reasoning") is False:
            return "off"
        e = _effort(defaults.get("reasoning_effort"))
    if e == "off" and on:   # enable_thinking true wins over an "off" effort
        e = None
    return e or "high"


def _content_text(c):
    if c is None:
        return ""
    if isinstance(c, str):
        return c
    return "\n".join(p.get("text", "") for p in c)


VIS_S, VIS_E = "<|vision_start|>", "<|vision_end|>"


def _flatten_media(content):
    """A content list with image parts -> one string (llama.cpp concat_content_parts with media markers)."""
    out, last_media = "", False
    for p in content:
        t = p.get("type") if isinstance(p, dict) else None
        if t == "image":
            out += VIS_S + chat.IMAGE_PLACEHOLDER + VIS_E
            last_media = True
        elif t == "text":
            if out and not last_media:
                out += "\n"
            out += p.get("text", "")
            last_media = False
    return out


def render(tmpl, messages, tools, effort):
    """Template messages -> (prompt, parser context). A final assistant message is continued (the prompt ends inside
    it, as llama.cpp's prefill_assistant does)."""
    kw = {"tools": tools} if tools else {}
    kw["reasoning_effort"] = effort
    msgs = [dict(m) for m in messages]
    for m in msgs:
        c = m.get("content")
        if isinstance(c, list) and any(isinstance(p, dict) and p.get("type") == "image" for p in c):
            m["content"] = _flatten_media(c)
    if msgs and msgs[-1]["role"] == "assistant":
        last = msgs[-1]
        if len(msgs) >= 2 and msgs[-2]["role"] == "assistant":
            raise BadRequest("Cannot have 2 or more assistant messages at the end of the list.")
        if last.get("tool_calls"):
            raise BadRequest("Cannot continue an assistant message that contains tool calls.")
        prompt = tmpl.render_vars(messages=msgs[:-1], add_generation_prompt=False, **kw)
        rc = (last.get("reasoning_content") or "").strip()
        text = _content_text(last.get("content"))
        if rc and not text:
            prompt += GEN + THINK_S + rc
            ctx = {"start": "reasoning"}
        else:
            prompt += GEN + THINK_S + (rc if effort != "off" else "") + THINK_E + text
            ctx = {"start": "content"}
        return prompt, ctx
    prompt = tmpl.render_vars(messages=msgs, add_generation_prompt=True, **kw)
    ctx = {"start": "reasoning" if prompt.endswith(GEN + THINK_S) else "content"}
    return prompt, ctx


# ----------------------------------------------------------------------------- output parsing (as ornith.py)

_FN_RE = re.compile(r"\s*<function=([^>\n]+)>\s*(.*?)\s*</function>\s*\Z", re.S)
_PAR_RE = re.compile(r"\s*<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>", re.S)


def _schema_types(schema):
    if not isinstance(schema, dict):
        return set()
    t = schema.get("type")
    if isinstance(t, str):
        return {t}
    if isinstance(t, list):
        return {x for x in t if isinstance(x, str)}
    out = set()
    for k in ("anyOf", "oneOf"):
        for s in schema.get(k) or []:
            sub = _schema_types(s)
            if not sub:
                return set()
            out |= sub
    return out


def parse_call(body, tools):
    """Text between <tool_call> and </tool_call> -> (name, args) or None (malformed, or a tool that was not offered)."""
    m = _FN_RE.match(body)
    if not m:
        return None
    name, inner = m.group(1).strip(), m.group(2)
    if tools is not None and name not in tools:
        return None
    props = (tools or {}).get(name) or {}
    args, pos = {}, 0
    while True:
        pm = _PAR_RE.match(inner, pos)
        if not pm:
            break
        key, raw = pm.group(1).strip(), pm.group(2)
        types = _schema_types(props.get(key))
        val = raw
        if "string" not in types:
            try:
                val = json.loads(raw)
            except ValueError:
                val = raw
        args[key] = val
        pos = pm.end()
    if inner[pos:].strip():
        return None
    return name, args


def _hold(buf, terms):
    best = 0
    for t in terms:
        for n in range(min(len(t) - 1, len(buf)), best, -1):
            if buf.endswith(t[:n]):
                best = n
                break
    return best


def _find(buf, terms):
    best = None
    for t in terms:
        k = buf.find(t)
        if k >= 0 and (best is None or k < best[0] or (k == best[0] and len(t) > len(best[1]))):
            best = (k, t)
    return best


class OutputParser:
    """Qwen4 output stream -> reasoning, content and tool calls (interface of chat.OutputParser). Streaming-safe:
    text that may still be the start of a marker is held back."""

    def __init__(self, stops=None, tools=None, start="reasoning"):
        self.tools = None
        if tools:
            self.tools = {}
            for t in tools:
                fn = t.get("function", t)
                self.tools[fn["name"]] = (fn.get("parameters") or {}).get("properties") or {}
        self.state = start            # reasoning | after_think | content | tool | done
        self.buf = ""
        self.stop = chat.StopMatcher(stops)
        self.reasoning_tokens = 0
        self.content = ""
        self.reasoning = ""
        self.tool_calls = []
        self.stopped = False
        self.lead = True              # strip leading newlines of the content

    def _content(self, text, ev):
        if self.lead:
            text = text.lstrip("\n")
            if text:
                self.lead = False
        if not text or self.stopped:
            return
        out = self.stop.feed(text)
        if out:
            self.content += out
            ev.append(("content", out))
        if self.stop.hit and not self.stopped:
            self.stopped = True
            ev.append(("stop",))

    def _reason(self, text, ev):
        if not self.reasoning:
            text = text.lstrip("\n")
        if text and not self.stopped:
            self.reasoning += text
            ev.append(("reasoning", text))

    def _end_turn(self, ev):
        self.state = "done"
        if not self.stopped:
            self.stopped = True
            ev.append(("stop",))

    def feed_event(self, ev):
        if ev.get("final"):
            return []
        return self.feed(ev.get("s", ""), ev.get("sp", False))

    def feed(self, text, special=False):
        ev = []
        if self.stopped or self.state == "done":
            return ev
        if self.state == "reasoning" and text and text != THINK_E:
            self.reasoning_tokens += 1
        self.buf += text
        self._run(ev, final=False)
        return ev

    def finish(self):
        ev = []
        if not self.stopped and self.state != "done":
            self._run(ev, final=True)
            if self.state == "tool":   # unfinished call: its text is content
                self.state = "content"
                self._content(TC_S + self.buf, ev)
                self.buf = ""
        tail = self.stop.flush()
        if tail:
            self.content += tail
            ev.append(("content", tail))
        return ev

    def _tc_terms(self):
        return [TC_S] if self.tools is not None else []

    def _run(self, ev, final):
        while not self.stopped and self.state != "done":
            st, buf = self.state, self.buf
            if st == "reasoning":
                terms = ["\n" + THINK_E, THINK_E, IM_END]
                hit = _find(buf, terms)
                if hit is None:
                    keep = 0 if final else _hold(buf, terms)
                    self._reason(buf[:len(buf) - keep], ev)
                    self.buf = buf[len(buf) - keep:]
                    return
                k, t = hit
                self._reason(buf[:k], ev)
                self.buf = buf[k + len(t):]
                if t == IM_END:
                    self._end_turn(ev)
                else:
                    self.state = "content"   # leading newlines after </think> are stripped by _content
                continue
            if st == "content":
                terms = [IM_END] + self._tc_terms()
                hit = _find(buf, terms)
                if hit is None:
                    keep = 0 if final else _hold(buf, terms)
                    self._content(buf[:len(buf) - keep], ev)
                    self.buf = buf[len(buf) - keep:]
                    return
                k, t = hit
                pre = buf[:k]
                if t == TC_S:
                    pre = pre.rstrip("\n")
                self._content(pre, ev)
                self.buf = buf[k + len(t):]
                if t == IM_END:
                    self._end_turn(ev)
                else:
                    self.state = "tool"
                continue
            if st == "tool":
                hit = _find(buf, [TC_E, IM_END])
                if hit is None:
                    return
                k, t = hit
                body = buf[:k]
                self.buf = buf[k + len(t):]
                call = parse_call(body, self.tools)
                if call is None:
                    self.state = "content"
                    self._content(TC_S + body + (TC_E if t == TC_E else ""), ev)
                else:
                    name, args = call
                    c = {"id": "call_" + uuid.uuid4().hex[:24], "name": name, "arguments": json.dumps(args, ensure_ascii=False)}
                    self.tool_calls.append(c)
                    ev.append(("tool_call", c))
                    self.state = "content"
                    self.buf = self.buf.lstrip("\n")
                if t == IM_END:
                    self._end_turn(ev)
                continue
            return


# ----------------------------------------------------------------------------- the profile

class Qwen4Profile(profiles.ModelProfile):
    name = "qwen4"
    display_name = "Qwen4-35B-A3B"
    vocab_size = VOCAB
    accepts_images = True       # with --mmproj (config "mmproj"; "none" = text only)
    reasoning_control = "effort"

    def config_defaults(self):
        return {
            "chat_template": TEMPLATE,
            "model_name": "qwen4",
            "drafter": None,
            "mmproj": "/data/models/qwen4-35b-a3b/mmproj-Qwen4-35B-A3B-BF16.gguf",
            "engine_args": ["--ctx", "32768"],
            "defaults": {"max_tokens": 4096, "temperature": 0.6, "top_p": 0.95, "top_k": 20, "reasoning_effort": None,
                         "reasoning": None},
        }

    def info(self):
        d = super().info()
        d["reasoning"] = {"control": "effort", "levels": list(EFFORTS), "default": "high",
                          "field": "reasoning_effort | chat_template_kwargs.enable_thinking"}
        d["tool_format"] = "qwen3_xml"
        return d

    def engine_argv(self, cfg):
        # --spec: "auto" / "off" load the MTP drafter (request field "speculation" chooses per request); "none" does not
        argv = [cfg["engine"], "serve", "--model", cfg["model"]] + list(cfg.get("engine_args") or [])
        argv += ["--spec", cfg.get("speculation") or "none"]
        if cfg.get("mmproj") not in (None, "", "none"):
            argv += ["--mmproj", cfg["mmproj"]]
            for k, flag in (("image_max_tokens", "--image-max-tokens"), ("image_cache_mb", "--image-cache-mb"),
                            ("image_max_mpix", "--image-max-mpix")):
                if cfg.get(k) not in (None, ""):
                    argv += [flag, str(cfg[k])]
        return argv

    def load_template(self, path):
        return Qwen4Template(path)

    def openai_reasoning(self, body, defaults):
        return resolve_reasoning(body, defaults)

    def anthropic_reasoning(self, body, defaults):
        return resolve_reasoning(body, defaults, anthropic=True)

    def render(self, tmpl, messages, tools, reasoning):
        return render(tmpl, messages, tools, reasoning)

    def chat_engine_params(self):
        return {"stop_ids": [IM_END_ID]}

    def new_parser(self, stops, tools, ctx):
        return OutputParser(stops, tools=tools, start=(ctx or {}).get("start", "reasoning"))


profiles.PROFILES["qwen4"] = Qwen4Profile
