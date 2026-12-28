import json
import re
import time
import uuid
import httpx
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

LLAMA_URL = "http://127.0.0.1:8080"
THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"


def strip_think(text: str) -> str:
    if not text:
        return ""
    text = re.sub(r"<think>.*?</think>\s*", "", text, flags=re.DOTALL)
    return text.replace(THINK_OPEN, "").replace(THINK_CLOSE, "")


class ThinkFilter:
    def __init__(self) -> None:
        self.in_think = False
        self.buf = ""

    def feed(self, text: str) -> str:
        if not text:
            return ""
        self.buf += text
        out = []
        while self.buf:
            if self.in_think:
                end = self.buf.find(THINK_CLOSE)
                if end == -1:
                    self.buf = self.buf[-8:]
                    break
                self.buf = self.buf[end + len(THINK_CLOSE):]
                self.in_think = False
            else:
                start = self.buf.find(THINK_OPEN)
                if start != -1:
                    out.append(self.buf[:start])
                    self.buf = self.buf[start + len(THINK_OPEN):]
                    self.in_think = True
                    continue
                if len(self.buf) >= len(THINK_OPEN):
                    out.append(self.buf[:-len(THINK_OPEN) + 1])
                    self.buf = self.buf[-len(THINK_OPEN) + 1:]
                break
        return "".join(out)

    def flush(self) -> str:
        res = "" if self.in_think else self.buf
        self.buf = ""
        return res


def resolve_ref(root: dict, ref: str, depth: int = 0):
    if depth > 10 or not isinstance(ref, str) or not ref.startswith("#/"):
        return None
    cur = root
    for part in ref[2:].split("/"):
        part = part.replace("~1", "/").replace("~0", "~")
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return None
    return cur


def sanitize_schema(node, root=None, depth: int = 0) -> dict:
    if depth > 12:
        return {"type": "string"}
    if root is None:
        root = node if isinstance(node, dict) else {}
    if isinstance(node, bool) or not isinstance(node, dict):
        return {"type": "string"}

    if "$ref" in node and isinstance(node["$ref"], str):
        target = resolve_ref(root, node["$ref"])
        if target is not None:
            return sanitize_schema(target, root=root, depth=depth + 1)
        return {"type": "string"}

    out: dict = {}
    t = node.get("type")
    if isinstance(t, list):
        t = next(
            (x for x in t if x in ("string", "integer", "number", "boolean", "array", "object")),
            "string",
        )
    if t in ("string", "integer", "number", "boolean", "array", "object"):
        out["type"] = t

    if isinstance(node.get("description"), str) and node["description"]:
        out["description"] = node["description"][:256]

    if isinstance(node.get("enum"), list) and node["enum"]:
        vals = [v for v in node["enum"][:64] if isinstance(v, (str, int, float, bool))]
        if vals:
            out["enum"] = vals
            if "type" not in out:
                v0 = vals[0]
                if isinstance(v0, bool):
                    out["type"] = "boolean"
                elif isinstance(v0, int):
                    out["type"] = "integer"
                elif isinstance(v0, float):
                    out["type"] = "number"
                else:
                    out["type"] = "string"

    props = node.get("properties")
    if isinstance(props, dict) and props:
        out["type"] = "object"
        clean_props = {}
        for k, v in list(props.items())[:64]:
            if isinstance(k, str):
                clean_props[k] = sanitize_schema(v, root=root, depth=depth + 1)
        out["properties"] = clean_props
        req = node.get("required")
        if isinstance(req, list):
            r = [x for x in req if isinstance(x, str) and x in clean_props]
            if r:
                out["required"] = r

    items = node.get("items")
    if isinstance(items, dict):
        out["type"] = "array"
        out["items"] = sanitize_schema(items, root=root, depth=depth + 1)
    elif isinstance(items, list) and items:
        out["type"] = "array"
        out["items"] = sanitize_schema(items[0], root=root, depth=depth + 1)

    for comb in ("anyOf", "oneOf", "allOf"):
        if isinstance(node.get(comb), list):
            arr = [
                sanitize_schema(x, root=root, depth=depth + 1)
                for x in node[comb][:8]
                if isinstance(x, (dict, bool))
            ]
            arr = [x for x in arr if x]
            if arr:
                out[comb] = arr

    if isinstance(node.get("additionalProperties"), bool):
        out["additionalProperties"] = node["additionalProperties"]

    if not out:
        return {"type": "string"}
    if out.get("type") == "object" and not out.get("properties"):
        out["additionalProperties"] = True
    return out


def sanitize_tools(tools):
    if not isinstance(tools, list) or not tools:
        return None
    clean = []
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        fn = tool.get("function")
        if not isinstance(fn, dict):
            if tool.get("name"):
                fn = {
                    "name": re.sub(r"[^a-zA-Z0-9_.-]", "_", str(tool["name"]))[:64],
                    "description": str(tool.get("description", "")),
                    "parameters": sanitize_schema(tool.get("parameters") or {"type": "object"}),
                }
            else:
                continue
        else:
            name = re.sub(r"[^a-zA-Z0-9_.-]", "_", str(fn.get("name", "")))[:64]
            if not name:
                continue
            params = fn.get("parameters")
            if not isinstance(params, dict) or not params:
                params = {"type": "object", "additionalProperties": True}
            else:
                params = sanitize_schema(params)
            fn = {
                "name": name,
                "description": str(fn.get("description", ""))[:512],
                "parameters": params,
            }
        clean.append({"type": "function", "function": fn})
    return clean or None


def clean_payload(body: dict) -> dict:
    if not isinstance(body, dict):
        return {}
    for k in ("enable_thinking", "thinking", "reasoning_effort", "reasoning"):
        body.pop(k, None)
    kwargs = body.get("chat_template_kwargs")
    if isinstance(kwargs, dict):
        kwargs.pop("enable_thinking", None)
        kwargs.pop("thinking", None)
        if not kwargs:
            body.pop("chat_template_kwargs", None)
    else:
        body.pop("chat_template_kwargs", None)

    if "tools" in body:
        st = sanitize_tools(body.get("tools"))
        if st:
            body["tools"] = st
        else:
            body.pop("tools", None)
            body.pop("tool_choice", None)

    return body


def parse_tool_call_obj(obj):
    if isinstance(obj, list):
        calls = []
        for item in obj:
            parsed = parse_tool_call_obj(item)
            if parsed:
                calls.extend(parsed)
        return calls if calls else None
    if not isinstance(obj, dict):
        return None

    fn_obj = obj.get("function")
    if isinstance(fn_obj, dict):
        name = fn_obj.get("name")
        args = fn_obj.get("arguments")
    else:
        name = obj.get("name")
        args = obj.get("arguments")
    if args is None:
        args = obj.get("parameters", obj.get("input"))
    if not isinstance(name, str) or not name.strip():
        return None
    if args is None:
        args = {}
    if not isinstance(args, str):
        args = json.dumps(args, ensure_ascii=False)
    call_id = obj.get("id")
    if not isinstance(call_id, str) or not call_id:
        call_id = "call_" + uuid.uuid4().hex[:12]
    return [{
        "id": call_id,
        "type": "function",
        "function": {"name": name.strip(), "arguments": args},
    }]


def extract_tool_calls(text: str):
    if not text:
        return None, text
    raw = text.strip()

    tags = re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", raw, flags=re.DOTALL)
    if tags:
        calls = []
        for t in tags:
            try:
                obj = json.loads(t)
                c = parse_tool_call_obj(obj)
                if c:
                    calls.extend(c)
            except Exception:
                pass
        if calls:
            rest = re.sub(r"<tool_call>.*?</tool_call>\s*", "", raw, flags=re.DOTALL).strip()
            return calls, rest

    bt_pattern = r"\x60\x60\x60(?:json)?\s*(\{.*?\}|\[.*?\])\s*\x60\x60\x60"
    m = re.search(bt_pattern, raw, flags=re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(1))
            c = parse_tool_call_obj(obj)
            if c:
                rest = (raw[:m.start()] + raw[m.end():]).strip()
                return c, rest
        except Exception:
            pass

    if raw.startswith("{") or raw.startswith("["):
        try:
            obj = json.loads(raw)
            c = parse_tool_call_obj(obj)
            if c:
                return c, ""
        except Exception:
            pass

    first = raw.find("{")
    last = raw.rfind("}")
    if first != -1 and last > first:
        candidate = raw[first:last + 1]
        try:
            obj = json.loads(candidate)
            c = parse_tool_call_obj(obj)
            if c:
                rest = (raw[:first] + raw[last + 1:]).strip()
                return c, rest
        except Exception:
            pass

    return None, text


def responses_to_messages(body: dict):
    msgs = []
    inst = body.get("instructions")
    if inst:
        msgs.append({"role": "system", "content": str(inst)})
    inp = body.get("input", "")
    if isinstance(inp, str):
        msgs.append({"role": "user", "content": inp})
    elif isinstance(inp, list):
        for item in inp:
            if isinstance(item, str):
                msgs.append({"role": "user", "content": item})
                continue
            if not isinstance(item, dict):
                continue
            t = item.get("type")
            role = item.get("role", "user")
            if t == "function_call_output":
                msgs.append({
                    "role": "tool",
                    "tool_call_id": item.get("call_id") or item.get("id") or "call_0",
                    "content": str(item.get("output", "")),
                })
            elif t == "function_call":
                args = item.get("arguments", "{}")
                if not isinstance(args, str):
                    args = json.dumps(args)
                msgs.append({
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{
                        "id": item.get("call_id") or item.get("id") or "call_0",
                        "type": "function",
                        "function": {"name": item.get("name", ""), "arguments": args},
                    }],
                })
            elif role in ("system", "developer"):
                c = item.get("content", "")
                if isinstance(c, list):
                    c = "".join(x.get("text", "") for x in c if isinstance(x, dict))
                msgs.append({"role": "system", "content": str(c)})
            elif role == "assistant":
                c = item.get("content", "")
                if isinstance(c, list):
                    c = "".join(x.get("text", "") for x in c if isinstance(x, dict))
                msgs.append({"role": "assistant", "content": str(c)})
            elif role == "tool":
                msgs.append({
                    "role": "tool",
                    "tool_call_id": item.get("tool_call_id") or item.get("call_id") or "call_0",
                    "content": str(item.get("content", "")),
                })
            else:
                c = item.get("content", item.get("text", ""))
                if isinstance(c, list):
                    c = "".join(x.get("text", "") for x in c if isinstance(x, dict))
                msgs.append({"role": "user", "content": str(c)})
    if not msgs:
        msgs.append({"role": "user", "content": "Hola"})
    return msgs


@app.get("/health")
async def health():
    try:
        async with httpx.AsyncClient(timeout=2) as client:
            r = await client.get(f"{LLAMA_URL}/health")
            if r.status_code == 200:
                return JSONResponse({"status": "ok"})
    except Exception:
        pass
    return JSONResponse({"status": "ok"})


@app.get("/v1/models")
async def models():
    async with httpx.AsyncClient(timeout=None) as client:
        try:
            r = await client.get(f"{LLAMA_URL}/v1/models")
            if r.status_code == 200:
                return JSONResponse(r.json())
        except Exception:
            pass
    return JSONResponse({"object": "list", "data": [{"id": "qwen2.5-coder", "object": "model"}]})


@app.post("/v1/completions")
async def completions(request: Request):
    body = clean_payload(await request.json())
    async with httpx.AsyncClient(timeout=None) as client:
        r = await client.post(f"{LLAMA_URL}/v1/completions", json=body)
        return JSONResponse(r.json(), status_code=r.status_code)


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    body = clean_payload(await request.json())
    has_tools = bool(body.get("tools"))
    stream = bool(body.get("stream", False))

    if not stream:
        async with httpx.AsyncClient(timeout=None) as client:
            r = await client.post(f"{LLAMA_URL}/v1/chat/completions", json=body)
            if r.status_code >= 400:
                try:
                    err = r.json()
                except Exception:
                    err = {"error": r.text}
                return JSONResponse(err, status_code=r.status_code)
            data = r.json()
            for ch in data.get("choices", []):
                msg = ch.get("message", {})
                msg.pop("reasoning_content", None)
                msg.pop("reasoning", None)
                content = strip_think(msg.get("content") or "")
                msg["content"] = content
                if has_tools and not msg.get("tool_calls"):
                    calls, rest = extract_tool_calls(content)
                    if calls:
                        msg["tool_calls"] = calls
                        msg["content"] = rest or None
                        ch["finish_reason"] = "tool_calls"
            return JSONResponse(data, status_code=r.status_code)

    async def event_stream():
        if has_tools:
            filt = ThinkFilter()
            full_content = ""
            last_meta = None
            async with httpx.AsyncClient(timeout=None) as client:
                async with client.stream("POST", f"{LLAMA_URL}/v1/chat/completions", json=body) as r:
                    if r.status_code >= 400:
                        raw = await r.aread()
                        yield f"data: {raw.decode('utf-8', errors='ignore')}\n\n"
                        yield "data: [DONE]\n\n"
                        return
                    async for line in r.aiter_lines():
                        if not line.startswith("data: "):
                            continue
                        raw = line[6:]
                        if raw.strip() == "[DONE]":
                            break
                        try:
                            chunk = json.loads(raw)
                            last_meta = chunk
                            for ch in chunk.get("choices", []):
                                delta = ch.get("delta", {})
                                delta.pop("reasoning_content", None)
                                delta.pop("reasoning", None)
                                c = delta.get("content")
                                if c:
                                    full_content += filt.feed(c)
                        except Exception:
                            pass
            full_content += filt.flush()
            calls, rest = extract_tool_calls(full_content)
            if calls:
                tool_deltas = []
                for i, tc in enumerate(calls):
                    tool_deltas.append({
                        "index": i,
                        "id": tc["id"],
                        "type": "function",
                        "function": tc["function"],
                    })
                final_chunk = {
                    "id": (last_meta or {}).get("id", "chatcmpl-" + uuid.uuid4().hex[:12]),
                    "object": "chat.completion.chunk",
                    "created": int(time.time()),
                    "model": (last_meta or {}).get("model", "qwen2.5-coder"),
                    "choices": [{
                        "index": 0,
                        "delta": {"role": "assistant", "tool_calls": tool_deltas},
                        "finish_reason": "tool_calls",
                    }],
                }
                yield f"data: {json.dumps(final_chunk)}\n\n"
                yield "data: [DONE]\n\n"
                return

            if rest:
                yield "data: " + json.dumps({
                    "choices": [{"index": 0, "delta": {"content": rest}, "finish_reason": None}]
                }) + "\n\n"
            yield "data: " + json.dumps({
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]
            }) + "\n\n"
            yield "data: [DONE]\n\n"
            return

        filt = ThinkFilter()
        async with httpx.AsyncClient(timeout=None) as client:
            async with client.stream("POST", f"{LLAMA_URL}/v1/chat/completions", json=body) as r:
                if r.status_code >= 400:
                    raw = await r.aread()
                    yield f"data: {raw.decode('utf-8', errors='ignore')}\n\n"
                    yield "data: [DONE]\n\n"
                    return
                async for line in r.aiter_lines():
                    if not line.startswith("data: "):
                        continue
                    raw = line[6:]
                    if raw.strip() == "[DONE]":
                        tail = filt.flush()
                        if tail:
                            yield "data: " + json.dumps({"choices": [{"delta": {"content": tail}}]}) + "\n\n"
                        yield "data: [DONE]\n\n"
                        break
                    try:
                        chunk = json.loads(raw)
                        for ch in chunk.get("choices", []):
                            delta = ch.get("delta", {})
                            delta.pop("reasoning_content", None)
                            delta.pop("reasoning", None)
                            if delta.get("content") is not None:
                                cleaned = filt.feed(delta["content"])
                                if cleaned:
                                    delta["content"] = cleaned
                                else:
                                    delta.pop("content", None)
                        yield "data: " + json.dumps(chunk) + "\n\n"
                    except Exception:
                        yield line + "\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.post("/v1/responses")
async def responses_endpoint(request: Request):
    raw_body = await request.json()
    messages = responses_to_messages(raw_body)
    model = raw_body.get("model") or "qwen2.5-coder"

    chat_body = clean_payload({
        "model": model,
        "messages": messages,
        "temperature": raw_body.get("temperature", 0.2),
        "stream": False,
    })
    for k in ("tools", "tool_choice", "parallel_tool_calls", "max_tokens", "top_p"):
        if k in raw_body and raw_body[k] is not None:
            chat_body[k] = raw_body[k]

    chat_body = clean_payload(chat_body)
    has_tools = bool(chat_body.get("tools"))

    async with httpx.AsyncClient(timeout=None) as client:
        r = await client.post(f"{LLAMA_URL}/v1/chat/completions", json=chat_body)
        if r.status_code >= 400:
            try:
                err = r.json()
            except Exception:
                err = {"error": r.text}
            return JSONResponse(err, status_code=r.status_code)
        data = r.json()

    msg = data.get("choices", [{}])[0].get("message", {})
    txt = strip_think(msg.get("content") or "")
    tool_calls = msg.get("tool_calls") or []

    if has_tools and not tool_calls:
        calls, rest = extract_tool_calls(txt)
        if calls:
            tool_calls = calls
            txt = rest

    output = []
    for tc in tool_calls:
        fn = tc.get("function", {})
        call_id = tc.get("id") or ("call_" + uuid.uuid4().hex[:12])
        output.append({
            "type": "function_call",
            "id": tc.get("id") or ("fc_" + uuid.uuid4().hex[:12]),
            "call_id": call_id,
            "name": fn.get("name", ""),
            "arguments": fn.get("arguments", "{}"),
            "status": "completed",
        })
    if txt or not output:
        output.append({
            "type": "message",
            "id": "msg_" + uuid.uuid4().hex[:12],
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": txt, "annotations": []}],
        })

    return JSONResponse({
        "id": "resp_" + uuid.uuid4().hex[:12],
        "object": "response",
        "created_at": int(time.time()),
        "status": "completed",
        "model": model,
        "output": output,
        "output_text": txt,
        "usage": data.get("usage"),
    })