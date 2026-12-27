import re, json, time, uuid, httpx
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse, JSONResponse

app = FastAPI()
LLAMA_URL = "http://127.0.0.1:8080"

def clean_payload(body: dict) -> dict:
    for k in ["enable_thinking", "thinking", "reasoning_effort", "reasoning"]:
        body.pop(k, None)
    kwargs = body.get("chat_template_kwargs", {})
    kwargs["enable_thinking"] = False
    body["chat_template_kwargs"] = kwargs
    return body

def strip_think(text: str) -> str:
    if not text:
        return text
    text = re.sub(r"<think>.*?</think>\s*", "", text, flags=re.DOTALL)
    return text.replace("<think>", "").replace("</think>", "")

@app.get("/v1/models")
async def models():
    async with httpx.AsyncClient() as client:
        r = await client.get(f"{LLAMA_URL}/v1/models")
        return JSONResponse(r.json(), status_code=r.status_code)

@app.post("/v1/completions")
async def completions(request: Request):
    body = clean_payload(await request.json())
    async with httpx.AsyncClient(timeout=None) as client:
        r = await client.post(f"{LLAMA_URL}/v1/completions", json=body)
        return JSONResponse(r.json(), status_code=r.status_code)

@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    body = clean_payload(await request.json())
    stream = body.get("stream", False)

    if not stream:
        async with httpx.AsyncClient(timeout=None) as client:
            r = await client.post(f"{LLAMA_URL}/v1/chat/completions", json=body)
            data = r.json()
            for ch in data.get("choices", []):
                if "message" in ch and ch["message"].get("content"):
                    ch["message"]["content"] = strip_think(ch["message"]["content"])
            return JSONResponse(data, status_code=r.status_code)

    async def event_stream():
        in_think = False
        async with httpx.AsyncClient(timeout=None) as client:
            async with client.stream("POST", f"{LLAMA_URL}/v1/chat/completions", json=body) as r:
                async for line in r.aiter_lines():
                    if not line.startswith("data: "):
                        continue
                    raw = line[6:]
                    if raw.strip() == "[DONE]":
                        yield "data: [DONE]\n\n"
                        break
                    try:
                        chunk = json.loads(raw)
                        for ch in chunk.get("choices", []):
                            delta = ch.get("delta", {})
                            delta.pop("reasoning_content", None)
                            content = delta.get("content")
                            if content:
                                if "<think>" in content:
                                    in_think = True
                                    content = content.split("<think>")[0]
                                if "</think>" in content:
                                    in_think = False
                                    content = content.split("</think>")[-1]
                                elif in_think:
                                    content = ""
                                delta["content"] = content
                        yield f"data: {json.dumps(chunk)}\n\n"
                    except Exception:
                        yield f"{line}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")

@app.post("/v1/responses")
async def responses_endpoint(request: Request):
    raw_body = await request.json()
    inp = raw_body.get("input", "")
    messages = inp if isinstance(inp, list) else [{"role": "user", "content": str(inp)}]
    chat_body = clean_payload({
        "model": raw_body.get("model", "qwen2.5-coder"),
        "messages": messages,
        "tools": raw_body.get("tools"),
        "temperature": raw_body.get("temperature", 0.2),
        "stream": False
    })
    if not chat_body["tools"]:
        chat_body.pop("tools", None)
    async with httpx.AsyncClient(timeout=None) as client:
        r = await client.post(f"{LLAMA_URL}/v1/chat/completions", json=chat_body)
        data = r.json()
        txt = strip_think(data["choices"][0]["message"].get("content", ""))
        return JSONResponse({
            "id": f"resp_{uuid.uuid4().hex[:12]}",
            "object": "response",
            "created_at": int(time.time()),
            "status": "completed",
            "output": [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": txt}]}]
        })
