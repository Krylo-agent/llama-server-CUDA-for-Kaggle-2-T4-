import glob
import os
import shutil
import site
import subprocess
import sys
import time
import urllib.request
import zipfile

REPO_SLUG = "Krylo-agent/llama-server-CUDA-for-Kaggle-2-T4-"
REPO_NAME = "llama-server-CUDA-for-Kaggle-2-T4-"
REPO_URL = f"https://github.com/{REPO_SLUG}.git"
ZIP_NAME = "llama-server-CUDA-T4.zip"
MODEL_FILE = "Qwen2.5-Coder-1.5B-Instruct-abliterated-Q4_K_M.gguf"
RELEASE_TAGS = ["v1.1", "v1.0"]


def run(cmd, cwd=None, check=False, env=None):
    print(f"\n>>> {cmd}")
    return subprocess.run(cmd, shell=True, cwd=cwd, check=check, env=env)


def find_project_dir():
    cwd = os.getcwd()
    if os.path.exists(os.path.join(cwd, "proxy_qoder.py")) or (
        os.path.isdir(os.path.join(cwd, ".git")) and REPO_NAME in cwd
    ):
        return cwd
    target = os.path.join(cwd, REPO_NAME)
    if not os.path.isdir(target):
        run(f"git clone {REPO_URL} {REPO_NAME}", cwd=cwd, check=False)
    return target


def libcudart_available():
    if shutil.which("ldconfig"):
        p = subprocess.run("ldconfig -p | grep libcudart.so.12", shell=True, stdout=subprocess.PIPE, text=True)
        if "libcudart.so.12" in p.stdout:
            return True
    patterns = [
        "/usr/local/cuda*/lib64/libcudart.so.12",
        "/usr/local/nvidia/lib64/libcudart.so.12",
        "/usr/lib/x86_64-linux-gnu/libcudart.so.12",
    ]
    for pat in patterns:
        if glob.glob(pat):
            return True
    for sp in list(site.getsitepackages()) + sys.path:
        if sp and glob.glob(os.path.join(sp, "nvidia", "*", "lib", "libcudart.so.12")):
            return True
    return False


def ensure_deps():
    pkgs = ["fastapi", "uvicorn", "httpx"]
    if not libcudart_available():
        pkgs += [
            "nvidia-cuda-runtime-cu12",
            "nvidia-cublas-cu12",
            "nvidia-cuda-nvrtc-cu12",
        ]
    run(f'"{sys.executable}" -m pip install -q -U ' + " ".join(pkgs), check=False)


def ensure_system_tools():
    if not shutil.which("git"):
        run("apt-get update && apt-get install -y git curl wget", check=False)
    if not shutil.which("curl") and not shutil.which("wget"):
        run("apt-get update && apt-get install -y curl wget", check=False)


def download_zip(project_dir, force=False):
    zip_path = os.path.join(project_dir, ZIP_NAME)
    if os.path.exists(zip_path) and os.path.getsize(zip_path) > 500 * 1024 * 1024 and not force:
        print(f"\n>>> ZIP ya presente ({os.path.getsize(zip_path)/1e6:.1f} MB), saltando descarga.")
        return zip_path

    for tag in RELEASE_TAGS:
        url = f"https://github.com/{REPO_SLUG}/releases/download/{tag}/{ZIP_NAME}"
        print(f"\n>>> Intentando descargar release {tag}: {url}")
        rc = subprocess.run(
            f'curl -L --fail --retry 3 -o "{zip_path}" "{url}"',
            shell=True,
        ).returncode
        if rc == 0 and os.path.exists(zip_path) and os.path.getsize(zip_path) > 500 * 1024 * 1024:
            print(f"✔ Descargado desde {tag} ({os.path.getsize(zip_path)/1e6:.1f} MB)")
            return zip_path
    raise RuntimeError("No se pudo descargar el ZIP desde ninguna release (v1.1 / v1.0).")


def extract_zip(project_dir, zip_path):
    print(f"\n>>> Descomprimiendo {zip_path} ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(project_dir)

    for rel in ["llama.cpp/build/bin/llama-server", "llama-server", "cloudflared"]:
        p = os.path.join(project_dir, rel)
        if os.path.exists(p):
            os.chmod(p, 0o755)


def write_latest_scripts(project_dir):
    proxy_code = r'''import json, re, time, uuid, httpx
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


def clean_payload(body: dict) -> dict:
    if not isinstance(body, dict):
        return body
    for k in ("enable_thinking", "thinking", "reasoning_effort", "reasoning"):
        body.pop(k, None)
    kwargs = body.get("chat_template_kwargs") or {}
    if isinstance(kwargs, dict):
        kwargs["enable_thinking"] = False
        body["chat_template_kwargs"] = kwargs
    return body


def strip_think(text: str) -> str:
    if not text:
        return ""
    text = re.sub(r".*?\s*", "", text, flags=re.DOTALL)
    return text.replace("", "").replace("", "")


class ThinkFilter:
    def __init__(self):
        self.in_think = False
        self.buf = ""

    def feed(self, text: str) -> str:
        if not text:
            return ""
        self.buf += text
        out = []
        while self.buf:
            if self.in_think:
                end = self.buf.find("")
                if end == -1:
                    self.buf = self.buf[-8:]
                    break
                self.buf = self.buf[end + 8:]
                self.in_think = False
            else:
                start = self.buf.find("")
                if start != -1:
                    out.append(self.buf[:start])
                    self.buf = self.buf[start + 7:]
                    self.in_think = True
                    continue
                if len(self.buf) >= 7:
                    out.append(self.buf[:-6])
                    self.buf = self.buf[-6:]
                break
        return "".join(out)

    def flush(self) -> str:
        res = "" if self.in_think else self.buf
        self.buf = ""
        return res


@app.get("/health")
async def health():
    async with httpx.AsyncClient() as client:
        r = await client.get(f"{LLAMA_URL}/health")
        return JSONResponse(r.json(), status_code=r.status_code)


@app.get("/v1/models")
async def models():
    async with httpx.AsyncClient(timeout=None) as client:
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
    stream = bool(body.get("stream", False))

    if not stream:
        async with httpx.AsyncClient(timeout=None) as client:
            r = await client.post(f"{LLAMA_URL}/v1/chat/completions", json=body)
            data = r.json()
            for ch in data.get("choices", []):
                msg = ch.get("message", {})
                msg.pop("reasoning_content", None)
                if msg.get("content"):
                    msg["content"] = strip_think(msg["content"])
            return JSONResponse(data, status_code=r.status_code)

    async def event_stream():
        filt = ThinkFilter()
        async with httpx.AsyncClient(timeout=None) as client:
            async with client.stream("POST", f"{LLAMA_URL}/v1/chat/completions", json=body) as r:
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


def responses_to_messages(body: dict):
    msgs = []
    sys_inst = body.get("instructions")
    if sys_inst:
        msgs.append({"role": "system", "content": str(sys_inst)})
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


def normalize_tools(tools):
    if not tools or not isinstance(tools, list):
        return None
    out = []
    for t in tools:
        if not isinstance(t, dict):
            continue
        if t.get("type") == "function" and "function" in t:
            out.append(t)
        elif t.get("type") == "function" and "name" in t:
            out.append({
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t.get("description", ""),
                    "parameters": t.get("parameters", {"type": "object", "properties": {}}),
                },
            })
    return out or None


@app.post("/v1/responses")
async def responses_endpoint(request: Request):
    raw_body = await request.json()
    messages = responses_to_messages(raw_body)
    tools = normalize_tools(raw_body.get("tools"))
    model = raw_body.get("model") or "qwen2.5-coder"

    chat_body = clean_payload({
        "model": model,
        "messages": messages,
        "temperature": raw_body.get("temperature", 0.2),
        "stream": False,
    })
    if tools:
        chat_body["tools"] = tools
        if raw_body.get("tool_choice") is not None:
            chat_body["tool_choice"] = raw_body["tool_choice"]

    async with httpx.AsyncClient(timeout=None) as client:
        r = await client.post(f"{LLAMA_URL}/v1/chat/completions", json=chat_body)
        data = r.json()

    msg = data.get("choices", [{}])[0].get("message", {})
    txt = strip_think(msg.get("content") or "")
    tool_calls = msg.get("tool_calls") or []

    output = []
    for tc in tool_calls:
        fn = tc.get("function", {})
        output.append({
            "type": "function_call",
            "id": tc.get("id") or ("fc_" + uuid.uuid4().hex[:12]),
            "call_id": tc.get("id") or ("call_" + uuid.uuid4().hex[:12]),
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
'''
    start_code = r'''import glob, os, re, site, subprocess, sys, time, urllib.request

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
MODEL_FILE = "Qwen2.5-Coder-1.5B-Instruct-abliterated-Q4_K_M.gguf"


def kill_old():
    for name in ("llama-server", "uvicorn", "cloudflared"):
        subprocess.run(f"pkill -f {name} || true", shell=True)


def find_llama():
    candidates = [
        os.path.join(BASE_DIR, "llama.cpp", "build", "bin", "llama-server"),
        os.path.join(BASE_DIR, "llama-server"),
        os.path.join(BASE_DIR, "llama-server-linux-x64-cuda-sm75"),
    ]
    for c in candidates:
        if os.path.exists(c):
            os.chmod(c, 0o755)
            return c
    raise RuntimeError("No se encontró llama-server en el paquete.")


def find_cloudflared():
    for c in (
        os.path.join(BASE_DIR, "cloudflared"),
        "/usr/local/bin/cloudflared",
        "/usr/bin/cloudflared",
    ):
        if os.path.exists(c):
            os.chmod(c, 0o755)
            return c
    dst = os.path.join(BASE_DIR, "cloudflared")
    url = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"
    print(">>> Descargando cloudflared...")
    urllib.request.urlretrieve(url, dst)
    os.chmod(dst, 0o755)
    return dst


def build_env():
    ld_paths = []
    for sp in list(site.getsitepackages()) + sys.path:
        if sp:
            ld_paths.extend(glob.glob(os.path.join(sp, "nvidia", "*", "lib")))
    for extra in (
        "/usr/local/cuda/lib64",
        "/usr/local/cuda/targets/x86_64-linux/lib",
        "/usr/local/nvidia/lib64",
        "/usr/lib/x86_64-linux-gnu",
    ):
        if os.path.isdir(extra):
            ld_paths.append(extra)
    if os.environ.get("LD_LIBRARY_PATH"):
        ld_paths.append(os.environ["LD_LIBRARY_PATH"])
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = ":".join(dict.fromkeys(ld_paths))
    return env


def wait_tcp(host, port, timeout=60):
    import socket
    deadline = time.time() + timeout
    while time.time() < deadline:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(1)
            if s.connect_ex((host, port)) == 0:
                return True
        time.sleep(1)
    return False


def wait_url(log_path, timeout=45):
    for _ in range(timeout):
        try:
            with open(log_path, "r", errors="ignore") as f:
                m = re.search(r"https://[-0-9a-z]+\.trycloudflare\.com", f.read())
                if m:
                    return m.group(0)
        except FileNotFoundError:
            pass
        time.sleep(1)
    return "No disponible (revisa " + log_path + ")"


def main():
    kill_old()
    llama_bin = find_llama()
    cloudflared = find_cloudflared()
    env = build_env()

    model_path = os.path.join(MODELS_DIR, MODEL_FILE)
    if not os.path.exists(model_path):
        print(f"[ERROR] Modelo no encontrado en {model_path}")
        sys.exit(1)

    llama_cmd = [
        llama_bin,
        "-m", model_path,
        "--host", "127.0.0.1",
        "--port", "8080",
        "-ngl", "99",
        "-c", "32768",
        "-fa", "on",
        "-ctk", "q8_0",
        "-ctv", "q8_0",
        "--jinja",
    ]

    print(">>> Arrancando llama-server CUDA...")
    with open("/tmp/llama.log", "w") as f:
        subprocess.Popen(llama_cmd, stdout=f, stderr=subprocess.STDOUT, env=env, start_new_session=True)

    if not wait_tcp("127.0.0.1", 8080, 60):
        print("⚠ llama-server tardó en abrir el puerto. Revisa /tmp/llama.log")

    print(">>> Arrancando proxy_qoder en :8000...")
    with open("/tmp/proxy.log", "w") as f:
        subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "proxy_qoder:app",
             "--host", "127.0.0.1", "--port", "8000", "--app-dir", BASE_DIR],
            stdout=f, stderr=subprocess.STDOUT, env=env, start_new_session=True,
        )

    if not wait_tcp("127.0.0.1", 8000, 30):
        print("⚠ proxy_qoder tardó en abrir el puerto. Revisa /tmp/proxy.log")

    with open("/tmp/cf_web.log", "w") as f:
        subprocess.Popen([cloudflared, "tunnel", "--url", "http://127.0.0.1:8080"],
                         stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
    with open("/tmp/cf_api.log", "w") as f:
        subprocess.Popen([cloudflared, "tunnel", "--url", "http://127.0.0.1:8000"],
                         stdout=f, stderr=subprocess.STDOUT, start_new_session=True)

    web_url = wait_url("/tmp/cf_web.log", 45)
    api_url = wait_url("/tmp/cf_api.log", 45)

    print("\n=======================================================")
    print("WEB VISUAL LLAMA.CPP (Chat / Pruebas):")
    print(web_url)
    print("\nAPI LIMPIA PARA QODER (Base URL):")
    print(f"{api_url}/v1")
    print("\nAPI Key: sk-local")
    print("Modelo: qwen2.5-coder")
    print("Logs: /tmp/llama.log  /tmp/proxy.log")
    print("=======================================================\n")


if __name__ == "__main__":
    main()
'''
    with open(os.path.join(project_dir, "proxy_qoder.py"), "w", encoding="utf-8") as f:
        f.write(proxy_code)
    with open(os.path.join(project_dir, "start.py"), "w", encoding="utf-8") as f:
        f.write(start_code)
    print("✔ proxy_qoder.py y start.py actualizados (tool calls + /v1/responses + Cloudflare)")


def main():
    ensure_system_tools()
    project_dir = find_project_dir()
    os.chdir(project_dir)
    print(f"\n>>> Directorio de trabajo: {project_dir}")

    ensure_deps()
    zip_path = download_zip(project_dir, force="--force" in sys.argv)
    extract_zip(project_dir, zip_path)
    write_latest_scripts(project_dir)

    run(f'"{sys.executable}" start.py', cwd=project_dir, check=False)


if __name__ == "__main__":
    main()