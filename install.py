import os
import re
import time
import shutil
import subprocess

BASE_DIR = "/teamspace/studios/this_studio"
MODELS_DIR = f"{BASE_DIR}/models"
# Repositorio correcto en Hugging Face
MODEL_REPO = "bartowski/Qwen2.5-Coder-1.5B-Instruct-abliterated-GGUF"
MODEL_FILE = "Qwen2.5-Coder-1.5B-Instruct-abliterated-Q4_K_M.gguf"

def run(cmd, cwd=None):
    print(f"\n>>> Ejecutando: {cmd}")
    subprocess.run(cmd, shell=True, check=True, cwd=cwd)

# 1. Instalar herramientas del sistema y cloudflared
run("sudo apt-get update && sudo apt-get install -y git build-essential cmake libcurl4-openssl-dev python3-pip wget")
if not os.path.exists("/usr/local/bin/cloudflared"):
    run("wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -O /tmp/cloudflared")
    run("sudo install -m 0755 /tmp/cloudflared /usr/local/bin/cloudflared")
else:
    print("\n>>> cloudflared ya está instalado, saltando descarga.")

# 2. Verificar binario precompilado de llama.cpp (evitar compilación lenta)
llama_dir = f"{BASE_DIR}/llama.cpp"
server_bin = f"{llama_dir}/build/bin/llama-server"
prebuilt_src = f"{BASE_DIR}/llama-server-linux-x64-cuda-sm75"

# Si el binario aún está en la raíz del proyecto, moverlo a su ruta final
if not os.path.exists(server_bin) and os.path.exists(prebuilt_src):
    os.makedirs(f"{llama_dir}/build/bin", exist_ok=True)
    shutil.move(prebuilt_src, server_bin)
    os.chmod(server_bin, 0o755)
    print(f"\n>>> Binario precompilado movido a: {server_bin}")

if not os.path.exists(server_bin):
    # Solo clona y compila si realmente no existe ningún binario
    if os.path.exists(llama_dir):
        shutil.rmtree(llama_dir)
    run("git clone https://github.com/ggml-org/llama.cpp", cwd=BASE_DIR)
    run("cmake -B build -DGGML_CUDA=ON -DLLAMA_CURL=ON -DCMAKE_CUDA_ARCHITECTURES=75", cwd=llama_dir)
    run("cmake --build build --config Release -j $(nproc)", cwd=llama_dir)
else:
    print(f"\n>>> Usando binario existente: {server_bin} (saltando compilación).")

# 3. Instalar dependencias Python (incluyendo runtime CUDA 12 para el binario estático) y descargar modelo
run('pip install -U "huggingface_hub[cli]" fastapi uvicorn httpx nvidia-cuda-runtime-cu12 nvidia-cublas-cu12 nvidia-cuda-nvrtc-cu12')
os.makedirs(MODELS_DIR, exist_ok=True)

model_path = f"{MODELS_DIR}/{MODEL_FILE}"
if not os.path.exists(model_path):
    run(
        f"hf download {MODEL_REPO} {MODEL_FILE} --local-dir {MODELS_DIR} || "
        f"huggingface-cli download {MODEL_REPO} {MODEL_FILE} --local-dir {MODELS_DIR}"
    )
else:
    print(f"\n>>> Modelo ya descargado en: {model_path}")

# 4. Crear el proxy limpio para Qoder (sin enable_thinking, sin <think> y con /v1/responses)
proxy_code = '''import re, json, time, uuid, httpx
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
    text = re.sub(r"<think>.*?</think>\\s*", "", text, flags=re.DOTALL)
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
                        yield "data: [DONE]\\n\\n"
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
                        yield f"data: {json.dumps(chunk)}\\n\\n"
                    except Exception:
                        yield f"{line}\\n\\n"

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
'''

with open(f"{BASE_DIR}/proxy_qoder.py", "w", encoding="utf-8") as f:
    f.write(proxy_code)

# 5. Crear start.py con LD_LIBRARY_PATH automático para libcudart.so.12
start_code = '''import glob
import os
import re
import site
import subprocess
import time

BASE_DIR = "__BASE_DIR__"
MODELS_DIR = "__MODELS_DIR__"
MODEL_FILE = "__MODEL_FILE__"
LLAMA_BIN = "__SERVER_BIN__"

subprocess.run("pkill -f llama-server || true", shell=True)
subprocess.run("pkill -f uvicorn || true", shell=True)
subprocess.run("pkill -f cloudflared || true", shell=True)

# Añadir automáticamente todas las librerías CUDA instaladas por pip al LD_LIBRARY_PATH
ld_paths = []
for sp in site.getsitepackages():
    ld_paths.extend(glob.glob(os.path.join(sp, "nvidia", "*", "lib")))
current_ld = os.environ.get("LD_LIBRARY_PATH", "")
if current_ld:
    ld_paths.append(current_ld)

env = os.environ.copy()
env["LD_LIBRARY_PATH"] = ":".join(ld_paths)

llama_cmd = [
    LLAMA_BIN,
    "-m", f"{MODELS_DIR}/{MODEL_FILE}",
    "--host", "127.0.0.1",
    "--port", "8080",
    "-ngl", "99",
    "-c", "200000",
    "--rope-scaling", "yarn",
    "--rope-scale", "4",
    "--yarn-orig-ctx", "32768",
    "-fa", "on",
    "-ctk", "q8_0",
    "-ctv", "q8_0",
    "--jinja",
]

with open("/tmp/llama.log", "w") as log_f:
    subprocess.Popen(llama_cmd, stdout=log_f, stderr=subprocess.STDOUT, env=env, start_new_session=True)

with open("/tmp/proxy.log", "w") as log_f:
    subprocess.Popen(
        ["uvicorn", "proxy_qoder:app", "--host", "127.0.0.1", "--port", "8000", "--app-dir", BASE_DIR],
        stdout=log_f, stderr=subprocess.STDOUT, env=env, start_new_session=True
    )

time.sleep(5)

with open("/tmp/cf_web.log", "w") as log_f:
    subprocess.Popen(
        ["cloudflared", "tunnel", "--url", "http://127.0.0.1:8080"],
        stdout=log_f, stderr=subprocess.STDOUT, start_new_session=True
    )

with open("/tmp/cf_api.log", "w") as log_f:
    subprocess.Popen(
        ["cloudflared", "tunnel", "--url", "http://127.0.0.1:8000"],
        stdout=log_f, stderr=subprocess.STDOUT, start_new_session=True
    )

def wait_url(log_path):
    for _ in range(30):
        try:
            with open(log_path) as f:
                m = re.search(r"https://[-0-9a-z]+\\.trycloudflare\\.com", f.read())
                if m:
                    return m.group(0)
        except FileNotFoundError:
            pass
        time.sleep(1)
    return "No disponible (revisa " + log_path + ")"

web_url = wait_url("/tmp/cf_web.log")
api_url = wait_url("/tmp/cf_api.log")

print("\\n=======================================================")
print("WEB VISUAL LLAMA.CPP (Chat / Pruebas):")
print(web_url)
print("\\nAPI LIMPIA PARA QODER (Base URL):")
print(f"{api_url}/v1")
print("=======================================================\\n")
'''

start_code = (
    start_code
    .replace("__BASE_DIR__", BASE_DIR)
    .replace("__MODELS_DIR__", MODELS_DIR)
    .replace("__MODEL_FILE__", MODEL_FILE)
    .replace("__SERVER_BIN__", server_bin)
)

with open(f"{BASE_DIR}/start.py", "w", encoding="utf-8") as f:
    f.write(start_code)

print("\n>>> Instalación finalizada. Arrancando servidores y túneles Cloudflare...")
subprocess.run(f"python3 {BASE_DIR}/start.py", shell=True)