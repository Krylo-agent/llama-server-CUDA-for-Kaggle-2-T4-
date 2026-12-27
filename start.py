import glob, os, re, site, subprocess, sys, time

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
MODEL_FILE = "Qwen2.5-Coder-1.5B-Instruct-abliterated-Q4_K_M.gguf"

def ensure_deps():
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U",
                    "fastapi", "uvicorn", "httpx",
                    "nvidia-cuda-runtime-cu12", "nvidia-cublas-cu12", "nvidia-cuda-nvrtc-cu12"],
                   check=False)

ensure_deps()

candidates = [
    os.path.join(BASE_DIR, "llama.cpp", "build", "bin", "llama-server"),
    os.path.join(BASE_DIR, "llama-server-linux-x64-cuda-sm75"),
    os.path.join(BASE_DIR, "llama-server"),
]
LLAMA_BIN = next((c for c in candidates if os.path.exists(c)), None)
if not LLAMA_BIN:
    print("[ERROR] No se encontró llama-server en el paquete.")
    sys.exit(1)
os.chmod(LLAMA_BIN, 0o755)

cf_local = os.path.join(BASE_DIR, "cloudflared")
if os.path.exists(cf_local):
    os.chmod(cf_local, 0o755)
    CLOUDFLARED = cf_local
elif os.path.exists("/usr/local/bin/cloudflared"):
    CLOUDFLARED = "/usr/local/bin/cloudflared"
else:
    subprocess.run(
        "wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -O /tmp/cloudflared && "
        "sudo install -m 0755 /tmp/cloudflared /usr/local/bin/cloudflared",
        shell=True, check=True
    )
    CLOUDFLARED = "/usr/local/bin/cloudflared"

subprocess.run("pkill -f llama-server || true", shell=True)
subprocess.run("pkill -f uvicorn || true", shell=True)
subprocess.run("pkill -f cloudflared || true", shell=True)

ld_paths = []
for sp in site.getsitepackages():
    ld_paths.extend(glob.glob(os.path.join(sp, "nvidia", "*", "lib")))
for extra in ["/usr/local/cuda/lib64", "/usr/local/nvidia/lib64"]:
    if os.path.isdir(extra):
        ld_paths.append(extra)
if os.environ.get("LD_LIBRARY_PATH"):
    ld_paths.append(os.environ["LD_LIBRARY_PATH"])

env = os.environ.copy()
env["LD_LIBRARY_PATH"] = ":".join(ld_paths)

llama_cmd = [
    LLAMA_BIN,
    "-m", os.path.join(MODELS_DIR, MODEL_FILE),
    "--host", "127.0.0.1",
    "--port", "8080",
    "-ngl", "99",
    "-c", "32768",
    "--rope-scaling", "yarn",
    "--rope-scale", "4",
    "--yarn-orig-ctx", "32768",
    "-fa", "on",
    "-ctk", "q8_0",
    "-ctv", "q8_0",
    "--jinja",
]

with open("/tmp/llama.log", "w") as f:
    subprocess.Popen(llama_cmd, stdout=f, stderr=subprocess.STDOUT, env=env, start_new_session=True)

with open("/tmp/proxy.log", "w") as f:
    subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "proxy_qoder:app", "--host", "127.0.0.1", "--port", "8000", "--app-dir", BASE_DIR],
        stdout=f, stderr=subprocess.STDOUT, env=env, start_new_session=True
    )

time.sleep(5)

with open("/tmp/cf_web.log", "w") as f:
    subprocess.Popen([CLOUDFLARED, "tunnel", "--url", "http://127.0.0.1:8080"],
                     stdout=f, stderr=subprocess.STDOUT, start_new_session=True)

with open("/tmp/cf_api.log", "w") as f:
    subprocess.Popen([CLOUDFLARED, "tunnel", "--url", "http://127.0.0.1:8000"],
                     stdout=f, stderr=subprocess.STDOUT, start_new_session=True)

def wait_url(log_path):
    for _ in range(30):
        try:
            with open(log_path) as f:
                m = re.search(r"https://[-0-9a-z]+\.trycloudflare\.com", f.read())
                if m:
                    return m.group(0)
        except FileNotFoundError:
            pass
        time.sleep(1)
    return "No disponible (revisa " + log_path + ")"

web_url = wait_url("/tmp/cf_web.log")
api_url = wait_url("/tmp/cf_api.log")

print("\n=======================================================")
print("WEB VISUAL LLAMA.CPP (Chat / Pruebas):")
print(web_url)
print("\nAPI LIMPIA PARA QODER (Base URL):")
print(f"{api_url}/v1")
print("=======================================================\n")
