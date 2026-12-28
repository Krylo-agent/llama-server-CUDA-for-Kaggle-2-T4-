import glob
import os
import re
import site
import subprocess
import sys
import time
import urllib.request

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
MODEL_FILE = "Qwen2.5-Coder-1.5B-Instruct-abliterated-Q4_K_M.gguf"

MODEL_ALIAS = "Qwen-unncensored"
CTX_SIZE = int(os.environ.get("CTX_SIZE", "204800"))  # 200K (para 400K: 409600 y rope 12.5)
ROPE_SCALE = os.environ.get("ROPE_SCALE", "6.25")     # 32768 * 6.25 = 204800


def kill_old():
    for name in ("llama-server", "uvicorn", "cloudflared"):
        subprocess.run(f"pkill -f {name} || true", shell=True)
    time.sleep(2)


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
    env["CUDA_DEVICE_ORDER"] = "FASTEST_FIRST"
    env["GGML_CUDA_GRAPH_OPT"] = "1"
    env.pop("LLAMA_ARG_TOOLS", None)
    return env


def http_ok(url):
    try:
        with urllib.request.urlopen(url, timeout=2) as r:
            return r.status == 200
    except Exception:
        return False


def wait_healthy(proc, url, log_path, timeout=180):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            print(f"[ERROR] Proceso terminó con código {proc.returncode}.")
            try:
                with open(log_path, "r", errors="ignore") as f:
                    print("".join(f.readlines()[-30:]))
            except Exception:
                pass
            sys.exit(1)
        if http_ok(url):
            return True
        time.sleep(1)
    print(f"[ERROR] Timeout esperando {url}. Últimas líneas de {log_path}:")
    try:
        with open(log_path, "r", errors="ignore") as f:
            print("".join(f.readlines()[-30:]))
    except Exception:
        pass
    sys.exit(1)


def wait_url(log_path, timeout=45):
    for _ in range(timeout):
        try:
            with open(log_path, "r", errors="ignore") as f:
                txt = f.read()
                m = re.search(r"https://[-0-9a-z]+\.trycloudflare\.com", txt)
                if m:
                    return m.group(0)
        except FileNotFoundError:
            pass
        time.sleep(1)
    return None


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
        "--alias", MODEL_ALIAS,
        "--host", "127.0.0.1",
        "--port", "8080",
        "-ngl", "99",
        "-c", str(CTX_SIZE),
        "-np", "1",                 # 1 solo slot: todo el contexto es para ti
        "-fa", "on",
        "-ctk", "q8_0",
        "-ctv", "q8_0",
        "-b", "2048",
        "-ub", "512",
        "--jinja",
        "--rope-scaling", "yarn",
        "--rope-scale", ROPE_SCALE,
        "--yarn-orig-ctx", "32768",
        "--timeout", "600",
    ]

    with open("/tmp/llama.log", "w") as f:
        llama_proc = subprocess.Popen(
            llama_cmd, stdout=f, stderr=subprocess.STDOUT, env=env, start_new_session=True
        )

    wait_healthy(llama_proc, "http://127.0.0.1:8080/health", "/tmp/llama.log", timeout=180)

    with open("/tmp/proxy.log", "w") as f:
        proxy_proc = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "proxy_qoder:app",
             "--host", "127.0.0.1", "--port", "8000", "--app-dir", BASE_DIR],
            stdout=f, stderr=subprocess.STDOUT, env=env, start_new_session=True,
        )

    wait_healthy(proxy_proc, "http://127.0.0.1:8000/health", "/tmp/proxy.log", timeout=60)

    with open("/tmp/cf_web.log", "w") as f:
        subprocess.Popen(
            [cloudflared, "tunnel", "--protocol", "http2", "--url", "http://127.0.0.1:8080"],
            stdout=f, stderr=subprocess.STDOUT, start_new_session=True,
        )
    with open("/tmp/cf_api.log", "w") as f:
        subprocess.Popen(
            [cloudflared, "tunnel", "--protocol", "http2", "--url", "http://127.0.0.1:8000"],
            stdout=f, stderr=subprocess.STDOUT, start_new_session=True,
        )

    web_url = wait_url("/tmp/cf_web.log", 45)
    api_url = wait_url("/tmp/cf_api.log", 45)

    if not web_url or not api_url:
        print("[ERROR] No se obtuvieron las URLs de Cloudflare.")
        sys.exit(1)

    print("\n=======================================================")
    print("WEB VISUAL LLAMA.CPP (Chat / Pruebas):")
    print(web_url)
    print("\nAPI LIMPIA PARA QODER (Base URL):")
    print(f"{api_url}/v1")
    print("\nAPI Key: sk-local")
    print(f"Modelo: {MODEL_ALIAS}")
    print(f"Contexto real: {CTX_SIZE} tokens (1 slot, YaRN x{ROPE_SCALE})")
    print("=======================================================\n")


if __name__ == "__main__":
    main()