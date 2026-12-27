import glob
import os
import shutil
import subprocess
import zipfile

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_SLUG = "Krylo-agent/llama-server-CUDA-for-Kaggle-2-T4-"
REPO_URL = f"https://github.com/{REPO_SLUG}.git"
ZIP_NAME = "llama-server-CUDA-T4.zip"
ZIP_PATH = os.path.join(BASE_DIR, ZIP_NAME)
MODEL_FILE = "Qwen2.5-Coder-1.5B-Instruct-abliterated-Q4_K_M.gguf"


def run(cmd, cwd=BASE_DIR, check=True):
    print(f"\n>>> {cmd}")
    return subprocess.run(cmd, shell=True, cwd=cwd, check=check)


def write_text(path, content):
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    print(f"OK escrito: {path}")


START_PY = r'''import glob, os, re, site, subprocess, sys, time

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
'''


def build_readme():
    lines = [
        "# llama-server CUDA for Kaggle 2x T4 / Lightning AI",
        "",
        f"Repositorio: https://github.com/{REPO_SLUG}",
        "",
        "Paquete precompilado para GPU NVIDIA Tesla T4 (CUDA sm_75):",
        "- llama-server precompilado (sin compilar, ~96-600 tokens/s en T4).",
        f"- Modelo {MODEL_FILE} (~1.12 GB).",
        "- proxy_qoder.py: proxy OpenAI-compatible compatible con Qoder (/v1/chat/completions y /v1/responses).",
        "- start.py: arranca llama-server, el proxy y 2 tuneles Cloudflare automaticamente.",
        "",
        "## Uso rapido (Lightning AI / Kaggle con T4)",
        "",
        "```bash",
        f"git clone {REPO_URL}",
        "cd llama-server-CUDA-for-Kaggle-2-T4-",
        f"gh release download v1.0 --repo {REPO_SLUG} --pattern \"{ZIP_NAME}\" --clobber",
        f"unzip -o {ZIP_NAME}",
        "python3 start.py",
        "```",
        "",
        "Si se descargo dividido en partes:",
        "",
        "```bash",
        f"cat {ZIP_NAME}.part-* > {ZIP_NAME}",
        f"unzip -o {ZIP_NAME}",
        "python3 start.py",
        "```",
        "",
        "En Qoder usa la URL que imprime start.py (.../v1) con API Key sk-local y modelo qwen2.5-coder.",
        "",
    ]
    return "\n".join(lines)


GITIGNORE = "\n".join([
    "*.zip",
    "*.zip.part-*",
    "*.gguf",
    "models/",
    "llama.cpp/",
    "llama-server",
    "llama-server-*",
    "cloudflared",
    "__pycache__/",
    "*.log",
    "",
])


def main():
    write_text(os.path.join(BASE_DIR, "start.py"), START_PY)
    write_text(os.path.join(BASE_DIR, "README.md"), build_readme())
    write_text(os.path.join(BASE_DIR, ".gitignore"), GITIGNORE)

    server_candidates = [
        os.path.join(BASE_DIR, "llama.cpp", "build", "bin", "llama-server"),
        os.path.join(BASE_DIR, "llama-server-linux-x64-cuda-sm75"),
        os.path.join(BASE_DIR, "llama-server"),
    ]
    server_bin = next((p for p in server_candidates if os.path.exists(p)), None)
    model_path = os.path.join(BASE_DIR, "models", MODEL_FILE)
    cf_path = next(
        (p for p in ["/usr/local/bin/cloudflared", os.path.join(BASE_DIR, "cloudflared")] if os.path.exists(p)),
        None
    )

    files_to_zip = [
        (os.path.join(BASE_DIR, "start.py"), "start.py"),
        (os.path.join(BASE_DIR, "proxy_qoder.py"), "proxy_qoder.py"),
        (os.path.join(BASE_DIR, "install.py"), "install.py"),
        (os.path.join(BASE_DIR, "git.py"), "git.py"),
        (os.path.join(BASE_DIR, "README.md"), "README.md"),
    ]

    if server_bin:
        files_to_zip.append((server_bin, "llama.cpp/build/bin/llama-server"))
    else:
        print("AVISO: No se encontro llama-server")

    if os.path.exists(model_path):
        files_to_zip.append((model_path, f"models/{MODEL_FILE}"))
    else:
        print(f"AVISO: No se encontro modelo en {model_path}")

    if cf_path:
        files_to_zip.append((cf_path, "cloudflared"))

    print(f"\n>>> Creando {ZIP_PATH} (sin compresion)...")
    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as zf:
        for src, arc in files_to_zip:
            if os.path.exists(src):
                print(f"  + {arc} ({os.path.getsize(src)/1e6:.1f} MB)")
                zf.write(src, arcname=arc)
            else:
                print(f"  Omitido (no existe): {src}")

    size_mb = os.path.getsize(ZIP_PATH) / (1024 * 1024)
    print(f"OK ZIP creado: {ZIP_PATH} ({size_mb:.1f} MB)")

    run("git init", check=False)
    run("git branch -M main", check=False)
    run("git remote remove origin", check=False)
    run(f"git remote add origin {REPO_URL}", check=False)
    run("git add .gitignore start.py proxy_qoder.py install.py git.py README.md", check=False)
    run('git commit -m "Add portable start.py, Qoder proxy, installer and README for T4 CUDA"', check=False)

    gh_ok = False
    if shutil.which("gh"):
        gh_ok = subprocess.run("gh auth status", shell=True, cwd=BASE_DIR).returncode == 0

    if gh_ok:
        print("\n>>> gh autenticado. Publicando repo y release v1.0...")
        run(
            f'gh repo create {REPO_SLUG} --public '
            f'--description "Prebuilt llama.cpp CUDA sm75 Tesla T4 + Qwen2.5-Coder 1.5B GGUF + Qoder proxy" '
            f'--remote origin',
            check=False
        )
        run("git push -u origin main --force", check=False)

        view = subprocess.run(f"gh release view v1.0 --repo {REPO_SLUG}", shell=True, cwd=BASE_DIR)
        if view.returncode != 0:
            run(
                f'gh release create v1.0 "{ZIP_PATH}" --repo {REPO_SLUG} '
                f'--title "v1.0 - llama-server CUDA sm75 + Qwen2.5-Coder 1.5B GGUF" '
                f'--notes "Descomprimir y ejecutar python3 start.py en Lightning AI o Kaggle con T4."',
                check=False
            )
        else:
            run(f'gh release upload v1.0 "{ZIP_PATH}" --repo {REPO_SLUG} --clobber', check=False)

        print("\nLISTO. Release publicado:")
        print(f"https://github.com/{REPO_SLUG}/releases/download/v1.0/{ZIP_NAME}")
    else:
        print("\nAVISO: gh no esta instalado o no tiene login.")
        print(">>> Dividiendo ZIP en partes de 90 MB para Git/LFS...")
        for part in glob.glob(f"{ZIP_PATH}.part-*"):
            os.remove(part)
        run(f'split -b 90M "{ZIP_PATH}" "{ZIP_PATH}.part-"', check=False)
        run("git lfs install", check=False)
        run('git lfs track "*.zip.part-*"', check=False)
        run("git add .gitattributes", check=False)
        run(f'git add "{ZIP_NAME}.part-*"', check=False)
        run('git commit -m "Add split package (<90MB parts) for T4 CUDA"', check=False)
        run("git push -u origin main --force", check=False)

        print("\nSi el push pide login:")
        print("  gh auth login")
        print("  python git.py")


if __name__ == "__main__":
    main()