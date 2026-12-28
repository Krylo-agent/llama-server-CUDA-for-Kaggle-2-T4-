import glob
import os
import shutil
import site
import subprocess
import sys
import time
import zipfile

REPO_SLUG = "Krylo-agent/llama-server-CUDA-for-Kaggle-2-T4-"
REPO_NAME = "llama-server-CUDA-for-Kaggle-2-T4-"
REPO_URL = f"https://github.com/{REPO_SLUG}.git"
ZIP_NAME = "llama-server-CUDA-T4.zip"
MODEL_FILE = "Qwen2.5-Coder-1.5B-Instruct-abliterated-Q4_K_M.gguf"
RELEASE_TAGS = ["v2.1", "v2.0", "v1.0"]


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


def kill_running():
    for name in ("llama-server", "uvicorn", "cloudflared"):
        subprocess.run(f"pkill -f {name} || true", shell=True)
    time.sleep(2)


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
    raise RuntimeError("No se pudo descargar el ZIP desde ninguna release (v2.1 / v2.0 / v1.0).")


def extract_zip(project_dir, zip_path):
    kill_running()
    print(f"\n>>> Descomprimiendo {zip_path} ...")
    skip_suffixes = ("start.py", "proxy_qoder.py", "install.py", "setup.py", "git.py", "README.md")
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.namelist():
            if member.endswith(skip_suffixes):
                continue
            zf.extract(member, project_dir)

    for rel in ["llama.cpp/build/bin/llama-server", "llama-server", "cloudflared"]:
        p = os.path.join(project_dir, rel)
        if os.path.exists(p):
            os.chmod(p, 0o755)


def main():
    ensure_system_tools()
    project_dir = find_project_dir()
    os.chdir(project_dir)
    print(f"\n>>> Directorio de trabajo: {project_dir}")

    ensure_deps()
    zip_path = download_zip(project_dir, force="--force" in sys.argv)
    extract_zip(project_dir, zip_path)

    run(f'"{sys.executable}" start.py', cwd=project_dir, check=False)


if __name__ == "__main__":
    main()