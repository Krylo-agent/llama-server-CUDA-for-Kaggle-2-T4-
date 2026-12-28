import os
import subprocess

REPO_SLUG = "Krylo-agent/llama-server-CUDA-for-Kaggle-2-T4-"
REPO_URL = f"https://github.com/{REPO_SLUG}.git"
REPO_NAME = "llama-server-CUDA-for-Kaggle-2-T4-"


def main():
    cwd = os.getcwd()
    target = os.path.join(cwd, REPO_NAME)
    if not os.path.isdir(target) and not os.path.exists(os.path.join(cwd, "setup.py")):
        subprocess.run(f"git clone {REPO_URL} {REPO_NAME}", shell=True, check=True)
        os.chdir(target)
    subprocess.run("python3 setup.py", shell=True, check=True)


if __name__ == "__main__":
    main()