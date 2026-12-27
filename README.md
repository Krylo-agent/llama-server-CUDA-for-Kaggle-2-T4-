# llama-server CUDA for Kaggle 2x T4 / Lightning AI

Repositorio: https://github.com/Krylo-agent/llama-server-CUDA-for-Kaggle-2-T4-

Paquete precompilado para GPU NVIDIA Tesla T4 (CUDA sm_75):
- llama-server precompilado (sin compilar, ~96-600 tokens/s en T4).
- Modelo Qwen2.5-Coder-1.5B-Instruct-abliterated-Q4_K_M.gguf (~1.12 GB).
- proxy_qoder.py: proxy OpenAI-compatible compatible con Qoder (/v1/chat/completions y /v1/responses).
- start.py: arranca llama-server, el proxy y 2 tuneles Cloudflare automaticamente.

## Uso rapido (Lightning AI / Kaggle con T4)

```bash
git clone https://github.com/Krylo-agent/llama-server-CUDA-for-Kaggle-2-T4-.git
cd llama-server-CUDA-for-Kaggle-2-T4-
gh release download v1.0 --repo Krylo-agent/llama-server-CUDA-for-Kaggle-2-T4- --pattern "llama-server-CUDA-T4.zip" --clobber
unzip -o llama-server-CUDA-T4.zip
python3 start.py
```

Si se descargo dividido en partes:

```bash
cat llama-server-CUDA-T4.zip.part-* > llama-server-CUDA-T4.zip
unzip -o llama-server-CUDA-T4.zip
python3 start.py
```

En Qoder usa la URL que imprime start.py (.../v1) con API Key sk-local y modelo qwen2.5-coder.
