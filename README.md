# CloudGPU Developer Notebooks & Tools

Runnable Colab/Jupyter notebooks for GPU rentals (LoRA fine-tuning, PyTorch verification) and CloudGPU's OpenAI-compatible Model API on one prepaid balance.

- Rent dedicated GPUs: [cloudgpu.app/rent-gpu](https://cloudgpu.app/rent-gpu?utm_source=github&utm_medium=github&utm_campaign=v4) (per-minute billing, 1-minute minimum, stops when destroyed — current pricing on [/pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4), live availability on [/deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=github&utm_campaign=v4))
- OpenAI-compatible Model API (`https://cloudgpu.app/v1`): [cloudgpu.app/api](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4)
- Dedicated LoRA fine-tuning GPUs: [cloudgpu.app/rent-gpu-for-lora-fine-tuning](https://cloudgpu.app/rent-gpu-for-lora-fine-tuning?utm_source=github&utm_medium=github&utm_campaign=v4)
- Preconfigured templates: [ComfyUI](https://cloudgpu.app/templates/comfyui?utm_source=github&utm_medium=github&utm_campaign=v4) · [Ollama](https://cloudgpu.app/templates/ollama?utm_source=github&utm_medium=github&utm_campaign=v4) · [vLLM](https://cloudgpu.app/templates/vllm?utm_source=github&utm_medium=github&utm_campaign=v4)

> **Before Renting a GPU:** Estimate weights, KV cache, and QLoRA/LoRA/full fine-tune memory across 100 models with the [CloudGPU GPU VRAM Calculator](https://cloudgpu.app/gpu-vram-calculator?utm_source=github&utm_medium=github&utm_campaign=v4) (e.g. [Llama 3.3 70B](https://cloudgpu.app/vram/llama-3-3-70b?utm_source=github&utm_medium=github&utm_campaign=v4), [Qwen3 32B](https://cloudgpu.app/vram/qwen3-32b?utm_source=github&utm_medium=github&utm_campaign=v4), [DeepSeek R1](https://cloudgpu.app/vram/deepseek-r1?utm_source=github&utm_medium=github&utm_campaign=v4)).

## Notebooks

| Notebook | What it covers | Launch |
|---|---|---|
| [`h200-b200-llama-3-3-70b-vllm-serving-preflight.ipynb`](h200-b200-llama-3-3-70b-vllm-serving-preflight.ipynb) | H100 / H200 / B200 × Llama 3.3 70B vLLM serving VRAM preflight (BF16 vs FP8 vs INT4 AWQ, GQA KV-cache math), tuned `vllm serve` command generator & OpenAI-compatible smoke test | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cloudgpu-app/cloudgpu-notebooks/blob/main/h200-b200-llama-3-3-70b-vllm-serving-preflight.ipynb) |
| [`qwen3-32b-ollama-vs-vllm-benchmark-preflight.ipynb`](qwen3-32b-ollama-vs-vllm-benchmark-preflight.ipynb) | Qwen3-32B Ollama vs. vLLM concurrency VRAM preflight (GQA KV-cache math, FP8/Q8_0 vs BF16), launch command generator & stdlib OpenAI-compatible benchmark harness | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cloudgpu-app/cloudgpu-notebooks/blob/main/qwen3-32b-ollama-vs-vllm-benchmark-preflight.ipynb) |
| [`b200-h200-fsdp-full-finetune-preflight.ipynb`](b200-h200-fsdp-full-finetune-preflight.ipynb) | H100 / H200 / B200 BF16 full fine-tuning FSDP/ZeRO-3 per-GPU VRAM preflight (FP32 vs 8-bit AdamW), Accelerate YAML/`torchrun` generator & OOM diagnostics | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cloudgpu-app/cloudgpu-notebooks/blob/main/b200-h200-fsdp-full-finetune-preflight.ipynb) |
| [`deepseek-r1-vram-sizing-and-serving-on-rented-gpu.ipynb`](deepseek-r1-vram-sizing-and-serving-on-rented-gpu.ipynb) | DeepSeek-R1 (671B MoE & Distill 14B/32B/70B) full-expert VRAM + MLA KV-cache estimator, vLLM/SGLang launcher & reasoning smoke test | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cloudgpu-app/cloudgpu-notebooks/blob/main/deepseek-r1-vram-sizing-and-serving-on-rented-gpu.ipynb) |
| [`jupyter-pytorch-ddp-multi-gpu-on-rented-gpu.ipynb`](jupyter-pytorch-ddp-multi-gpu-on-rented-gpu.ipynb) | Multi-GPU PyTorch DDP vs FSDP/QLoRA per-GPU VRAM preflight, `torchrun` + PCIe/NVLink NCCL flags & standalone DDP skeleton | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cloudgpu-app/cloudgpu-notebooks/blob/main/jupyter-pytorch-ddp-multi-gpu-on-rented-gpu.ipynb) |
| [`vllm-fp8-kv-cache-tuning-on-rented-gpu.ipynb`](vllm-fp8-kv-cache-tuning-on-rented-gpu.ipynb) | vLLM BF16 vs FP8 KV-cache VRAM preflight, `--cudagraph-capture-sizes` / `--language-model-only` launcher builder & OpenAI-compatible health check | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cloudgpu-app/cloudgpu-notebooks/blob/main/vllm-fp8-kv-cache-tuning-on-rented-gpu.ipynb) |
| [`comfyui-sdxl-controlnet-batch-on-rented-gpu.ipynb`](comfyui-sdxl-controlnet-batch-on-rented-gpu.ipynb) | SDXL 1.0 + ControlNet batch VRAM preflight, headless ComfyUI API workflow builder & stdlib batch queue runner | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cloudgpu-app/cloudgpu-notebooks/blob/main/comfyui-sdxl-controlnet-batch-on-rented-gpu.ipynb) |
| [`ollama-openwebui-on-rented-gpu.ipynb`](ollama-openwebui-on-rented-gpu.ipynb) | Ollama GGUF + KV-cache VRAM estimator, `OLLAMA_FLASH_ATTENTION` / `q8_0` tuning, Open WebUI Docker command & OpenAI-compatible check | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cloudgpu-app/cloudgpu-notebooks/blob/main/ollama-openwebui-on-rented-gpu.ipynb) |
| [`wan2-video-comfyui-on-rented-gpu.ipynb`](wan2-video-comfyui-on-rented-gpu.ipynb) | Wan 2.1 / Wan 2.2 (1.3B & 14B) VRAM & 3D VAE decode preflight + headless ComfyUI `VAEDecodeTiled` workflow generator & validator | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cloudgpu-app/cloudgpu-notebooks/blob/main/wan2-video-comfyui-on-rented-gpu.ipynb) |
| [`lora-finetune-qwen-on-rented-gpu.ipynb`](lora-finetune-qwen-on-rented-gpu.ipynb) | CPU VRAM preflight estimator + 4-bit QLoRA (`peft` + `trl` + `bitsandbytes`) fine-tuning and adapter artifact check | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cloudgpu-app/cloudgpu-notebooks/blob/main/lora-finetune-qwen-on-rented-gpu.ipynb) |
| [`whisper-batch-transcribe-on-rented-gpu.ipynb`](whisper-batch-transcribe-on-rented-gpu.ipynb) | CPU VRAM worker sizing + `faster-whisper` batch audio transcription with VAD and `.srt`/`.json` export | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cloudgpu-app/cloudgpu-notebooks/blob/main/whisper-batch-transcribe-on-rented-gpu.ipynb) |
| [`cloudgpu-openai-api-langchain.ipynb`](cloudgpu-openai-api-langchain.ipynb) | Model discovery, streaming chat, and `ChatOpenAI` LangChain calls against `https://cloudgpu.app/v1` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cloudgpu-app/cloudgpu-notebooks/blob/main/cloudgpu-openai-api-langchain.ipynb) |
| [`chunked-cosine-cpu.ipynb`](chunked-cosine-cpu.ipynb) | CPU-only NumPy correctness test comparing chunked cosine scores and document IDs against a dense reference | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cloudgpu-app/cloudgpu-notebooks/blob/main/chunked-cosine-cpu.ipynb) |

## Compatible API request preflight

Download `index.html` and open it locally. It inspects a synthetic chat-request body and base URL without sending an API request, fetching a model catalog, loading external scripts, or saving inputs. Never paste a real key or private prompt.

It flags common mistakes such as repeated `/v1`, an endpoint path used as a base URL, malformed JSON, missing model/messages, credential-like fields and a string `stream` value.

## Disclosure

Maintained by the CloudGPU team. Replace placeholder keys with your own environment variables; never commit secrets.

## License

MIT. See [LICENSE](LICENSE).
