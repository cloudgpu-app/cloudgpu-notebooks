# CloudGPU Developer Notebooks & Tools

Runnable Colab/Jupyter notebooks for GPU rentals (LoRA fine-tuning, PyTorch verification) and CloudGPU's OpenAI-compatible Model API on one prepaid balance.

- Rent dedicated GPUs: [cloudgpu.app/rent-gpu](https://cloudgpu.app/rent-gpu?utm_source=github&utm_medium=github&utm_campaign=v4) (current pricing and per-minute or hourly billing rules on [/pricing](https://cloudgpu.app/pricing?utm_source=github&utm_medium=github&utm_campaign=v4), live availability on [/deploy](https://cloudgpu.app/deploy?utm_source=github&utm_medium=github&utm_campaign=v4))
- OpenAI-compatible Model API (`https://cloudgpu.app/v1`): [cloudgpu.app/api](https://cloudgpu.app/api?utm_source=github&utm_medium=github&utm_campaign=v4)
- Dedicated LoRA fine-tuning GPUs: [cloudgpu.app/rent-gpu-for-lora-fine-tuning](https://cloudgpu.app/rent-gpu-for-lora-fine-tuning?utm_source=github&utm_medium=github&utm_campaign=v4)

## Notebooks

| Notebook | What it covers | Launch |
|---|---|---|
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
