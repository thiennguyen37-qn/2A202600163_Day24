"""Shared config for Lab 24 — dùng NVIDIA NIM (OpenAI-compatible)."""

import os
from dotenv import load_dotenv

load_dotenv()

NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY", "")
NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"

GENERATOR_MODEL = "meta/llama-3.1-8b-instruct"
JUDGE_MODEL     = "meta/llama-3.1-8b-instruct"
EMBED_MODEL     = "nvidia/nv-embedqa-e5-v5"  # dùng NVIDIAEmbeddings, không phải OpenAIEmbeddings

DATA_DIR = os.path.join(
    os.path.dirname(__file__),
    "lab18-production-rag", "data"
)
