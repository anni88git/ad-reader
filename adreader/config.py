"""Central configuration. Secrets come ONLY from environment / .env (never hard-coded)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

DATA_DIR = ROOT / "data"
ADS_DIR = DATA_DIR / "ads"
LABELS_DIR = DATA_DIR / "labels"
OUTPUTS_DIR = DATA_DIR / "outputs"
DB_PATH = DATA_DIR / "db" / "master.sqlite"

# Confidence thresholds -> field status (accuracy-first: be strict)
CONFIRM_THRESHOLD = 0.85   # >= : green, auto-filled
REVIEW_THRESHOLD = 0.50    # >= : amber, filled but flagged; below: red, left empty + flagged

# Entity matching (rapidfuzz scores 0-100)
MATCH_ACCEPT = 92          # single candidate at/above this -> link ID
MATCH_MARGIN = 6           # best must beat runner-up by this, else ambiguous -> review


@dataclass(frozen=True)
class VLMConfig:
    backend: str
    base_url: str
    api_key: str
    model: str
    verifier_model: str | None
    backup_api_key: str = ""


def verification_disabled() -> bool:
    """True when verification (stage 3) is explicitly turned off via environment variables."""
    if os.getenv("DISABLE_VERIFICATION", "").strip() == "1":
        return True
    if os.getenv("SKIP_VERIFICATION", "").strip() == "1":
        return True
    if os.environ.get("NVIDIA_VERIFIER_MODEL") == "":
        return True
    if os.environ.get("VLM_VERIFIER_MODEL") == "":
        return True
    return False


def vlm_config() -> VLMConfig:
    backend = os.getenv("VLM_BACKEND", "nvidia").strip().lower()
    if backend == "nvidia":
        return VLMConfig(
            backend=backend,
            base_url=os.getenv("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1"),
            api_key=os.getenv("NVIDIA_API_KEY", ""),
            model=os.getenv("NVIDIA_MODEL", ""),
            verifier_model=None if verification_disabled() else (os.getenv("NVIDIA_VERIFIER_MODEL") or None),
            backup_api_key=os.getenv("NVIDIA_API_KEY_BACKUP", ""),
        )
    if backend == "groq":
        return VLMConfig(
            backend=backend,
            base_url=os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1"),
            api_key=os.getenv("GROQ_API_KEY", ""),
            model=os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b"),
            verifier_model=None if verification_disabled() else (os.getenv("GROQ_VERIFIER_MODEL") or None),
        )
    if backend == "hf":
        return VLMConfig(
            backend=backend,
            base_url=os.getenv("HF_BASE_URL", "https://router.huggingface.co/v1"),
            api_key=os.getenv("HF_TOKEN", ""),
            model=os.getenv("HF_MODEL", "Qwen/Qwen2.5-VL-72B-Instruct"),
            verifier_model=None if verification_disabled() else (os.getenv("HF_VERIFIER_MODEL") or None),
        )
    if backend == "zai":
        return VLMConfig(
            backend=backend,
            base_url=os.getenv("ZAI_BASE_URL", "https://api.z.ai/api/paas/v4"),
            api_key=os.getenv("ZAI_API_KEY", ""),
            model=os.getenv("ZAI_MODEL", "glm-4.6v-flash"),
            verifier_model=None,
        )
    if backend == "cloudflare":
        acct = os.getenv("CLOUDFLARE_ACCOUNT_ID", "").strip()
        default_url = f"https://api.cloudflare.com/client/v4/accounts/{acct}/ai/v1" if acct else (
            "https://api.cloudflare.com/client/v4/accounts/${CLOUDFLARE_ACCOUNT_ID}/ai/v1"
        )
        return VLMConfig(
            backend=backend,
            base_url=os.getenv("CLOUDFLARE_BASE_URL", default_url),
            api_key=os.getenv("CLOUDFLARE_API_TOKEN", ""),
            model=os.getenv("CLOUDFLARE_MODEL", "@cf/meta/llama-4-scout-17b-16e-instruct"),
            verifier_model=None,
        )
    if backend == "openrouter":
        return VLMConfig(
            backend=backend,
            base_url=os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
            api_key=os.getenv("OPENROUTER_API_KEY", ""),
            model=os.getenv("OPENROUTER_MODEL", "nvidia/nemotron-3.5-super-vl:free"),
            verifier_model=None,
        )
    if backend == "gemini":
        return VLMConfig(
            backend=backend,
            base_url=os.getenv("GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/"),
            api_key=os.getenv("GEMINI_API_KEY", ""),
            model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
            verifier_model=None if verification_disabled() else (os.getenv("GEMINI_VERIFIER_MODEL") or "gemini-2.5-pro"),
        )
    if backend == "openai":
        return VLMConfig(
            backend=backend,
            base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
            api_key=os.getenv("OPENAI_API_KEY", ""),
            model=os.getenv("OPENAI_MODEL", "gpt-4.1"),
            verifier_model=None if verification_disabled() else (os.getenv("OPENAI_VERIFIER_MODEL") or "gpt-4.1-mini"),
        )
    if backend == "dashscope":
        return VLMConfig(
            backend=backend,
            base_url=os.getenv("DASHSCOPE_BASE_URL", "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"),
            api_key=os.getenv("DASHSCOPE_API_KEY", ""),
            model=os.getenv("DASHSCOPE_MODEL", "qwen3-vl-plus"),
            verifier_model=None if verification_disabled() else (os.getenv("DASHSCOPE_VERIFIER_MODEL") or None),
        )
    if backend == "local":
        return VLMConfig(
            backend=backend,
            base_url=os.getenv("LOCAL_BASE_URL", "http://localhost:8000/v1"),
            api_key=os.getenv("LOCAL_API_KEY", "not-needed"),
            model=os.getenv("LOCAL_MODEL", "Qwen/Qwen3-VL-8B-Instruct"),
            verifier_model=None if verification_disabled() else (os.getenv("LOCAL_VERIFIER_MODEL") or None),
        )
    raise ValueError(f"Unknown VLM_BACKEND={backend!r} (use 'nvidia', 'groq', 'hf', 'gemini', 'openai', 'local' or 'dashscope')")
