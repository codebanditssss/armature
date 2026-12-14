import json
import os


NAMES = (
    "ARMATURE_API_KEY", "ARMATURE_BASE_URL",
    "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GOOGLE_API_KEY",
    "GEMINI_API_KEY", "OPENROUTER_API_KEY", "AZURE_OPENAI_API_KEY",
    "TOGETHER_API_KEY", "GROQ_API_KEY",
)

print(json.dumps({
    "checks": {name: bool(os.environ.get(name)) for name in NAMES},
    "values_printed": False,
    "entitlement_checked": False,
    "note": "Presence is not verified entitlement. Adapter requires ARMATURE_API_KEY; "
            "ARMATURE_BASE_URL optional for an OpenAI-compatible endpoint.",
}, indent=2))
