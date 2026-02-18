import re
import os
import google.generativeai as genai

# Try to extract API key from app.py; otherwise expect env var GENAI_API_KEY
key = None
try:
    with open("app.py", "r", encoding="utf-8") as f:
        txt = f.read()
    m = re.search(r'genai\.configure\(api_key\s*=\s*"(.*?)"\)', txt)
    if m:
        key = m.group(1)
except Exception:
    pass

if not key:
    key = os.environ.get("GENAI_API_KEY")

if not key:
    raise SystemExit("API key not found in app.py and GENAI_API_KEY not set.")

genai.configure(api_key=key)
models = genai.list_models()
print([getattr(m, "name", str(m)) for m in models])
