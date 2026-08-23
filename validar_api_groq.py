import os
from dotenv import load_dotenv
from groq import Groq

# Limpiar variable anterior
if 'GROQ_API_KEY' in os.environ:
    del os.environ['GROQ_API_KEY']

# Cargar del archivo
load_dotenv(override=True)

api_key = os.environ.get("GROQ_API_KEY")
print(f"API Key: {api_key[:30]}..." if api_key else "NO API KEY")

try:
    client = Groq(api_key=api_key)
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": "Hi"}],
        max_tokens=5
    )
    print("✓ SUCCESS - API Key válida!")
except Exception as e:
    print(f"✗ ERROR: {e}")
