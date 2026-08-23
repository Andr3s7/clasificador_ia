import os
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

api_key = os.environ.get("GROQ_API_KEY")
print(f"FULL API KEY: {api_key}")
print(f"LENGTH: {len(api_key) if api_key else 0}")
print(f"STARTS WITH gsk_: {api_key.startswith('gsk_') if api_key else False}")

try:
    client = Groq(api_key=api_key)
    
    # Test 1: Simple message
    print("\nTest 1: Mensaje simple...")
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": "Di 'funcionando'"}],
        max_tokens=10
    )
    print(f"✓ EXITOSO: {response.choices[0].message.content}")
    
    # Test 2: Con contexto
    print("\nTest 2: Con contexto...")
    response2 = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": "Eres un asistente de ML"},
            {"role": "user", "content": "¿Qué es K-NN?"}
        ],
        max_tokens=20
    )
    print(f"✓ EXITOSO: {response2.choices[0].message.content[:50]}...")
    
except Exception as e:
    print(f"✗ ERROR: {type(e).__name__}: {e}")
    import traceback
    traceback.print_exc()
