'''
    
    export GROQ_API_KEY=""
    echo $GROQ_API_KEY;

    pip install groq

    Enlace: https://console.groq.com/docs/quickstart

'''

import os
from groq import Groq # type: ignore

client = Groq(
    api_key=os.environ.get("GROQ_API_KEY"),
)

# System Prompt
system_prompt = """
Eres un asistente experto en programación.
Responde de manera clara, técnica y concisa.
Cuando proporciones código, utiliza Python y explica brevemente su funcionamiento.
"""

chat_completion = client.chat.completions.create(
    messages=[
        {
            "role": "system",
            "content": system_prompt,
        },
        {
            "role": "user",
            "content": "¿Qué es un modelo de lenguaje rápido?",
        }
    ],
    model="llama-3.3-70b-versatile",
)

print(chat_completion.choices[0].message.content)