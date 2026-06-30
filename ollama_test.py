"""
ollama_test.py
Quick connectivity check — confirms Ollama is running and llama3 is available.
Run: python ollama_test.py
"""

import ollama

MODEL = "llama3"
PROMPT = "Say hello in one short sentence."

print(f"Sending test prompt to {MODEL} via Ollama …\n")

try:
    response = ollama.chat(
        model=MODEL,
        messages=[{"role": "user", "content": PROMPT}],
    )
    reply = response["message"]["content"].strip()
    print(f"Ollama replied: {reply}\n")
    print("Connection OK — Ollama and llama3 are working.")

except Exception as e:
    if "connection" in str(e).lower() or "refused" in str(e).lower():
        print("ERROR: Cannot reach Ollama.")
        print()
        print("Fix:")
        print("  1. Open a terminal and run:  ollama serve")
        print("  2. Then pull the model:      ollama pull llama3")
        print("  3. Re-run this script.")
    else:
        print(f"ERROR: {e}")
        print()
        print("If the model is missing, run:  ollama pull llama3")
