# scenario_gen.py
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "mistralai/Mistral-7B-Instruct-v0.2"  # OSS LLM
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id)

prompt = """
Create a 30-second YouTube short script about a mythical phoenix rising from the ashes.
Use a cinematic storytelling tone.
"""

inputs = tokenizer(prompt, return_tensors="pt")
outputs = model.generate(**inputs, max_new_tokens=4000)
script = tokenizer.decode(outputs[0], skip_special_tokens=True)

with open("script.txt", "w") as f:
    f.write(script)
print("✅ Scenario saved: script.txt")
