# scripts/inference.py
import os
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
import torch

BASE_MODEL = "microsoft/Phi-3-mini-4k-instruct"
ADAPTER = "parama123/phi3-mini-qlora-guanaco"

# CI MODE: Run on CPU, no GPU/quantization
if os.getenv("CI") == "true":
    print("CI MODE: Running inference on CPU")
    base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype=torch.float32,
        device_map="cpu",
        trust_remote_code=True,
    )
else:
    base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )

model = PeftModel.from_pretrained(base, ADAPTER)
tokenizer = AutoTokenizer.from_pretrained(ADAPTER, trust_remote_code=True)

pipe = pipeline("text-generation", model=model, tokenizer=tokenizer, max_new_tokens=64)
output = pipe("### Human: Say 'Hello from GitHub Actions!'\n### Assistant:")[0]["generated_text"]
print(output)