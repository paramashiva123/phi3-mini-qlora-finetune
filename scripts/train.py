# scripts/train.py
import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    BitsAndBytesConfig,
)
from peft import LoraConfig, prepare_model_for_kbit_training, get_peft_model
from trl import SFTTrainer
import warnings

warnings.filterwarnings("ignore")

# ---------- CONFIG ----------
MODEL_ID = "microsoft/Phi-3-mini-4k-instruct"
DATASET_NAME = "mlabonne/guanaco-llama2-1k"
OUTPUT_DIR = "./phi3-mini-qlora"
HF_REPO = "parama123/phi3-mini-qlora-guanaco"   # <-- YOUR HF REPO
# ----------------------------

# 4-bit quant
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)

# Model
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    quantization_config=bnb_config,
    device_map="auto",
    trust_remote_code=True,
    torch_dtype=torch.bfloat16,
)
model = prepare_model_for_kbit_training(model)

# Tokenizer
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

# LoRA
lora_config = LoraConfig(
    r=64,
    lora_alpha=16,
    target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
    lora_dropout=0.1,
    bias="none",
    task_type="CAUSAL_LM",
    modules_to_save=["lm_head"],
)
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

# Dataset
dataset = load_dataset(DATASET_NAME, split="train")

def format_prompt(example):
    text = example["text"]
    user = text.split("### Assistant:")[0].replace("### Human:", "").strip()
    assistant = text.split("### Assistant:")[1].strip()
    messages = [
        {"role": "user", "content": user},
        {"role": "assistant", "content": assistant},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)

# Trainer
trainer = SFTTrainer(
    model=model,
    train_dataset=dataset,
    tokenizer=tokenizer,
    args=TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=3,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        fp16=True,
        logging_steps=10,
        save_strategy="epoch",
        optim="paged_adamw_32bit",
        report_to="none",
        seed=42,
    ),
    formatting_func=lambda examples: [format_prompt(ex) for ex in examples],
    max_seq_length=2048,
    packing=False,
)

trainer.train()

# Save locally
trainer.model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

# Push to HF
trainer.model.push_to_hub(HF_REPO)
tokenizer.push_to_hub(HF_REPO)
print(f"Adapter pushed to https://huggingface.co/{HF_REPO}")