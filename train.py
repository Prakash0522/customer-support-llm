import os
import torch
import pandas as pd
from transformers import (
    GPT2LMHeadModel,
    GPT2Tokenizer,
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling,
)
from torch.utils.data import Dataset

# ─────────────────────────────────────────
# Detect device (Apple Silicon MPS / CPU)
# ─────────────────────────────────────────
if torch.backends.mps.is_available():
    device = torch.device("mps")
    print("✅ Using Apple Silicon MPS (GPU)")
elif torch.cuda.is_available():
    device = torch.device("cuda")
    print("✅ Using CUDA GPU")
else:
    device = torch.device("cpu")
    print("⚠️  Using CPU (slower but works fine)")

# ─────────────────────────────────────────
# Config
# ─────────────────────────────────────────
MODEL_NAME   = "gpt2"          # lightweight, runs easily on Mac
DATA_PATH    = "data/customer_support.csv"
OUTPUT_DIR   = "models/fine_tuned_model"
MAX_LENGTH   = 128
EPOCHS       = 3
BATCH_SIZE   = 4
LEARNING_RATE = 5e-5

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ─────────────────────────────────────────
# Load tokenizer & model
# ─────────────────────────────────────────
print("\n📦 Loading GPT-2 model and tokenizer...")
tokenizer = GPT2Tokenizer.from_pretrained(MODEL_NAME)
tokenizer.pad_token = tokenizer.eos_token   # GPT-2 has no pad token by default

model = GPT2LMHeadModel.from_pretrained(MODEL_NAME)
model.to(device)
print("✅ Model loaded!")

# ─────────────────────────────────────────
# Dataset class
# ─────────────────────────────────────────
class CustomerSupportDataset(Dataset):
    def __init__(self, csv_path, tokenizer, max_length=128):
        df = pd.read_csv(csv_path)
        self.examples = []

        for _, row in df.iterrows():
            # Format: "Customer: <query>\nSupport: <response><eos>"
            text = f"Customer: {row['input']}\nSupport: {row['output']}{tokenizer.eos_token}"
            encoding = tokenizer(
                text,
                max_length=max_length,
                truncation=True,
                padding="max_length",
                return_tensors="pt",
            )
            self.examples.append({
                "input_ids":      encoding["input_ids"].squeeze(),
                "attention_mask": encoding["attention_mask"].squeeze(),
            })

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        return self.examples[idx]

# ─────────────────────────────────────────
# Load dataset
# ─────────────────────────────────────────
print("\n📂 Loading dataset...")
dataset = CustomerSupportDataset(DATA_PATH, tokenizer, MAX_LENGTH)
print(f"✅ Dataset loaded: {len(dataset)} samples")

# ─────────────────────────────────────────
# Training arguments
# ─────────────────────────────────────────
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    num_train_epochs=EPOCHS,
    per_device_train_batch_size=BATCH_SIZE,
    learning_rate=LEARNING_RATE,
    save_steps=50,
    save_total_limit=2,
    logging_steps=10,
    prediction_loss_only=True,
    report_to="none",                # disable wandb
)

data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer,
    mlm=False,   # GPT-2 is causal LM, not masked
)

# ─────────────────────────────────────────
# Train
# ─────────────────────────────────────────
print("\n🚀 Starting fine-tuning...")
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
    data_collator=data_collator,
)

trainer.train()

# ─────────────────────────────────────────
# Save model
# ─────────────────────────────────────────
model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
print(f"\n✅ Model saved to '{OUTPUT_DIR}'")
print("🎉 Fine-tuning complete! Run 'python inference.py' to test it.")
