import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer

# ─────────────────────────────────────────
# Detect device
# ─────────────────────────────────────────
if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

MODEL_PATH = "models/fine_tuned_model"

# ─────────────────────────────────────────
# Load fine-tuned model
# ─────────────────────────────────────────
print("📦 Loading fine-tuned model...")
tokenizer = GPT2Tokenizer.from_pretrained(MODEL_PATH)
tokenizer.pad_token = tokenizer.eos_token
model = GPT2LMHeadModel.from_pretrained(MODEL_PATH)
model.to(device)
model.eval()
print("✅ Model ready!\n")

# ─────────────────────────────────────────
# Response generation function
# ─────────────────────────────────────────
def generate_response(customer_query: str, max_new_tokens: int = 80) -> str:
    prompt = f"Customer: {customer_query}\nSupport:"
    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    full_text = tokenizer.decode(outputs[0], skip_special_tokens=True)

    # Extract only the support response part
    if "Support:" in full_text:
        response = full_text.split("Support:")[-1].strip()
    else:
        response = full_text.strip()

    return response

# ─────────────────────────────────────────
# Test with sample queries
# ─────────────────────────────────────────
test_queries = [
    "How do I reset my password?",
    "Where is my order?",
    "I want a refund.",
    "My product arrived damaged.",
]

print("=" * 60)
print("🧪 TESTING FINE-TUNED MODEL")
print("=" * 60)

for query in test_queries:
    print(f"\n👤 Customer : {query}")
    response = generate_response(query)
    print(f"🤖 Support  : {response}")
    print("-" * 60)

# ─────────────────────────────────────────
# Interactive mode
# ─────────────────────────────────────────
print("\n💬 Interactive Mode (type 'exit' to quit)")
print("=" * 60)

while True:
    user_input = input("\n👤 You: ").strip()
    if user_input.lower() in ["exit", "quit", "q"]:
        print("👋 Goodbye!")
        break
    if not user_input:
        continue
    response = generate_response(user_input)
    print(f"🤖 Bot: {response}")
