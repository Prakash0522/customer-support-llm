import torch
import gradio as gr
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
# Load model
# ─────────────────────────────────────────
print("📦 Loading model...")
tokenizer = GPT2Tokenizer.from_pretrained(MODEL_PATH)
tokenizer.pad_token = tokenizer.eos_token
model = GPT2LMHeadModel.from_pretrained(MODEL_PATH)
model.to(device)
model.eval()
print("✅ Model ready!")

# ─────────────────────────────────────────
# Response function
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

    if "Support:" in full_text:
        response = full_text.split("Support:")[-1].strip()
    else:
        response = full_text.strip()

    return response

# ─────────────────────────────────────────
# Gradio chat function
# ─────────────────────────────────────────
def chat(message, history):
    response = generate_response(message)
    history.append((message, response))
    return "", history

# ─────────────────────────────────────────
# Build Gradio UI
# ─────────────────────────────────────────
with gr.Blocks(title="Customer Support Chatbot", theme=gr.themes.Soft()) as demo:

    gr.Markdown("""
    # 🤖 Customer Support Automation
    ### Powered by Fine-Tuned GPT-2 LLM
    Ask any customer support question below!
    """)

    chatbot = gr.Chatbot(
        label="Support Chat",
        height=400,
        bubble_full_width=False,
    )

    with gr.Row():
        msg = gr.Textbox(
            placeholder="Type your question here... (e.g. How do I reset my password?)",
            label="Your Message",
            scale=4,
        )
        send_btn = gr.Button("Send 📨", scale=1, variant="primary")

    clear_btn = gr.Button("🗑️ Clear Chat")

    # Example questions
    gr.Examples(
        examples=[
            "How do I reset my password?",
            "Where is my order?",
            "I want a refund.",
            "My product arrived damaged.",
            "What payment methods do you accept?",
            "Do you offer free shipping?",
            "How do I return a product?",
        ],
        inputs=msg,
        label="💡 Try these examples",
    )

    # Event handlers
    msg.submit(chat, [msg, chatbot], [msg, chatbot])
    send_btn.click(chat, [msg, chatbot], [msg, chatbot])
    clear_btn.click(lambda: ([], ""), outputs=[chatbot, msg])

# ─────────────────────────────────────────
# Launch
# ─────────────────────────────────────────
if __name__ == "__main__":
    print("\n🚀 Launching Chatbot UI...")
    print("👉 Open your browser at: http://localhost:7860\n")
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False)
