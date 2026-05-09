# 🤖 Customer Support Automation Using Fine-Tuned LLMs

A complete project to fine-tune GPT-2 on customer support data and deploy it as a chatbot — runs fully on Mac (CPU or Apple Silicon MPS).

---

## 📁 Project Structure

```
customer-support-llm/
├── data/
│   └── customer_support.csv    ← auto-generated dataset
├── models/
│   └── fine_tuned_model/       ← saved after training
├── create_dataset.py           ← Step 1: generate dataset
├── train.py                    ← Step 2: fine-tune the model
├── inference.py                ← Step 3: test in terminal
├── app.py                      ← Step 4: launch chatbot UI
├── requirements.txt
└── README.md
```

---

## 🚀 How to Run (Step by Step)

### Step 0 — Install Python (if not installed)
Download from https://www.python.org/downloads/

Check version:
```bash
python3 --version   # should be 3.8+
```

---

### Step 1 — Set Up Project

Open Terminal on your Mac and run:

```bash
# Clone or create project folder
mkdir customer-support-llm
cd customer-support-llm

# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

---

### Step 2 — Create Dataset

```bash
python create_dataset.py
```
✅ This creates `data/customer_support.csv` with 25 sample Q&A pairs.

---

### Step 3 — Fine-Tune the Model

```bash
python train.py
```
⏱️ Takes ~5-10 minutes on Mac CPU / ~2-3 minutes on Apple Silicon MPS.
✅ Saves model to `models/fine_tuned_model/`

---

### Step 4 — Test in Terminal

```bash
python inference.py
```
✅ Tests the model and enters interactive chat mode.

---

### Step 5 — Launch Chatbot UI

```bash
python app.py
```
✅ Opens at: http://localhost:7860

---

## 💡 Tips

- **Apple Silicon Mac (M1/M2/M3)?** — Training uses MPS automatically (faster!)
- **Intel Mac?** — Uses CPU, still works fine
- **Want better results?** — Add more rows to `data/customer_support.csv` and retrain
- **To stop the chatbot** — Press `Ctrl+C` in Terminal

---

## 📊 Evaluation Metrics Used

| Metric | Purpose |
|--------|---------|
| Training Loss | Measures how well the model is learning |
| BLEU Score | Compares generated vs expected responses |
| ROUGE Score | Measures recall of important words |

---

## 🛠️ Tech Stack

| Tool | Purpose |
|------|---------|
| Python 3.8+ | Core language |
| Hugging Face Transformers | GPT-2 model & training |
| PyTorch | Deep learning backend |
| Gradio | Chatbot web UI |
| Pandas | Data handling |

---

## 👨‍💻 Author
Customer Support Automation Using Fine-Tuned LLMs — Student Project
