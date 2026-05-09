import torch
import pandas as pd
from transformers import GPT2LMHeadModel, GPT2Tokenizer
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from rouge_score import rouge_scorer
import nltk
nltk.download('punkt')
nltk.download('punkt_tab')

MODEL_PATH = "models/fine_tuned_model"
DATA_PATH  = "data/customer_support.csv"

# Load model
print("Loading model...")
tokenizer = GPT2Tokenizer.from_pretrained(MODEL_PATH)
tokenizer.pad_token = tokenizer.eos_token
model = GPT2LMHeadModel.from_pretrained(MODEL_PATH)
model.eval()

def generate_response(query):
    prompt = f"Customer: {query}\nSupport:"
    inputs = tokenizer(prompt, return_tensors="pt")
    with torch.no_grad():
        outputs = model.generate(
            **inputs, max_new_tokens=80, do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    full = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return full.split("Support:")[-1].strip() if "Support:" in full else full.strip()

# Load test samples (use last 50 as test set)
df = pd.read_csv(DATA_PATH).tail(50)

bleu_scores  = []
rouge_scores = []
scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
smoother = SmoothingFunction().method1

print("Evaluating on 50 samples...")
for i, row in df.iterrows():
    generated = generate_response(row['input'])
    reference = row['output']

    # BLEU
    ref_tokens  = reference.lower().split()
    gen_tokens  = generated.lower().split()
    bleu = sentence_bleu([ref_tokens], gen_tokens, smoothing_function=smoother)
    bleu_scores.append(bleu)

    # ROUGE-L
    score = scorer.score(reference, generated)
    rouge_scores.append(score['rougeL'].fmeasure)

    if i % 10 == 0:
        print(f"  Sample {i}: BLEU={bleu:.3f}  ROUGE-L={score['rougeL'].fmeasure:.3f}")

print(f"\n✅ RESULTS")
print(f"   Average BLEU   : {sum(bleu_scores)/len(bleu_scores):.4f}")
print(f"   Average ROUGE-L: {sum(rouge_scores)/len(rouge_scores):.4f}")
print(f"   Samples tested : {len(df)}")