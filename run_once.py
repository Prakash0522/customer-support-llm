from datasets import load_dataset
import pandas as pd

dataset = load_dataset("bitext/Bitext-customer-support-llm-chatbot-training-dataset")

df = pd.DataFrame(dataset["train"]).head(1500)
df = df.rename(columns={"instruction": "input", "response": "output"})
df = df[["input", "output"]]

df.to_csv("data/customer_support.csv", index=False)
print(f"✅ Saved {len(df)} samples!")
print(df.head(3))