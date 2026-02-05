from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

print("Loading AI model...")

model_name = "gpt2"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)
model.eval()

# Prompt can be loose because we enforce structure ourselves
prompt = (
    "Write a poetic description using vivid imagery and emotion."
)

inputs = tokenizer(prompt, return_tensors="pt")

with torch.no_grad():
    output_ids = model.generate(
        **inputs,
        max_new_tokens=100,  # generate extra so we can stop cleanly
        do_sample=True,
        temperature=0.9,
        top_p=0.95,
        repetition_penalty=1.2,
        no_repeat_ngram_size=3,
        pad_token_id=tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )

# Decode
decoded = tokenizer.decode(output_ids[0], skip_special_tokens=True)

# Remove the prompt from the output
generated_text = decoded[len(prompt):].strip()

# force structure
words = generated_text.split()

#~20 words, but allow a natural ending
min_words = 20
max_words = 28
selected_words = []

for word in words:
    selected_words.append(word)

    # Stop if we've reached a natural ending
    if (
        len(selected_words) >= min_words
        and any(word.endswith(p) for p in [".", "!", "?", "–"])
    ):
        break

    #safety cap
    if len(selected_words) >= max_words:
        break

words = selected_words

# insert line breaks every 5 words
lines = [
    " ".join(words[i:i+5])
    for i in range(0, len(words), 5)
]

final_poem = "\n".join(lines)

print("\nFinal generated poem:\n")
print(final_poem)
