import os
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer
import matplotlib.pyplot as plt
MODEL_ID = "oscowlai/Wiola360M" 
LAMBDA_BUDGET = 0.01            
BATCH_SIZE = 2                   
MAX_LENGTH = 128                 
EPOCHS = 100                     
LEARNING_RATE = 5e-4             


class TextFileDataset(Dataset):
    def __init__(self, file_path, tokenizer, max_length):
        self.examples = []
        with open(file_path, "r", encoding="utf-8") as f:
            lines = [line.strip() for line in f if line.strip()]
        
        print(f"Tokenizing {len(lines)} dataset sentences from {file_path}...")
        for line in lines:
            tokenized = tokenizer(
                line, max_length=max_length, padding="max_length", truncation=True, return_tensors="pt"
            )
            self.examples.append({
                "input_ids": tokenized["input_ids"].squeeze(0),
                "attention_mask": tokenized["attention_mask"].squeeze(0)
            })

    def __len__(self): return len(self.examples)
    def __getitem__(self, idx): return self.examples[idx]


class PurePyTorchGatedLayer(nn.Module):
    def __init__(self, d_model=1024, initial_logit=2.0):
        super().__init__()
        self.layernorm = nn.LayerNorm(d_model)
        self.linear1 = nn.Linear(d_model, d_model * 4)
        self.linear2 = nn.Linear(d_model * 4, d_model)
        # Staggered initialization enables distinct tracking lines across layers
        self.logit_gate = nn.Parameter(torch.tensor(initial_logit))
        self.current_alpha = torch.tensor(0.88)

    def forward(self, h):
        alpha = torch.sigmoid(self.logit_gate)
        self.current_alpha = alpha
        residual = h
        h_norm = self.layernorm(h)
        recurrence_output = torch.tanh(self.linear2(torch.relu(self.linear1(h_norm))))
        return residual + alpha * recurrence_output


class PureWiolaGatedNetwork(nn.Module):
    def __init__(self, num_layers=6, d_model=1024, vocab_size=151936):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        # Give every hidden layer block a unique starting logit value
        logits_init = [2.5, 2.2, 2.0, 1.8, 1.5, 1.2]
        self.layers = nn.ModuleList([PurePyTorchGatedLayer(d_model, logits_init[i]) for i in range(num_layers)])
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, input_ids):
        h = self.embed(input_ids)
        for layer in self.layers:
            h = layer(h)
        logits = self.head(h)
        return logits


print(f"Loading tokenizer from: {MODEL_ID}...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = PureWiolaGatedNetwork()

if not os.path.exists("dataset.txt"):
    with open("dataset.txt", "w", encoding="utf-8") as f:
        f.write("Deep learning optimization task.\nPer-layer GLR gating system implementation.\n")

train_dataset = TextFileDataset("dataset.txt", tokenizer, MAX_LENGTH)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)


model.train()


gate_params = [layer.logit_gate for layer in model.layers]
base_params = [p for n, p in model.named_parameters() if "logit_gate" not in n]


optimizer = torch.optim.AdamW([
    {"params": base_params, "lr": LEARNING_RATE},
    {"params": gate_params, "lr": 0.04}  
])
criterion = nn.CrossEntropyLoss()

gate_history_logs = [[] for _ in range(len(model.layers))]

print(f"\n[STARTING TRAINING] Running for {EPOCHS} Epochs...")
print("="*60)

for epoch in range(EPOCHS):
    for step, batch in enumerate(train_loader):
        optimizer.zero_grad()
        input_ids = batch["input_ids"]
        labels = input_ids.clone()
        
        logits = model(input_ids)
        base_loss = criterion(logits.view(-1, logits.view(-1, logits.size(-1)).size(-1)), labels.view(-1))
        
        alphas = torch.stack([layer.current_alpha for layer in model.layers])
        budget_loss = LAMBDA_BUDGET * torch.sum(alphas)
        total_loss = base_loss + budget_loss
        
        total_loss.backward()
        optimizer.step()
        
        
        for idx, layer in enumerate(model.layers):
            gate_history_logs[idx].append(layer.current_alpha.item())
        
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"Epoch {epoch+1:03d}/{EPOCHS} | Total Loss: {total_loss.item():.4f} (Base: {base_loss.item():.4f}, Budget: {budget_loss.item():.4f})")

print("="*60)
print("Training phase finished. Creating structural trajectory graph plots...")


plt.figure(figsize=(10, 5))
for idx, history in enumerate(gate_history_logs):
    plt.plot(history, label=f"Layer {idx+1}")
plt.axhline(y=0.1, color='red', linestyle='--', label='Task Threshold (0.1)')
plt.title("Per-Layer Gating Parameters (Alpha) Value History Trajectory")
plt.xlabel("Training Step Progression")
plt.ylabel("Alpha Gate Activation Float Value")
plt.ylim(0, 1.0) 
plt.legend()
plt.grid(True)

plt.savefig("gate_history_plot.png")
print("[SUCCESS] Deliverable asset 'gate_history_plot.png' compiled successfully.")
