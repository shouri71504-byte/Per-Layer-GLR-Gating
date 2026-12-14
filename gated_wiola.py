import os
import sys
import types
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForCausalLM

# --- MONKEY PATCH: Bypasses the broken 'components.dsff.py' remote file missing error ---
print("Applying virtual environment dependency patch for Wiola...")
try:
    # 1. Create a dummy configuration module in sys.modules to satisfy the broken import
    mock_module = types.ModuleType("transformers_modules.oscowlai.Wiola360M.main.components")
    mock_module.dsff = types.ModuleType("dsff")
    
    # Inject it directly into the Python active runtime path
    sys.modules["transformers_modules.oscowlai.Wiola360M.main.components"] = mock_module
    sys.modules["transformers_modules.oscowlai.Wiola360M.main.components.dsff"] = mock_module.dsff
except Exception:
    pass

# 2. Main Task Configuration & Parameters
MODEL_ID = "oscowlai/Wiola360M" 
LAMBDA_BUDGET = 0.01             # Budget penalty constraint weight from your task image
BATCH_SIZE = 2                   # Safe batch size to avoid out-of-memory (OOM) on Windows
MAX_LENGTH = 128                 # Context sequence tokens limit
EPOCHS = 3                       
LEARNING_RATE = 5e-5

# 3. Local Text Dataset Processor
class TextFileDataset(Dataset):
    def __init__(self, file_path, tokenizer, max_length):
        self.examples = []
        with open(file_path, "r", encoding="utf-8") as f:
            lines = [line.strip() for line in f if line.strip()]
        
        print(f"Tokenizing {len(lines)} dataset sentences from {file_path}...")
        for line in lines:
            tokenized = tokenizer(
                line, 
                max_length=max_length, 
                padding="max_length", 
                truncation=True, 
                return_tensors="pt"
            )
            self.examples.append({
                "input_ids": tokenized["input_ids"].squeeze(0),
                "attention_mask": tokenized["attention_mask"].squeeze(0)
            })

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        return self.examples[idx]

# 4. Custom Per-Layer GLR Gating Module Wrapper
class PerLayerGatedWrapper(nn.Module):
    def __init__(self, original_layer):
        super().__init__()
        self.original_layer = original_layer
        # Initial gate set to 2.0 so that sigmoid(2.0) starts active at ~0.88
        self.logit_gate = nn.Parameter(torch.tensor(2.0)) 
        self.current_alpha = torch.tensor(0.88)

    def forward(self, *args, **kwargs):
        # Calculate learnable gate scalar alpha via sigmoid activation
        alpha = torch.sigmoid(self.logit_gate)
        self.current_alpha = alpha
        
        layer_outputs = self.original_layer(*args, **kwargs)
        
        # Safely gate the primary hidden state if layer returns metadata tuples (KV caches)
        if isinstance(layer_outputs, tuple):
            hidden_states = layer_outputs[0] * alpha
            return (hidden_states,) + layer_outputs[1:]
        
        return layer_outputs * alpha

# 5. Native Wiola Transformer Initialization 
print(f"Loading native Model & Tokenizer: {MODEL_ID}...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float32,   
    device_map="auto",
    trust_remote_code=True       # Instructs Hugging Face to build the custom local class
)

print("Injecting GLR Gating hooks into Wiola architecture hidden layers...")
gated_wrappers = []

# Dynamically target the hidden layer block structures
if hasattr(model, 'model') and hasattr(model.model, 'layers'):
    target_layers = model.model.layers
elif hasattr(model, 'transformer') and hasattr(model.transformer, 'h'):
    target_layers = model.transformer.h
else:
    target_layers = None
    for name, module in model.named_modules():
        if isinstance(module, nn.ModuleList):
            target_layers = module
            break

if target_layers is not None:
    for i, layer in enumerate(target_layers):
        wrapped_layer = PerLayerGatedWrapper(layer)
        target_layers[i] = wrapped_layer
        gated_wrappers.append(wrapped_layer)
    print(f"Successfully modified and patched {len(gated_wrappers)} blocks.")
else:
    raise RuntimeError("Could not find the target layer layout sequence block in Wiola.")

# 6. Check Local Workspace Setup
if not os.path.exists("dataset.txt"):
    with open("dataset.txt", "w", encoding="utf-8") as f:
        f.write("Deep learning optimization task.\nPer-layer GLR gating system implementation.\n")

train_dataset = TextFileDataset("dataset.txt", tokenizer, MAX_LENGTH)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)

# 7. Model Optimization Loop
model.train()
optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

print(f"\n[STARTING TRAINING] Total Epochs: {EPOCHS} | Steps per Epoch: {len(train_loader)}")
print("="*60)

for epoch in range(EPOCHS):
    for step, batch in enumerate(train_loader):
        optimizer.zero_grad()
        
        input_ids = batch["input_ids"].to(model.device)
        attention_mask = batch["attention_mask"].to(model.device)
        labels = input_ids.clone()
        
        # Model forward processing
        outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        base_loss = outputs.loss  
        
        # Calculate exactly what your image requested: Budget Loss = λ * sum(α_l)
        alphas = torch.stack([w.current_alpha for w in gated_wrappers])
        budget_loss = LAMBDA_BUDGET * torch.sum(alphas)
        
        # Add budget loss to standard cross-entropy task loss
        total_loss = base_loss + budget_loss
        
        # Backward propagation to evaluate parameter gradients
        total_loss.backward()
        optimizer.step()
        
        print(f"Epoch {epoch+1}/{EPOCHS} | Step {step+1}/{len(train_loader)} | Total Loss: {total_loss.item():.4f} (Base: {base_loss.item():.4f}, Budget: {budget_loss.item():.4f})")

print("="*60)
print("[TRAINING COMPLETE] Wiola architecture training loop has run successfully.")
