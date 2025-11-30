import torch
import torch.nn as nn
import torch.optim as optim
from collections import Counter
import json
import os

# =======================
# CONFIGURATION
# =======================
VOCAB_SIZE = 2000
EMBED_DIM = 128
N_HEADS = 4
N_LAYERS = 3
D_FF = 512
MAX_SEQ_LEN = 32
BATCH_SIZE = 16
EPOCHS = 10
LEARNING_RATE = 0.0003
# Use GPU if available, otherwise fall back to CPU
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

# =======================
# TOKENIZER
# =======================
class SimpleTokenizer:
    def __init__(self, vocab_size=2000):
        self.vocab_size = vocab_size
        self.word2idx = {}
        self.idx2word = {}
        self.word_freq = Counter()
    
    def build_vocab(self, texts):
        """Build vocabulary from list of text strings"""
        for text in texts:
            words = text.lower().split()
            self.word_freq.update(words)
        
        # Keep top vocab_size words
        most_common = self.word_freq.most_common(self.vocab_size - 2)
        
        self.word2idx = {"<PAD>": 0, "<UNK>": 1}
        for idx, (word, _) in enumerate(most_common, start=2):
            self.word2idx[word] = idx
        
        self.idx2word = {idx: word for word, idx in self.word2idx.items()}
    
    def encode(self, text):
        """Convert text to token indices"""
        words = text.lower().split()
        return [self.word2idx.get(w, 1) for w in words]
    
    def decode(self, tokens):
        """Convert token indices to text"""
        words = [self.idx2word.get(t, "<UNK>") for t in tokens]
        return " ".join(words)
    
    def save(self, path):
        """Save tokenizer"""
        data = {
            "word2idx": self.word2idx,
            "idx2word": {str(k): v for k, v in self.idx2word.items()}
        }
        with open(path, "w") as f:
            json.dump(data, f)
    
    def load(self, path):
        """Load tokenizer"""
        with open(path, "r") as f:
            data = json.load(f)
        self.word2idx = data["word2idx"]
        self.idx2word = {int(k): v for k, v in data["idx2word"].items()}

# =======================
# TRANSFORMER MODEL
# =======================
class TransformerLM(nn.Module):
    def __init__(self, vocab_size, embed_dim, n_heads, n_layers, d_ff, max_seq_len):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.positional_encoding = self._create_pos_encoding(max_seq_len, embed_dim)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=n_heads,
            dim_feedforward=d_ff,
            batch_first=True,
            norm_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers, enable_nested_tensor=False)
        self.layer_norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, vocab_size)
        
        # Initialize head weights to small values
        nn.init.normal_(self.head.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.head.bias)
    
    def _create_pos_encoding(self, max_len, d_model):
        """Create positional encoding"""
        pos = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * -(torch.log(torch.tensor(10000.0)) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(pos * div_term)
        if d_model % 2:
            pe[:, 1::2] = torch.cos(pos * div_term[:-1])
        else:
            pe[:, 1::2] = torch.cos(pos * div_term)
        return pe.unsqueeze(0)
    
    def forward(self, x):
        seq_len = x.size(1)
        pos_enc = self.positional_encoding[:, :seq_len, :].to(x.device)
        x = self.embedding(x) + pos_enc
        x = self.transformer(x)
        x = self.head(x)
        return x

# =======================
# DATASET & DATALOADER
# =======================
def create_sequences(tokens, max_seq_len):
    """Create overlapping sequences for training"""
    sequences = []
    for i in range(len(tokens) - max_seq_len):
        seq = tokens[i:i + max_seq_len]
        target = tokens[i + 1:i + max_seq_len + 1]
        sequences.append((seq, target))
    return sequences

def create_batches(sequences, batch_size):
    """Create batches from sequences"""
    for i in range(0, len(sequences) - batch_size, batch_size):
        batch_seqs = [torch.tensor(s[0]) for s in sequences[i:i + batch_size]]
        batch_targets = [torch.tensor(t[1]) for t in sequences[i:i + batch_size]]
        
        seqs = torch.stack(batch_seqs)
        targets = torch.stack(batch_targets)
        yield seqs, targets

# =======================
# TRAINING
# =======================
def train_model(model, tokenizer, texts, epochs, batch_size, lr):
    """Train the model"""
    # Prepare data
    all_tokens = []
    for text in texts:
        all_tokens.extend(tokenizer.encode(text))
    
    sequences = create_sequences(all_tokens, MAX_SEQ_LEN)
    print(f"Created {len(sequences)} training sequences")
    
    # Setup training
    model = model.to(DEVICE)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    
    # Learning rate scheduler - reduces LR when loss plateaus
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)
    
    loss_fn = nn.CrossEntropyLoss()
    
    # Train
    for epoch in range(epochs):
        epoch_loss = 0
        batch_count = 0
        
        for batch_seqs, batch_targets in create_batches(sequences, batch_size):
            batch_seqs = batch_seqs.to(DEVICE)
            batch_targets = batch_targets.to(DEVICE)
            
            optimizer.zero_grad()
            logits = model(batch_seqs)
            loss = loss_fn(logits.reshape(-1, tokenizer.vocab_size), batch_targets.reshape(-1))
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            batch_count += 1
        
        avg_loss = epoch_loss / batch_count
        scheduler.step(avg_loss)
        print(f"Epoch {epoch + 1}/{epochs} - Loss: {avg_loss:.4f}")
    
    return model

# =======================
# GENERATION
# =======================
def generate_text(model, tokenizer, prompt, max_length=50, temperature=1.0, top_k=50, debug=False):
    """Generate text from a prompt with improved sampling"""
    model.eval()
    tokens = tokenizer.encode(prompt)
    
    if not tokens:
        return prompt
    
    with torch.no_grad():
        for step in range(max_length):
            # Keep only last MAX_SEQ_LEN tokens
            input_tokens = tokens[-(MAX_SEQ_LEN):] if len(tokens) > MAX_SEQ_LEN else tokens
            input_tensor = torch.tensor([input_tokens]).to(DEVICE)
            
            # Get prediction
            logits = model(input_tensor)
            next_logits = logits[0, -1, :] / temperature
            
            if debug and step < 3:
                print(f"Step {step}: logits range [{next_logits.min():.4f}, {next_logits.max():.4f}]")
            
            # Top-k sampling: only consider top k most likely tokens
            if top_k > 0:
                top_k_logits, top_k_indices = torch.topk(next_logits, min(top_k, next_logits.size(-1)))
                next_logits = torch.full_like(next_logits, float('-inf'))
                next_logits[top_k_indices] = top_k_logits
            
            # Clamp logits to prevent extreme values
            next_logits = torch.clamp(next_logits, -10, 10)
            
            probs = torch.softmax(next_logits, dim=-1)
            
            if debug and step < 3:
                print(f"Step {step}: max prob = {probs.max():.6f}, entropy approx = {-torch.sum(probs * torch.log(probs + 1e-10)):.4f}")
            
            # Handle NaN from invalid logits
            if torch.isnan(probs).any():
                probs = torch.ones(tokenizer.vocab_size) / tokenizer.vocab_size
                probs = probs.to(DEVICE)
            
            next_token = torch.multinomial(probs, 1).item()
            
            if next_token == 0 or next_token == 1:  # Stop on padding or unknown
                break
            
            tokens.append(next_token)
    
    return tokenizer.decode(tokens)

# =======================
# MAIN
# =======================
if __name__ == "__main__":
    # Load dataset from file
    dataset_file = "shakespeare_insults.txt"
    
    try:
        with open(dataset_file, "r", encoding="utf-8") as f:
            texts = [line.strip() for line in f.readlines() if line.strip()]
        print(f"Loaded {len(texts)} contexts from {dataset_file}")
    except FileNotFoundError:
        print(f"Error: {dataset_file} not found.")
        print("Make sure to run the scraper script first: python shakespeare_scraper.py")
        exit(1)
    except Exception as e:
        print(f"Error reading file: {e}")
        exit(1)
    
    # Check if model and tokenizer already exist
    model_exists = os.path.exists("transformer_lm.pth") and os.path.exists("tokenizer.json")
    
    if model_exists:
        print("Loading existing model and tokenizer...")
        model = TransformerLM(VOCAB_SIZE, EMBED_DIM, N_HEADS, N_LAYERS, D_FF, MAX_SEQ_LEN)
        model.load_state_dict(torch.load("transformer_lm.pth"))
        
        tokenizer = SimpleTokenizer(vocab_size=VOCAB_SIZE)
        tokenizer.load("tokenizer.json")
        print("Model and tokenizer loaded successfully!")
    else:
        # Build tokenizer
        print("Building tokenizer...")
        tokenizer = SimpleTokenizer(vocab_size=VOCAB_SIZE)
        tokenizer.build_vocab(texts)
        print(f"Vocabulary size: {len(tokenizer.word2idx)}")
        
        # Create model
        print("Creating model...")
        model = TransformerLM(VOCAB_SIZE, EMBED_DIM, N_HEADS, N_LAYERS, D_FF, MAX_SEQ_LEN)
        
        # Train
        print("Training model...")
        model = train_model(model, tokenizer, texts, EPOCHS, BATCH_SIZE, LEARNING_RATE)
        
        # Save
        print("Saving model...")
        torch.save(model.state_dict(), "transformer_lm.pth")
        tokenizer.save("tokenizer.json")
        print("Model and tokenizer saved!")
    
    # Test generation
    print("\n=== Generation Examples ===")
    prompts = ["to be", "all the", "out damned"]
    for prompt in prompts:
        print(f"\nPrompt: '{prompt}'")
        generated = generate_text(model, tokenizer, prompt, max_length=30, temperature=0.7, top_k=40, debug=True)
        print(f"Generated: '{generated}'")
    
    # Reload model
    # print("Reloading model...")
    # new_model = TransformerLM(VOCAB_SIZE, EMBED_DIM, N_HEADS, N_LAYERS, D_FF, MAX_SEQ_LEN)
    # new_model.load_state_dict(torch.load("transformer_lm.pth"))
    
    # tokenizer_new = SimpleTokenizer(vocab_size=VOCAB_SIZE)
    # tokenizer_new.load("tokenizer.json")
    
    # print("Model reloaded successfully!")
    # generated = generate_text(new_model, tokenizer_new, "to be", max_length=30, temperature=0.1, top_k=100)

    # print(f"Reloaded model output: '{generated}'")

    # User-supplied prompt generation
    while True:
        print("Please give the model a prompt:")
        prompt = input()
        generated = generate_text(model, tokenizer, prompt, max_length=30, temperature=0.5, top_k=100)
        print(f"The model generated: '{generated}'")
        print("Would you like to quit? (Y if yes)")
        if (input() == "Y"):
            break
    
