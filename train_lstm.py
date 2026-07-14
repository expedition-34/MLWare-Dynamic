import os
import sys
import pickle
import json
import torch
import numpy as np
from torch.utils.data import DataLoader, random_split, Subset
from dataset_loader import QuadTrackDataset, quad_track_collate_fn
from lstm import QuadTrackLSTM

# --- EARLY STOPPING ENGINE ---
class EarlyStopping:
    def __init__(self, patience=3, min_delta=0.001):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = float('inf')
        self.early_stop = False

    def __call__(self, val_loss):
        if val_loss < (self.best_loss - self.min_delta):
            self.best_loss = val_loss
            self.counter = 0  
            return True       
        else:
            self.counter += 1
            print(f"   ⚠️ EarlyStopping Counter: {self.counter} out of {self.patience}")
            if self.counter >= self.patience:
                self.early_stop = True
            return False

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"LSTM Engine - 75/25 Stratified Oversampling Mode Active: {device}")
    
    torch.backends.cudnn.benchmark = True
    
    BATCH_SIZE = 128  
    EPOCHS = 20       # ~367k samples per epoch requires robust computation time
    LEARNING_RATE = 0.003 
    NUM_CLASSES = 2      

    VOCAB_SIZES = {'pids': 11, 'levels': 5, 'modules': 4, 'functions': 61}
    EMBED_DIMS = {'pids': 4, 'levels': 2, 'modules': 2, 'functions': 8}

    # --- 1. LOAD DATA ASSETS ---
    print("Loading processed files and mappings...")
    with open("dataset/quad_sequence_dataset_final.pkl", "rb") as f:
        raw_dataset = pickle.load(f)
    with open("dataset/sha_to_superfamily.json", "r") as f:
        sha_to_superfamily = json.load(f)
    with open("dataset/superfamily_id_map.json", "r") as f:
        raw_id_map = json.load(f)

    superfamily_to_idx = {name: (int(raw_id) - 1) for name, raw_id in raw_id_map.items()}
    full_dataset = QuadTrackDataset(raw_dataset, sha_to_superfamily, superfamily_to_idx)

    # Replicate exact train/validation split boundaries
    torch.manual_seed(42)
    train_size = int(0.85 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_set, val_set = random_split(full_dataset, [train_size, val_size])

    # --- 2. SEPARATE INDICES INTO UNIQUE CLASS POOLS ---
    benign_indices = []
    malware_indices = []
    
    for idx in train_set.indices:
        filename = full_dataset.filenames[idx]
        sha_key = filename.replace('.json', '') if filename.endswith('.json') else filename
        family = sha_to_superfamily.get(sha_key, "misc_other")
        if family.lower() == "benign":
            benign_indices.append(idx)
        else:
            malware_indices.append(idx)
            
    benign_indices = np.array(benign_indices)
    malware_indices = np.array(malware_indices)
    
    print(f"📊 Training Source Pool -> Benign Unique: {len(benign_indices)} | Malware Unique: {len(malware_indices)}")
    
    # Validation split remains clean and un-sampled to act as an honest indicator
    val_loader = DataLoader(
        val_set, batch_size=BATCH_SIZE, shuffle=False, 
        collate_fn=quad_track_collate_fn, num_workers=0
    )

    # --- 3. INITIALIZE MODEL ---
    model = QuadTrackLSTM(VOCAB_SIZES, EMBED_DIMS, hidden_dim=128, num_classes=NUM_CLASSES).to(device)
    criterion = torch.nn.CrossEntropyLoss() 
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    early_stopper = EarlyStopping(patience=2, min_delta=0.001)

    os.makedirs("saved_models", exist_ok=True)
    model_save_path = "saved_models/oversampled_lstm.pt"

    # --- 4. ENGINE RUNTIME LOOP ---
    for epoch in range(EPOCHS):
        # 🌟 THE ANTIOVERFITTING OVERSAMPLING STEP:
        # Scale benign indices to exactly 1/3 of the malware pool size to forge a clean 75/25 split ratio
        np.random.seed(epoch)
        target_benign_size = len(malware_indices) // 3  
        
        oversampled_benign_indices = np.random.choice(
            benign_indices, 
            size=target_benign_size, 
            replace=True
        )
        
        # Merge sets into a single streamlined training tracking layout (~367k total samples)
        full_oversampled_indices = np.concatenate([malware_indices, oversampled_benign_indices])
        
        epoch_subset = Subset(full_dataset, full_oversampled_indices)
        train_loader = DataLoader(
            epoch_subset, batch_size=BATCH_SIZE, shuffle=True,  # shuffle keeps classes evenly distributed inside batches
            collate_fn=quad_track_collate_fn, num_workers=0
        )

        model.train()
        total_train_loss = 0
        print(f"\n--- LSTM Epoch [{epoch+1:02d}/{EPOCHS}] ---")
        print(f"   Dynamic Subset Assembled: {len(epoch_subset)} rows (75% Malware / 25% Benign).")
        
        for batch_idx, (inputs, targets) in enumerate(train_loader):
            inputs = {k: v.to(device) for k, v in inputs.items()}
            targets = targets.to(device)
            
            optimizer.zero_grad()
            logits = model(inputs)
            loss = criterion(logits, targets)
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            
            total_train_loss += loss.item()
            
            if batch_idx % 100 == 0:
                b_count = (targets == 0).sum().item()
                m_count = (targets == 1).sum().item()
                print(f"  Batch [{batch_idx:05d}/{len(train_loader)}] | Loss: {loss.item():.4f} | Mix -> [Benign (Repeated): {b_count}, Malware: {m_count}]")
            
        avg_train_loss = total_train_loss / len(train_loader)

        # ==================== VALIDATION PHASE ====================
        model.eval()
        total_val_loss = 0
        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs = {k: v.to(device) for k, v in inputs.items()}
                targets = targets.to(device)
                
                logits = model(inputs)
                val_loss = criterion(logits, targets)
                total_val_loss += val_loss.item()
                
        avg_val_loss = total_val_loss / len(val_loader)
        
        print(f">> Epoch Finished! Avg Train Loss: {avg_train_loss:.4f} | Avg Val Loss: {avg_val_loss:.4f}")
        
        # Checkpoint Management
        is_improved = early_stopper(avg_val_loss)
        if is_improved:
            checkpoint = {
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_val_loss': early_stopper.best_loss
            }
            torch.save(checkpoint, model_save_path)
            print(f"   ⭐ Performance Metrics Maintained! Checkpoint Saved: {model_save_path}")

        if early_stopper.early_stop:
            print(f"🛑 Stopping training run early via EarlyStopping parameters.")
            break

    print("\n🎉 Baseline LSTM oversampled classification script complete.")

if __name__ == "__main__":
    main()