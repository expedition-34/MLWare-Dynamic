import os
import sys
import pickle
import json
import torch
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc

# Add parent directory to path so dataset_loader can be found
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from dataset_loader import QuadTrackDataset, quad_track_collate_fn
from lstm import QuadTrackLSTM

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    BATCH_SIZE = 32  
    NUM_CLASSES = 2  
    TARGET_THRESHOLD = 0.35  # Locked at your preferred optimized slider spot

    VOCAB_SIZES = {'pids': 11, 'levels': 5, 'modules': 4, 'functions': 61}
    EMBED_DIMS = {'pids': 4, 'levels': 2, 'modules': 2, 'functions': 8}
    model_save_path = "saved_models/lstm.pt"

    print("Initializing Graphics-Enabled Evaluation Engine...")

    # --- 1. LOAD DATA ASSETS & REPLICATE SPLIT ---
    with open("dataset/quad_sequence_dataset_final.pkl", "rb") as f:
        raw_dataset = pickle.load(f)
    with open("dataset/sha_to_superfamily.json", "r") as f:
        sha_to_superfamily = json.load(f)
    with open("dataset/superfamily_id_map.json", "r") as f:
        raw_id_map = json.load(f)

    superfamily_to_idx = {name: (int(raw_id) - 1) for name, raw_id in raw_id_map.items()}
    full_dataset = QuadTrackDataset(raw_dataset, sha_to_superfamily, superfamily_to_idx)
    
    # REPLICATED SAMPLE POOL (Kept consistent with your execution step)
    torch.manual_seed(42)
    train_size = int(0.85 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    _, val_set = torch.utils.data.random_split(full_dataset, [train_size, val_size])

    val_loader = DataLoader(val_set, batch_size=BATCH_SIZE, shuffle=False, collate_fn=quad_track_collate_fn)

    # --- 2. LOAD MODEL WEIGHTS ---
    checkpoint = torch.load(model_save_path, map_location=device)
    model = QuadTrackLSTM(VOCAB_SIZES, EMBED_DIMS, hidden_dim=128, num_classes=NUM_CLASSES).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    # --- 3. INFERENCE PASSES ---
    all_targets = []
    all_malware_probabilities = []  

    with torch.no_grad():
        for inputs, targets in val_loader:
            inputs = {k: v.to(device) for k, v in inputs.items()}
            logits = model(inputs)
            
            probs = torch.softmax(logits, dim=-1)
            malware_prob = probs[:, 1].cpu().numpy()
            
            all_targets.extend(targets.numpy())
            all_malware_probabilities.extend(malware_prob)

    all_targets = np.array(all_targets)
    all_malware_probabilities = np.array(all_malware_probabilities)
    
    # Apply threshold filtering
    final_preds = (all_malware_probabilities >= TARGET_THRESHOLD).astype(int)

    # --- 4. TERMINAL METRIC DISPLAY ---
    print("\n======================= METRICS REPORT =======================")
    print(classification_report(all_targets, final_preds, target_names=["Benign", "Malware"], digits=4))
    
    cm = confusion_matrix(all_targets, final_preds)
    tn, fp, fn, tp = cm.ravel()
    fpr_points, tpr_points, _ = roc_curve(all_targets, all_malware_probabilities)
    roc_auc = auc(fpr_points, tpr_points)

    # --- 5. MATPLOTLIB GRAPH GENERATION ENGINE ---
    print("\n📊 Generating Matplotlib Graphics Plots...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # --- PLOT A: THE ROC CURVE ---
    ax1.plot(fpr_points, tpr_points, color='darkorange', lw=2, label=f'ROC Curve (AUC = {roc_auc:.4f})')
    ax1.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    ax1.set_xlim([0.0, 1.0])
    ax1.set_ylim([0.0, 1.05])
    ax1.set_xlabel('False Positive Rate (FPR)', fontsize=12)
    ax1.set_ylabel('True Positive Rate (TPR)', fontsize=12)
    ax1.set_title('Receiver Operating Characteristic (ROC)', fontsize=14, fontweight='bold')
    ax1.legend(loc="lower right", fontsize=11)
    ax1.grid(True, linestyle=':', alpha=0.6)

    # --- PLOT B: VISUAL CONFUSION MATRIX ---
    # Using a professional blue colormap layout
    im = ax2.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    ax2.set_title('Confusion Matrix Visualization', fontsize=14, fontweight='bold')
    fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    
    tick_marks = np.arange(2)
    ax2.set_xticks(tick_marks)
    ax2.set_yticks(tick_marks)
    ax2.set_xticklabels(['Predicted Benign', 'Predicted Malware'], fontsize=11)
    ax2.set_yticklabels(['Actual Benign', 'Actual Malware'], fontsize=11)
    
    # Write the numbers directly inside the boxes
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax2.text(j, i, format(cm[i, j], 'd'),
                     ha="center", va="center",
                     color="white" if cm[i, j] > thresh else "black",
                     fontsize=14, fontweight='bold')

    ax2.set_ylabel('True Label Class', fontsize=12)
    ax2.set_xlabel('Predicted Label Class', fontsize=12)
    
    plt.tight_layout()
    
    # Save the file out securely
    output_image_path = "evaluation_plots.png"
    plt.savefig(output_image_path, dpi=300)
    print(f"⭐ Success! Presentation visual plots stored cleanly at: {output_image_path}")
    plt.show()

if __name__ == "__main__":
    main()