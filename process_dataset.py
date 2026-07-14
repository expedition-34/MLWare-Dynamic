#%%
import pickle
import os
import sys
import json
import numpy as np
import polars as pl
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
import re
from collections import Counter

  # 5. Create your clean behavior tokens using a fast vectorized map or lambda
def build_token(row):
    if row['level'] == 'warn':
        return f"EXCEPTION::{row.get('vmi_Function', 'Unknown')}"
    else:
        return f"{row.get('vmi_ModuleName', 'Unknown')}::{row.get('vmi_FunctionName', 'Unknown')}"

def extract_dtb_from_exception(exception_str):
    """Regex helper to extract hex cr3/dtb tracking IDs from warning text blocks."""
    if not exception_str:
        return None
    match = re.search(r'(?:cr3|dtb)\s+(0x[0-9a-fA-F]+)', exception_str)
    return match.group(1) if match else None
    

def process_log_file_quadtrack(file_path, shared_mod_vocab, shared_func_vocab, vocab_lock):
    """
    Worker task: Processes, sorts, and builds a 4-track interleaved timeline using Polars.
    Completely normalizes and decouples Process, Level, Module, and Function contexts.
    Ensures that unseen modules or rare exception strings never flush the underlying API behavior to 'Unknown'.
    """
    try:
        filename = os.path.basename(file_path)
        df = pl.read_ndjson(file_path)
        if df.is_empty():
            return filename, None

        has_func = "vmi_Function" in df.columns
        has_func_name = "vmi_FunctionName" in df.columns

        if has_func and has_func_name:
            valid_func_expr = ~(pl.col("vmi_Function").is_null() & pl.col("vmi_FunctionName").is_null())
        elif has_func:
            valid_func_expr = pl.col("vmi_Function").is_not_null()
        elif has_func_name:
            valid_func_expr = pl.col("vmi_FunctionName").is_not_null()
        else:
            return filename, None

        df = df.filter((pl.col("level") != "debug") & (pl.col("msg") != "hookCallback hit") & valid_func_expr)
        if df.is_empty():
            return filename, None

        df = df.sort("vmi_ts")

        # 1. TRACK 1: PROCESS ID TRACK
        if "vmi_ProcessDtb" not in df.columns:
            df = df.with_columns(pl.lit(None).alias("vmi_ProcessDtb"))

        null_count_val = df["vmi_ProcessDtb"].null_count()
        if hasattr(null_count_val, "item"):
            null_count_val = null_count_val.item()
            
        if null_count_val == len(df) and "vmi_Exception" in df.columns:
            df = df.with_columns(pl.col("vmi_Exception").map_elements(extract_dtb_from_exception, return_dtype=pl.String).alias("vmi_ProcessDtb"))

        df = df.with_columns(pl.col("vmi_ProcessDtb").forward_fill().backward_fill().fill_null(pl.lit("FALLBACK_PID")))

        # FIX: Replaced the slow Python 'for dtb in df' loop with lightning-fast native Polars operators!
        unique_dtbs_ordered = (
            df.select("vmi_ProcessDtb")
            .unique(maintain_order=True)
            .filter(pl.col("vmi_ProcessDtb") != "FALLBACK_PID")["vmi_ProcessDtb"]
            .to_list()
        )
        
        MAX_ALLOWED_PROCESSES = 8
        relative_pid_map = {dtb: f"PROC_{i}" if i < MAX_ALLOWED_PROCESSES else "PROC_MAX" for i, dtb in enumerate(unique_dtbs_ordered)}
        relative_pid_map["FALLBACK_PID"] = "PROC_FALLBACK"

        pid_numeric_map = {f"PROC_{i}": i for i in range(8)}
        pid_numeric_map["PROC_MAX"] = 8
        pid_numeric_map["PROC_FALLBACK"] = 9

        df = df.with_columns(
            pl.col("vmi_ProcessDtb").replace(relative_pid_map, default="PROC_FALLBACK").replace(pid_numeric_map, default=9).cast(pl.Int32).alias("encoded_pid")
        )

        # 2. TRACK 2: EXECUTION LEVEL TRACK
        df = df.with_columns(
            pl.when(pl.col("level") == "warn").then(pl.lit(1)).otherwise(pl.lit(0)).cast(pl.Int32).alias("encoded_level")
        )

        # 3. FIX: Re-injected the missing Polars column expression definitions here!
        func_col = pl.col("vmi_Function").fill_null("Unknown") if has_func else pl.lit("Unknown")
        func_name_col = pl.col("vmi_FunctionName").fill_null("Unknown") if has_func_name else pl.lit("Unknown")

        # DECOUPLE MODULES AND FUNCTIONS FOR TRACKS 3 & 4
        df = df.with_columns([
            pl.when(pl.col("level") == "warn").then(pl.lit("EXCEPTION_EVENT"))
            .otherwise(
                pl.col("vmi_ModuleName") if "vmi_ModuleName" in df.columns 
                else (pl.col("vmi_Library") if "vmi_Library" in df.columns else pl.lit("Unknown"))
            ).fill_null("Unknown").alias("mod_token"),
            
            pl.when(pl.col("level") == "warn").then(func_col)
            .otherwise(func_name_col).fill_null("Unknown").alias("func_token")
        ])

        # 4. TRACK 3: MODULE ENCODING
        unique_modules = df["mod_token"].unique().to_list()
        with vocab_lock:
            for mod in unique_modules:
                if mod not in shared_mod_vocab:
                    shared_mod_vocab[mod] = len(shared_mod_vocab) + 1
        local_mod_map = {mod: shared_mod_vocab[mod] for mod in unique_modules}
        df = df.with_columns(pl.col("mod_token").replace(local_mod_map, default=0).cast(pl.Int32).alias("encoded_mod"))

        # 5. TRACK 4: FUNCTION ENCODING
        unique_funcs = df["func_token"].unique().to_list()
        with vocab_lock:
            for func in unique_funcs:
                if func not in shared_func_vocab:
                    shared_func_vocab[func] = len(shared_func_vocab) + 1
        local_func_map = {func: shared_func_vocab[func] for func in unique_funcs}
        df = df.with_columns(pl.col("func_token").replace(local_func_map, default=0).cast(pl.Int32).alias("encoded_func"))

        # 6. PACK QUAD-TRACK TIMELINE
        return filename, {
            "pids": df["encoded_pid"].to_numpy(),
            "levels": df["encoded_level"].to_numpy(),
            "modules": df["encoded_mod"].to_numpy(),
            "functions": df["encoded_func"].to_numpy()
        }
    except Exception as e:
        print(f"Error processing worker file {os.path.basename(file_path)}: {e}")
        return os.path.basename(file_path), None

def process_all_files_pipeline(directory_path):
    if not os.path.exists(directory_path):
        print(f"Directory {directory_path} does not exist.")
        return None, None, None

    file_paths = [
        os.path.join(directory_path, f) 
        for f in os.listdir(directory_path) 
        if f.endswith('.json') or f.endswith('.jsonl')
    ]
    total_files = len(file_paths)
    print(f"Discovered {total_files} log files to process.")
    print(f"Launching process pool utilizing {os.cpu_count()} parallel worker processes...")
    
    # 1. Start the central multiprocessing manager server
    with multiprocessing.Manager() as manager: 
        # 2. FIX: Initialize TWO separate shared vocabularies for Modules and Functions!
        shared_mod_vocab = manager.dict()
        shared_func_vocab = manager.dict()
        vocab_lock = manager.Lock()
        
        # Globally reserve index 0 for padding/unknown tokens in both vocabularies
        shared_mod_vocab["PADDING_OR_UNKNOWN"] = 0
        shared_func_vocab["PADDING_OR_UNKNOWN"] = 0
        
        master_dataset = {}
        
        # 3. Fire up the parallel worker loop
        with ProcessPoolExecutor(max_workers=os.cpu_count()) as executor:
            # FIX: Target the 'quadtrack' worker function and feed it the two explicit vocab proxies!
            future_to_file = {
                executor.submit(
                    process_log_file_quadtrack, 
                    path, 
                    shared_mod_vocab, 
                    shared_func_vocab, 
                    vocab_lock
                ): path for path in file_paths
            }
            print(f"Submitted {len(future_to_file)} tasks to the process pool. Awaiting results...")
            processed_count = 0
            for future in as_completed(future_to_file):
                try:
                    filename, file_tracks = future.result()
                    
                    if file_tracks is not None:
                        master_dataset[filename] = file_tracks
                        
                    processed_count += 1
                    if processed_count % 100 == 0 or processed_count == total_files:
                        print(f"Progress: [{processed_count}/{total_files}] files fully encoded into quad tracks.")
                        
                except Exception as e:
                    file_err = future_to_file[future]
                    print(f"Execution failure on file {os.path.basename(file_err)}: {e}")

        # 4. Cast both proxy dictionary states back to native, static local Python dicts
        final_mod_vocab = dict(shared_mod_vocab)
        final_func_vocab = dict(shared_func_vocab)
        
    print(f"\n--- Extraction & Alignment Phase Complete ---")
    print(f"Successfully tracked sequences for {len(master_dataset)} malware binaries.")
    print(f"Total unique Module classes discovered: {len(final_mod_vocab)}")
    print(f"Total unique Function classes discovered: {len(final_func_vocab)}")
    
    # Returns the master dataset dictionary alongside BOTH distinct vocab matrices
    return master_dataset, final_mod_vocab, final_func_vocab


if __name__ == "__main__":
    dataset, mod_vocab, func_vocab = process_all_files_pipeline(
        directory_path="<<data_location>>",
    )
    print("Saving binary dataset to sequence_dataset.pkl...")
    with open("dataset/quad_sequence_dataset.pkl", "wb") as f:
        pickle.dump(dataset, f, protocol=pickle.HIGHEST_PROTOCOL)
        
    # Save both vocabulary mapping layers for later deployment lookups
    print("Saving individual vocab matrices...")
    with open("dataset/mod_vocab.json", "w", encoding="utf-8") as f:
        json.dump(mod_vocab, f, indent=4)
        
    with open("dataset/func_vocab.json", "w", encoding="utf-8") as f:
        json.dump(func_vocab, f, indent=4)
        
    print("All extraction operations closed successfully! Ready for the PyTorch DataLoader track.")


    inv_func_vocab = {v: k for k, v in func_vocab.items()}

    # 2. First Pass: Count global function frequencies
    print("Calculating global function frequencies...")
    global_counts = Counter()
    for filename, tracks in dataset.items():
        global_counts.update(tracks["functions"])

    # Set your minimum threshold (e.g., must appear at least 10 times globally)
    MIN_THRESHOLD = 10
    rare_indices = {idx for idx, count in global_counts.items() if count < MIN_THRESHOLD}
    print(f"Pruning {len(rare_indices)} rare functions out of {len(func_vocab)} total.")

    # 3. Second Pass: Filter Vocabulary and Compress Consecutive Repeating Loops
    print("Filtering rare APIs and compressing consecutive loops...")
    final_dataset = {}
    MAX_CONSECUTIVE = 3  # Cap back-to-back repetitions of the exact same step

    for filename, tracks in dataset.items():
        pids = tracks["pids"]
        levels = tracks["levels"]
        modules = tracks["modules"]
        funcs = tracks["functions"].copy()
        
        # Map rare functions to 0 (Unknown) right away
        mask = np.isin(funcs, list(rare_indices))
        funcs[mask] = 0
        
        # Run-length compression: Detect where consecutive elements are identical across all tracks
        keep_indices = []
        consecutive_count = 1
        
        # Store the first step
        if len(pids) > 0:
            keep_indices.append(0)
            
        for i in range(1, len(pids)):
            # Check if the current time step is identical to the previous one across ALL 4 tracks
            is_duplicate = (
                pids[i] == pids[i-1] and
                levels[i] == levels[i-1] and
                modules[i] == modules[i-1] and
                funcs[i] == funcs[i-1]
            )
            
            if is_duplicate:
                consecutive_count += 1
                if consecutive_count <= MAX_CONSECUTIVE:
                    keep_indices.append(i)
            else:
                consecutive_count = 1
                keep_indices.append(i)
                
        # Slice the original arrays down to only the kept indices
        keep_idx_arr = np.array(keep_indices, dtype=np.int32)
        
        final_dataset[filename] = {
            "pids": pids[keep_idx_arr],
            "levels": levels[keep_idx_arr],
            "modules": modules[keep_idx_arr],
            "functions": funcs[keep_idx_arr]
        }

    # 4. Rebuild the tight function vocabulary mapping
    clean_func_vocab = {"PADDING_OR_UNKNOWN": 0}
    new_idx = 1
    for idx, count in global_counts.items():
        if idx != 0 and idx not in rare_indices:
            orig_name = inv_func_vocab[idx]
            clean_func_vocab[orig_name] = new_idx
            
            # Remap the indices in the dataset arrays to be sequential
            for filename, tracks in final_dataset.items():
                tracks["functions"][tracks["functions"] == idx] = new_idx
            new_idx += 1

    # 5. Save final clean outputs
    print("\nSaving finalized multi-track configurations...")
    with open("dataset/quad_sequence_dataset_final.pkl", "wb") as f:
        pickle.dump(final_dataset, f, protocol=pickle.HIGHEST_PROTOCOL)

    with open("dataset/func_vocab_final.json", "w") as f:
        json.dump(clean_func_vocab, f, indent=4)

    # Print out a quick comparison of what happened to that specific file row
    if "13986f08a0a4f915dc8126240e1a33b5841ff539c584b08ddc6a8472ec36f3bd.json" in final_dataset:
        old_len = len(dataset["13986f08a0a4f915dc8126240e1a33b5841ff539c584b08ddc6a8472ec36f3bd.json"]["pids"])
        new_len = len(final_dataset["13986f08a0a4f915dc8126240e1a33b5841ff539c584b08ddc6a8472ec36f3bd.json"]["pids"])
        print(f"Sample row compressed from length {old_len} down to {new_len}!")