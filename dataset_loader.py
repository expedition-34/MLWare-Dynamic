import torch
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence

MAX_SEQ_LEN = 1500

class QuadTrackDataset(Dataset):
    def __init__(self, raw_dataset, sha_to_superfamily, superfamily_to_idx):
        self.data = raw_dataset
        self.sha_to_superfamily = sha_to_superfamily
        self.superfamily_to_idx = superfamily_to_idx
        
        self.filenames = []
        for k in raw_dataset.keys():
            sha_key = k.replace('.json', '') if k.endswith('.json') else k
            if sha_key in sha_to_superfamily:
                self.filenames.append(k)

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        filename = self.filenames[idx]
        tracks = self.data[filename]
        
        sha_key = filename.replace('.json', '') if filename.endswith('.json') else filename
        superfamily_name = self.sha_to_superfamily.get(sha_key, "misc_other")
        
        
        if superfamily_name.lower() == "benign":
            target_label = 0
        else:
            target_label = 1
        
        # print(f"Loading file: {filename} | Superfamily: {superfamily_name} | Label: {target_label}")

        pids    = torch.tensor(tracks['pids'][:MAX_SEQ_LEN],      dtype=torch.long)
        levels  = torch.tensor(tracks['levels'][:MAX_SEQ_LEN],    dtype=torch.long)
        modules = torch.tensor(tracks['modules'][:MAX_SEQ_LEN],   dtype=torch.long)
        funcs   = torch.tensor(tracks['functions'][:MAX_SEQ_LEN], dtype=torch.long)

        return pids, levels, modules, funcs, target_label


def quad_track_collate_fn(batch):
    pids, levels, modules, funcs, labels = zip(*batch)
    
    padded_pids = pad_sequence(pids, batch_first=True, padding_value=0)
    padded_levels = pad_sequence(levels, batch_first=True, padding_value=0)
    padded_modules = pad_sequence(modules, batch_first=True, padding_value=0)
    padded_funcs = pad_sequence(funcs, batch_first=True, padding_value=0)
    
    lengths = torch.tensor([len(x) for x in funcs], dtype=torch.long)
    
    return {
        "pids": padded_pids,
        "levels": padded_levels,
        "modules": padded_modules,
        "functions": padded_funcs,
        "lengths": lengths
    }, torch.tensor(labels, dtype=torch.long)