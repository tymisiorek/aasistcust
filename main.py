import os
import sys
import json
import torch
from pathlib import Path
from torch.utils.data import DataLoader
from data_utils import Dataset_Custom
from models.AASIST import Model
import torch.nn.functional as F

AUDIO_DIR = r"C:\Projects\capstone\capstone-blue-08\testing\audio"
CONFIG_PATH = r"C:\Projects\aasistcust\config\AASIST.conf"
WEIGHTS_PATH = r"C:\Projects\aasistcust\models\weights\AASIST.pth"
BATCH_SIZE = 8
THRESHOLD = 0.5

def collect_files(directory):
    files = []
    for f in Path(directory).rglob("*"):
        if f.suffix.lower() in [".wav", ".flac", ".ogg", ".mp3"]:
            files.append(str(f))
    files.sort()
    return files


def load_model(config_path, weights_path, device):
    with open(config_path, "r") as f:
        config = json.load(f)
    model = Model(config["model_config"]).to(device)
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.eval()
    return model


def evaluate(model, file_paths, device):
    dataset = Dataset_Custom(file_paths)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)
    results = {}
    with torch.no_grad():
        for batch_x, batch_paths in loader:
            batch_x = batch_x.to(device)
            _, batch_scores = model(batch_x)
            for path, score in zip(batch_paths, batch_scores):
                probs = F.softmax(score, dim=0)
                results[path] = probs[1].item()
    return results


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"

    file_paths = collect_files(AUDIO_DIR)

    model = load_model(CONFIG_PATH, WEIGHTS_PATH, device)
    print("Model loaded\n")

    results = evaluate(model, file_paths, device)

    print(f"{'File':<60} {'Score':>10} {'Label':>10}")
    print("-" * 82)
    for path, score in results.items():
        label = "bonafide" if score > THRESHOLD else "spoof"
        name = os.path.basename(path)
        print(f"{name:<60} {score:>10.4f} {label:>10}")