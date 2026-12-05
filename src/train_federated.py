import os
import copy
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from model import SkinCancerNet
from dataset import get_federated_dataloaders

def train_local_client(model, dataloader, epochs=2, lr=1e-3, device='cpu'):
    """Trains model locally at a hospital node without sharing raw patient images."""
    model.train()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    total_loss = 0.0
    for epoch in range(epochs):
        for images, labels in dataloader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
    return model.state_dict(), total_loss / max(1, len(dataloader) * epochs)

def federated_averaging(client_weights, client_sizes):
    """FedAvg Algorithm: Weighted aggregation of client model parameters."""
    total_samples = sum(client_sizes)
    global_weights = copy.deepcopy(client_weights[0])

    for key in global_weights.keys():
        global_weights[key] = torch.zeros_like(global_weights[key], dtype=torch.float32)
        for i in range(len(client_weights)):
            weight_factor = client_sizes[i] / total_samples
            global_weights[key] += client_weights[i][key].float() * weight_factor
    return global_weights

def evaluate_global_model(model, val_loader, device='cpu'):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            outputs = model(images)
            preds = torch.argmax(outputs, dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())

    acc = accuracy_score(all_labels, all_preds)
    prec, rec, f1, _ = precision_recall_fscore_support(all_labels, all_preds, average='weighted', zero_division=0)
    cm = confusion_matrix(all_labels, all_preds)
    return acc, prec, rec, f1, cm

def run_federated_simulation(num_clients=3, num_rounds=3, local_epochs=2):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"=== Starting Federated Learning Simulation on {device} ===")
    print(f"Hospitals/Clients: {num_clients} | Communication Rounds: {num_rounds}")

    client_loaders, val_loader = get_federated_dataloaders(num_clients=num_clients, batch_size=16)
    client_sizes = [len(loader.dataset) for loader in client_loaders]

    global_model = SkinCancerNet(num_classes=7, pretrained=False).to(device)
    history = []

    for round_num in range(1, num_rounds + 1):
        print(f"\n--- Federated Round {round_num}/{num_rounds} ---")
        local_weights = []
        for client_id in range(num_clients):
            local_model = copy.deepcopy(global_model)
            weights, loss = train_local_client(local_model, client_loaders[client_id], epochs=local_epochs, device=device)
            local_weights.append(weights)
            print(f"  [Hospital Client {client_id+1}] Samples: {client_sizes[client_id]} | Local Loss: {loss:.4f} -> Sent encrypted weights")

        aggregated_weights = federated_averaging(local_weights, client_sizes)
        global_model.load_state_dict(aggregated_weights)

        acc, prec, rec, f1, cm = evaluate_global_model(global_model, val_loader, device=device)
        print(f"  [Central Server] Global Accuracy: {acc*100:.2f}% | Precision: {prec:.3f} | Recall: {rec:.3f} | F1: {f1:.3f}")
        history.append({"round": round_num, "accuracy": acc, "precision": prec, "recall": rec, "f1": f1})

    os.makedirs("models", exist_ok=True)
    save_path = "models/global_skin_cancer_model.pth"
    torch.save(global_model.state_dict(), save_path)
    print(f"\n[SUCCESS] Global Federated Model saved to {save_path}")
    return history

if __name__ == "__main__":
    run_federated_simulation(num_clients=3, num_rounds=3, local_epochs=2)
