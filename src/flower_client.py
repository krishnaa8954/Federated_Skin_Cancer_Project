import sys
import flwr as fl
import torch
from collections import OrderedDict
from model import SkinCancerNet
from dataset import get_federated_dataloaders
from train_federated import train_local_client, evaluate_global_model

class HospitalFLClient(fl.client.NumPyClient):
    def __init__(self, client_id, train_loader, val_loader, device):
        self.client_id = client_id
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.model = SkinCancerNet(num_classes=7, pretrained=False).to(device)

    def get_parameters(self, config):
        return [val.cpu().numpy() for _, val in self.model.state_dict().items()]

    def set_parameters(self, parameters):
        params_dict = zip(self.model.state_dict().keys(), parameters)
        state_dict = OrderedDict({k: torch.tensor(v) for k, v in params_dict})
        self.model.load_state_dict(state_dict, strict=True)

    def fit(self, parameters, config):
        self.set_parameters(parameters)
        _, loss = train_local_client(self.model, self.train_loader, epochs=1, device=self.device)
        return self.get_parameters(config={}), len(self.train_loader.dataset), {"loss": float(loss)}

    def evaluate(self, parameters, config):
        self.set_parameters(parameters)
        acc, _, _, f1, _ = evaluate_global_model(self.model, self.val_loader, device=self.device)
        return float(1.0 - acc), len(self.val_loader.dataset), {"accuracy": float(acc), "f1": float(f1)}

if __name__ == "__main__":
    cid = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    client_loaders, val_loader = get_federated_dataloaders(num_clients=3)
    client = HospitalFLClient(cid, client_loaders[cid], val_loader, device)
    fl.client.start_client(server_address="127.0.0.1:8080", client=client.to_client())
