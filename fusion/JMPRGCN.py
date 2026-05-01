"""
JMPRGCN.py — Flexible GCN for JMPR.

Supports:
  num_node_features=1  →  image-only or text-only condition
  num_node_features=2  →  multimodal condition

GPU support: automatically uses CUDA if available.
"""

import torch
import torch.nn.functional as F
from torch.nn import Linear
from torch_geometric.nn import GCNConv, global_mean_pool
from torch_geometric.loader import DataLoader

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class JMPRGCN(torch.nn.Module):
    """
    Three-layer GCN → global mean pool → Linear classifier.
    Identical architecture to the pre-trained image GCN (graph_model_mnist.pt),
    generalised to arbitrary num_node_features.
    """

    def __init__(self, num_node_features, hidden_channels=64, num_classes=2):
        super().__init__()
        torch.manual_seed(12345)
        self.conv1 = GCNConv(num_node_features, hidden_channels)
        self.conv2 = GCNConv(hidden_channels,   hidden_channels)
        self.conv3 = GCNConv(hidden_channels,   hidden_channels)
        self.lin   = Linear(hidden_channels, num_classes)

    def forward(self, x, edge_index, batch):
        x = self.conv1(x, edge_index).relu()
        x = self.conv2(x, edge_index).relu()
        x = self.conv3(x, edge_index)
        x = global_mean_pool(x, batch)
        x = F.dropout(x, p=0.5, training=self.training)
        return self.lin(x)

    def predict(self, pyg_data, conf_threshold=0.5):
        """Single-graph prediction. Returns 1 (attack) only if softmax confidence ≥ conf_threshold."""
        self.eval()
        with torch.no_grad():
            device     = next(self.parameters()).device
            x          = pyg_data.x.to(device)
            edge_index = pyg_data.edge_index.to(device)
            batch      = torch.zeros(pyg_data.num_nodes, dtype=torch.long, device=device)
            out        = self.forward(x, edge_index, batch)
            probs      = torch.softmax(out, dim=1)
            attack_conf = probs[0, 1].item()
            return 1 if attack_conf >= conf_threshold else 0


def train_gcn(graphs_labels, num_node_features,
              hidden=64, epochs=50, lr=0.01, batch_size=32, verbose=False):
    """
    Train a JMPRGCN from a list of (PyG Data, int label) pairs.

    Args:
        graphs_labels    : list of (pyg_data, 0_or_1)
        num_node_features: must match the x dimension of the PyG graphs
        hidden           : hidden channel width (default 64)
        epochs           : training epochs
        lr               : learning rate
        batch_size       : DataLoader batch size
        verbose          : print loss every 10 epochs

    Returns:
        Trained JMPRGCN (on DEVICE), or None if no valid training samples.
    """
    dataset = []
    for g, y in graphs_labels:
        if g is not None and g.num_nodes > 0:
            g.y = torch.tensor([y], dtype=torch.long)
            dataset.append(g)

    if not dataset:
        return None

    # Balance classes (upsample minority)
    pos = [d for d in dataset if d.y.item() == 1]
    neg = [d for d in dataset if d.y.item() == 0]
    if pos and neg:
        while len(neg) < len(pos):
            neg += neg
        neg = neg[:len(pos)]
        while len(pos) < len(neg):
            pos += pos
        pos = pos[:len(neg)]
        dataset = pos + neg

    loader    = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    model     = JMPRGCN(num_node_features=num_node_features,
                        hidden_channels=hidden).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = torch.nn.CrossEntropyLoss()

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for data in loader:
            data = data.to(DEVICE)
            out  = model(data.x, data.edge_index, data.batch)
            loss = criterion(out, data.y)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            total_loss += loss.item()
        if verbose and epoch % 10 == 0:
            print(f"  Epoch {epoch:3d}  loss={total_loss / len(loader):.4f}")

    return model
