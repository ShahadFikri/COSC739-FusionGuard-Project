import torch
import sys
sys.path.insert(0, '../graph')
from torch.nn import Linear
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from torch_geometric.nn import global_mean_pool

class GCN(torch.nn.Module):
    def __init__(self, hidden_channels, num_node_features=1, num_classes=2):
        super(GCN, self).__init__()
        torch.manual_seed(12345)
        self.conv1 = GCNConv(num_node_features, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, hidden_channels)
        self.conv3 = GCNConv(hidden_channels, hidden_channels)
        self.lin = Linear(hidden_channels, num_classes)

model = torch.load('../non-adaptive/graph_model_mnist.pt', map_location='cpu')
print(type(model))
print(model)
print()
for name, param in model.named_parameters():
    print(name, param.shape)
