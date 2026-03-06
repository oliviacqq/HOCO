import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_geometric
from torch_geometric.nn import GCNConv, SAGEConv
from torch_geometric.utils import to_dense_adj
from torch_geometric.data import Data, DataLoader
import os
import pickle
import networkx as nx
from layer import GraphConvolution
import random

# os.environ["CUDA_VISIBLE_DEVICES"] = "1"
n_nodes = 300

# Known chromatic numbers for specified problems (from references)
chromatic_numbers = {
    # COLOR graphs
    'jean.col': 10,
    'anna.col': 11,
    'huck.col': 11,
    'david.col': 11,
    'homer.col': 13,
    'myciel5.col': 6,
    'myciel6.col': 7,
    'queen5_5.col': 5,
    'queen6_6.col': 7,
    'queen7_7.col': 7,
    'queen8_8.col': 9,
    'queen9_9.col': 10,
    'queen8_12.col': 12,
    'queen11_11.col': 11,
    'queen13_13.col': 13,
    # Citations graphs
    'cora.cites': 5,
    'citeseer.cites': 6,
    'pubmed.cites': 8
}


def parse_line(file_line, node_offset):
    """
    Helper function to parse lines out of COLOR files - skips first character, which
    will be an "e" to denote an edge definition, and returns node0, node1 that define
    the edge in the line.

    :param file_line: Line to be parsed
    :type file_line: str
    :param node_offset: How much to add to account for file numbering (i.e. offset by 1)
    :type node_offset: int
    :return: Set of nodes connected by edge defined in the line (i.e. node_from, node_to)
    :rtype: int, int
    """

    x, y = file_line.split(' ')[1:]  # skip first character - specifies each line is an edge definition
    x, y = int(x) + node_offset, int(y) + node_offset  # nodes in file are 1-indexed, whereas python is 0-indexed
    return x, y


def get_adjacency_matrix(nx_graph, torch_device, torch_dtype):
    """
    Pre-load adjacency matrix, map to torch device

    :param nx_graph: Graph object to pull adjacency matrix for
    :type nx_graph: networkx.OrderedGraph
    :param torch_device: Compute device to map computations onto (CPU vs GPU)
    :type torch_dtype: str
    :param torch_dtype: Specification of pytorch datatype to use for matrix
    :type torch_dtype: str
    :return: Adjacency matrix for provided graph
    :rtype: torch.tensor
    """

    adj = nx.linalg.graphmatrix.adjacency_matrix(nx_graph).todense()
    adj_ = torch.tensor(adj).type(torch_dtype).to(torch_device)

    return adj_


def build_graph_from_color_file(fname, node_offset=-1, parent_fpath=''):
    """
    Load problem definition (graph) from COLOR file (e.g. *.col).

    :param fname: Filename of COLOR file
    :type fname: str
    :param node_offset: How much to offset node values contained in file
    :type node_offset: int
    :param parent_fpath: Path to prepend to `fname`
    :type parent_fpath: str
    :return: Graph defined in provided file
    :rtype: networkx.OrderedGraph
    """

    fpath = os.path.join(parent_fpath, fname)

    print(f'Building graph from contents of file: {fpath}')
    with open(fpath, 'r') as f:
        content = f.read().strip()

    # Identify where problem definition starts.
    # All lines prior to this are assumed to be miscellaneous descriptions of file contents
    # which start with "c ".
    start_idx = [idx for idx, line in enumerate(content.split('\n')) if line.startswith('p')][0]
    lines = content.split('\n')[start_idx:]  # skip comment line(s)
    # edges = [parse_line(line, node_offset) for line in lines[1:] if len(line) > 0]
    edges = [(int(line.split()[0])-1, int(line.split()[1])-1) for line in lines[1:] if len(line) > 0]
    nx_temp = nx.from_edgelist(edges)

    nx_graph = nx.Graph()
    nx_graph.add_nodes_from(sorted(nx_temp.nodes()))
    nx_graph.add_edges_from(nx_temp.edges)

    return nx_graph


# helper function for graph-coloring loss
def loss_func_mod(probs, adj_tensor):
    loss_ = torch.mul(adj_tensor, (probs @ probs.T)).sum() / 2
    return loss_


# helper function for custom loss according to Q matrix
def loss_func_color_hard(coloring, nx_graph):

    cost_ = 0
    for (u, v) in nx_graph.edges:
        # if(coloring[u] == coloring[v] and u != v):
        #     print(u,v,coloring[u],coloring[v])
        cost_ += 1 * (coloring[u] == coloring[v]) * (u != v)
    return cost_

def loss_func_color_hard1(coloring, nx_graph, prob):

    cost_ = 0
    for (u, v) in nx_graph.edges:
        if(coloring[u] == coloring[v] and u != v):
            print(u,v,coloring[u],coloring[v],prob[u], prob[v])
        cost_ += 1 * (coloring[u] == coloring[v]) * (u != v)

    return cost_

def check(coloring, nx_graph, adj):
    cost = 0
    coloring_0 = coloring + 1
    result = coloring_0.reshape(1,-1) * adj
    color_temp = torch.zeros((n, K))
    color_nums = torch.zeros(n)
    for i in range(n):
        neighbors = torch.unique(result[i])
        color_nums[i] = len(neighbors)-1
        # color_temp[i, 0:len(neighbors)-1] = neighbors[1:len(neighbors)]
    for (u, v) in nx_graph.edges:
        if(coloring_0[u] == coloring_0[v] and u != v):
            if(color_nums[u]<=color_nums[v]):
                available_numbers = set(range(1,K+1)) - set(torch.unique(result[u]).tolist())
                if(len(available_numbers)==0):
                    cost = cost+1
                else:
                    random_numbers = random.sample(available_numbers,1)
                    coloring_0[u] = random_numbers[0]
                    result = coloring_0.reshape(1,-1) * adj
            else:
                available_numbers = set(range(1, K + 1)) - set(torch.unique(result[v]).tolist())
                if (len(available_numbers) == K):
                    cost = cost + 1
                else:
                    random_numbers = random.sample(available_numbers, 1)
                    coloring_0[v] = random_numbers[0]
                    result = coloring_0.reshape(1,-1) * adj

    return cost


# class GCN(torch.nn.Module):
#     def __init__(self, in_channels, hidden_channels, out_channels, n_nodes):
#         super(GCN, self).__init__()
#         self.fc = nn.Linear(in_channels, out_channels)
#
#         self.conv11 = SAGEConv(out_channels, out_channels)
#         self.conv12 = SAGEConv(out_channels, out_channels)
#         self.conv21 = SAGEConv(out_channels, out_channels)
#         self.conv22 = SAGEConv(out_channels, out_channels)
#
#         self.bn1 = nn.BatchNorm1d(out_channels)
#         self.bn2 = nn.BatchNorm1d(out_channels)
#         self.bd = nn.BatchNorm1d(out_channels)
#
#         # self.fc_1 = nn.Embedding(500, out_channels)
#         self.fc_2 = nn.Linear(5 * out_channels, out_channels)
#
#     # 1
#     def forward(self, x, adj_1, adj_2):
#
#         x0 = self.fc(x)
#         x0 = F.relu(x0)
#
#         x1 = self.conv11(x0, adj_1)
#         x11 = F.relu(x1)
#         x12 = F.dropout(x11, 0.2)
#         x12 = self.conv12(x12, adj_1)
#         x12 = self.bn1(x12)
#         x12 = F.relu(x12)
#
#         x2 = self.conv21(x0, adj_2)
#         x21 = F.relu(x2)
#         x22 = F.dropout(x21, 0.2)
#         x22 = self.conv22(x22, adj_2)
#         x22 = self.bn2(x22)
#         x22 = F.relu(x22)
#
#         x_concat = torch.cat((x0, x11, x21, x12, x22), dim=1)
#         x_concat = self.fc_2(x_concat)
#
#         return x_concat

class GCN(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, n_nodes):
        super(GCN, self).__init__()
        self.fc = nn.Linear(in_channels, out_channels)

        self.conv11 = SAGEConv(out_channels, out_channels//2)
        self.conv12 = SAGEConv(out_channels, out_channels//2)
        self.conv21 = SAGEConv(out_channels//2, out_channels//2)
        self.conv22 = SAGEConv(out_channels//2, out_channels//2)

        self.b1 = nn.BatchNorm1d(out_channels//2)
        self.b2 = nn.BatchNorm1d(out_channels // 2)

    # 1
    def forward(self, x, adj_1, adj_2):

        x0 = self.fc(x)
        x0 = F.relu(x0)

        x11 = self.conv11(x0, adj_1)
        x11 = self.b1(x11)
        x11 = F.relu(x11)
        x12 = self.conv12(x0, adj_2)
        x12 = self.b1(x12)
        x12 = F.relu(x12)

        # x1 = torch.cat((x11,x12),dim=1)

        x21 = self.conv21(x11, adj_1)
        x21 = self.b2(x21)
        x21 = F.relu(x21)
        x22 = self.conv22(x12, adj_2)
        x22 = self.b2(x22)
        x22 = F.relu(x22)

        # x2 = torch.cat((x21, x22), dim=1)

        x_concat = torch.cat((x0, x11, x12, x21, x22), dim=1)
        return x_concat

class MocoModel(torch.nn.Module):
    def __init__(self, dim_in, dim_hidden, dim_out, n_nodes, m=0.99, K=150):
        super().__init__()
        self.m = m
        self.K = K

        # Query network
        self.q_net = GCN(dim_in, dim_hidden, dim_out, n_nodes)

        # Key network
        self.k_net = GCN(dim_in, dim_hidden, dim_out, n_nodes)

        # Register a momentum version of the key encoder
        # self.k_net_momentum = GCN(dim_in, dim_hidden, dim_out)
        for param_q, param_k in zip(self.q_net.parameters(), self.k_net.parameters()):
            param_k.data.copy_(param_q.data)  # initialize
            param_k.requires_grad = False    # not update by gradient

        # create the queue
        self.register_buffer("queue", torch.randn(dim_out, K))
        self.queue = nn.functional.normalize(self.queue, dim=0)

        self.register_buffer("queue_ptr", torch.zeros(1, dtype=torch.long))

    def forward(self, x, adj_1, adj_2):
        # Compute query embeddings
        embs_q = self.q_net(x, adj_1, adj_2)
        # embs_q = F.normalize(embs_q, dim=1)
        return embs_q

import torch.optim as optim

# device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
device = torch.device('cuda:1')
# 调用函数加载保存的dataset数据

problem_file = 'G14.txt'
input_parent = './data'
K = 5
# input_parent = './data/input/COLOR/instances'
# Establish full input location
input_fpath = os.path.join(input_parent, problem_file)
# Load in graph
nx_graph = build_graph_from_color_file(input_fpath, node_offset=-1, parent_fpath='')

# # 获取所有度为1的节点
# degree_one_nodes = [node for node, degree in nx_graph.degree() if degree == 1]
# # 删除度为1的节点
# nx_graph.remove_nodes_from(degree_one_nodes)
# # 获取剩余图的邻接矩阵
# remaining_adjacency_matrix = nx.to_numpy_array(nx_graph)
# Visualize graph
pos = nx.kamada_kawai_layout(nx_graph)


class MLP(torch.nn.Module):
    def __init__(self, dim_in, dim_hidden, dim_out):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(dim_in, dim_hidden), nn.ReLU(), nn.Linear(dim_hidden, dim_out)
        )

    def forward(self, embs):
        mlp_embs = self.fc(embs)
        return mlp_embs


class MLP1(torch.nn.Module):
    def __init__(self, model, dim_in, dim_hidden, dim_out):
        super().__init__()
        self.pretrained_model = model
        for param in self.pretrained_model.parameters():
            param.requires_grad = True
        self.fc = nn.Sequential(
            nn.Linear(192, dim_hidden), nn.ReLU(), nn.Linear(dim_hidden, dim_out)
        )
        self.f1 = nn.Sequential(
            nn.Linear(dim_in, 300), nn.ReLU()
        )

    def forward(self, x, adj_1, adj_2):
        if torch.isnan(x).any():
            print("XTensor contains NaN values!")
        embs = self.f1(x)
        if torch.isnan(embs).any():
            print("EMB1Tensor contains NaN values!")
        embs = self.pretrained_model(embs, adj_1, adj_2)
        if torch.isnan(embs).any():
            print("EMB2Tensor contains NaN values!")
        mlp_embs = self.fc(embs)
        return mlp_embs

# Get adjacency matrix for use in calculations
# adj_all = get_adjacency_matrix(nx_graph, device, torch.float32)
adj_all = nx.linalg.graphmatrix.adjacency_matrix(nx_graph).todense()
n = adj_all.shape[0]
adj_1 = torch.tensor(adj_all,dtype=torch.float32)
adj = torch.tensor(adj_all,dtype=torch.float32) + torch.eye(n)
adj_2 = torch.mm(adj_1, adj_1)
adj_2 = torch.where(adj_2 != 0, torch.tensor(1), torch.tensor(0))
adj_2 = torch.where(adj_1 == 1, torch.tensor(0), adj_2)
adj_2 = adj_2 - torch.eye(n)

adj = adj.to(device)
adj_1 = adj_1.to(device)
adj_2 = adj_2.to(device)

edge_index, edge_weight = torch_geometric.utils.dense_to_sparse(adj)
edge_index_1, edge_weight = torch_geometric.utils.dense_to_sparse(adj_1)
edge_index_2, edge_weight = torch_geometric.utils.dense_to_sparse(adj_2)

degree = torch.sum(adj_1, dim=0).to(device)
degree = degree.long()
features = torch.tensor(adj_all,dtype=torch.float32)

start = time.time()
model = MocoModel(300, 128, 64, n_nodes).to(device)
model.load_state_dict(torch.load('pre_new.pth'))

# model_mlp = MLP(64, 32, K).to(device)
model_mlp1 = MLP1(model, adj.shape[0], 16, K).to(device)
optimizer = optim.Adam(model_mlp1.parameters(),
                       lr=0.00005, weight_decay=5e-4)

# optimizer = optim.Rprop(model_mlp1.parameters(),
#                        lr=0.001)

def calculate_internal_edges(adjacency_matrix, node_labels):
    num_nodes = adjacency_matrix.size(0)

    # 构造类别矩阵
    label_matrix = (node_labels.unsqueeze(0) == node_labels.unsqueeze(1)).to(device)

    # 构造边矩阵
    edge_matrix = torch.mul(adjacency_matrix, label_matrix).to(device)

    # 计算类别内部边数
    internal_edges = torch.sum(edge_matrix).item() // 2  # 除以2是因为邻接矩阵是对称的

    return internal_edges

# embs = model(adj, adj_1, adj_2)
# embs = embs.detach()
tolerance = 1e-3
best_cost = torch.tensor(float('Inf'))  # high initialization
best_loss = torch.tensor(float('Inf'))
# Early stopping to allow NN to train to near-completion
prev_loss = 1.  # initial loss value (arbitrary)
cnt = 0  # track number times early stopping is triggered
def make_modularity_matrix(adj,v):
    adj = adj*(torch.ones(adj.shape[0], adj.shape[0]) - torch.eye(adj.shape[0]))
    degrees = adj.sum(dim=0).unsqueeze(1)
    mod = adj - v*degrees@degrees.t()/adj.sum()
    return mod
for t in range(20000):
    # dist = model_mlp(embs)
    dist = model_mlp1(adj,edge_index_1,edge_index_2)
    probs = F.softmax(10 * dist, dim=1) #50
    # get cost value with POTTS cost function
    loss0 = loss_func_mod(probs, adj_1)
    # mod = make_modularity_matrix(adj.cpu(), 1).to(device)
    # loss0 =  (probs.t() @ mod @ probs).trace()
    loss1 = torch.sum(probs * torch.log2(probs))
    loss = loss0+0.5*loss1
    # get cost based on current hard class assignments
    # update cost if applicable/
    probs = F.softmax(1000 * dist, dim=1)
    coloring = torch.argmax(probs, dim=1)
    # cost_hard = loss_func_color_hard(coloring, nx_graph)
    cost_hard = torch.sum(adj_1)/2-calculate_internal_edges(adj_1, coloring)


    if cost_hard < best_cost:
        best_loss = loss
        best_cost = cost_hard
        best_coloring = coloring

    # Early stopping check
    # If loss increases or change in loss is too small, trigger
    if (abs(loss - prev_loss) <= tolerance) | ((loss - prev_loss) > 0):
        cnt += 1
    else:
        cnt = 0

    # update loss tracking
    prev_loss = loss

    # if cnt >= 500:
    #     print(f'Stopping early on epoch {t}. Patience count: {cnt}')
    #     break

    # run optimization with backpropagation
    optimizer.zero_grad()  # clear gradient for step
    loss.backward()  # calculate gradient through compute graph
    optimizer.step()  # take step, update weights

    # if(cost_hard.item()==0):
    #     print(t)
    #     break

    # tracking: print intermediate loss at regular interval
    if t % 50 == 0:
        print('Epoch %d | Soft Loss: %.5f' % (t, loss0.item()))
        print('Epoch %d | Discrete Cost: %.5f' % (t, cost_hard))

    # if t>2000 and t % 50 == 0:
    #     cost = check(coloring, nx_graph, adj_1)
    #     print("cost=",cost)


end = time.time()
print("time:", end - start)

#pre3  46