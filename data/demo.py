# import networkx as nx
# import numpy as np
#
# # 举例一个邻接矩阵
# adjacency_matrix = np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]])
#
# # 将邻接矩阵转换为 NetworkX 图对象
# G = nx.from_numpy_array(adjacency_matrix)
#
# # 获取 edge_index
# edge_index = np.array(list(G.edges())).T
#
# print(edge_index)

import random
import torch

excluded_numbers_tensor = torch.tensor([10, 12, 13,4,11,9])

# 将PyTorch张量转换为Python列表
excluded_numbers_list = excluded_numbers_tensor.tolist()
available_numbers = set(range(15)) -  set(excluded_numbers_list) -{1}

random_numbers = random.sample(available_numbers, 5)

print(random_numbers)

import networkx as nx
import numpy as np

# # 假设 adjacency_matrix 是你的邻接矩阵
# adjacency_matrix = np.array([[0, 0, 0, 1],
#                              [0, 0, 1, 0],
#                              [0, 1, 0, 1],
#                              [1, 0, 1, 0]])
#
# # 使用邻接矩阵创建一个图
# G = nx.Graph(adjacency_matrix)
#
# # 获取所有度为1的节点
# degree_one_nodes = [node for node, degree in G.degree() if degree == 1]
#
# # 删除度为1的节点
# G.remove_nodes_from(degree_one_nodes)
#
# # 获取剩余图的邻接矩阵
# remaining_adjacency_matrix = nx.to_numpy_array(G)
#
# print("原始邻接矩阵:\n", adjacency_matrix)
# print("\n删除度为1的节点后的邻接矩阵:\n", remaining_adjacency_matrix)


