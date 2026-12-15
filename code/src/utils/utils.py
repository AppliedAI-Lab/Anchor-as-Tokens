import os
import time

import numpy as np
from matplotlib import pyplot as plt


def draw_loss_line(train_loss_line, val_loss_line, save_path):
    plt.figure()

    plt.plot(train_loss_line['x'],train_loss_line['y'],label='train loss')

    plt.plot(val_loss_line['x'],val_loss_line['y'],label='val loss')
    
    plt.ylabel('loss')
    plt.xlabel('epoch')
    plt.legend()

    plt.savefig(save_path)
    plt.close()


def check_dir(path:str ,mkdir=False):
    if os.path.exists(path):
        return True
    elif mkdir:
        os.mkdir(path)
        return True
    
    return False


def get_time_str():
    return time.strftime('%Y-%m-%d_%H-%M-%S',time.localtime(time.time()))


def lap_eig(adj_matrix):
    
    number_of_nodes , _ = adj_matrix.shape

    

    D = np.sum(adj_matrix,axis=1)

    D = np.divide(1,np.sqrt(D),out=np.zeros_like(D))
    D = np.nan_to_num(D,nan=0)
    D = np.diag(D)
    
    I = np.eye(number_of_nodes)

    L = I - D @ adj_matrix @ D


    eigval, eigvec = np.linalg.eig(L)

    return np.real(eigvec) , np.real(eigval)  # [N, N (channels)]  [N (channels),]


def topological_sort(adj_mx):
    N = adj_mx.shape[0]
    A = adj_mx*(1-np.eye(N)).astype(np.int32)
    d_in = adj_mx.sum(axis=0)

    node_order_list = []
    list_len = 0

    while list_len!=N:
        idx = np.argmin(d_in)
        node_order_list.append(idx)
        list_len+=1

        edge_out = A[idx,:]
        d_in -= edge_out
        d_in[idx] = np.inf

    return node_order_list, list(np.argsort(node_order_list))


def get_adjacency_matrix(distance_df_filename, num_of_vertices, id_filename=None):
    '''
    Parameters
    ----------
    distance_df_filename: str, path of the csv file contains edges information

    num_of_vertices: int, the number of vertices

    Returns
    ----------
    A: np.ndarray, adjacency matrix

    '''
    if 'npy' in distance_df_filename:

        adj_mx = np.load(distance_df_filename)
        distaneA = adj_mx
        return adj_mx, distaneA

    else:

        import csv

        A = np.zeros((int(num_of_vertices), int(num_of_vertices)),
                     dtype=np.float32)

        distaneA = np.zeros((int(num_of_vertices), int(num_of_vertices)),
                            dtype=np.float32)

        # distance file中的id并不是从0开始的 所以要进行重新的映射；id_filename是节点的顺序
        if id_filename:

            with open(id_filename, 'r') as f:
                id_dict = {str(i): idx for idx, i in enumerate(f.read().strip().split('\n'))}  # 把节点id（idx）映射成从0开始的索引

            with open(distance_df_filename, 'r') as f:
                f.readline()  # 略过表头那一行
                reader = csv.reader(f)
                for row in reader:
                    if len(row) != 3:
                        continue
                    i, j, distance = str(row[0]), str(row[1]), float(row[2])
                    A[id_dict[i], id_dict[j]] = 1
                    distaneA[id_dict[i], id_dict[j]] = distance
            return A, distaneA

        else:  # distance file中的id直接从0开始

            with open(distance_df_filename, 'r') as f:
                f.readline()
                reader = csv.reader(f)
                for row in reader:
                    if len(row) != 3:
                        continue
                    i, j, distance = int(row[0]), int(row[1]), float(row[2])
                    A[i, j] = 1
                    distaneA[i, j] = distance
            return A, distaneA
