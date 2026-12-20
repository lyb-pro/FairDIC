"""
使用现有的用户嵌入向量进行MLP门控融合数据增强

使用两个现有的向量文件：
1. embedding/user_embeddings.txt - 基于Sentence-Transformer的用户向量（内容向量）
2. hin2vec_pytorch-master/node_vec_metapath.txt - 基于元路径的HIN2Vec向量（结构向量）

通过MLP门控融合机制自适应地融合这两种向量，然后进行数据增强。

MLP门控机制：
- 使用两层神经网络学习门控权重
- 第一层：线性变换 + ReLU激活
- 第二层：线性变换 + Sigmoid激活
- 门控公式：g = sigmoid(W2 * ReLU(W1 * [h_s; h_c] + b1) + b2)
"""

import numpy as np
import pandas as pd
from collections import defaultdict
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize

def load_text_user_embeddings(embedding_file):
    """
    加载基于文本的用户嵌入向量
    格式: user_id<tab>向量值（空格分隔）
    """
    print(f"加载文本用户嵌入: {embedding_file}")
    
    user_embeddings = {}
    
    with open(embedding_file, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) >= 2:
                user_id = int(parts[0])
                vector = np.array([float(x) for x in parts[1].split()])
                user_embeddings[user_id] = vector
    
    print(f"加载了 {len(user_embeddings)} 个用户的文本嵌入")
    if len(user_embeddings) > 0:
        print(f"嵌入维度: {len(next(iter(user_embeddings.values())))}")
    
    return user_embeddings


def load_hin2vec_metapath_embeddings(embedding_file):
    """
    加载基于元路径的HIN2Vec用户嵌入向量
    格式: 第一行是维度索引，之后每行是 节点ID 向量值（空格分隔）
    用户节点以 'U' 开头
    """
