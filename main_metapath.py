"""
使用元路径游走的HIN2Vec训练主程序
Meta-path based HIN2Vec Training
"""

import torch
import pandas as pd
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from metapath_walker import load_a_HIN_from_pandas
from model import NSTrainSet, HIN2vec, train


def main():
    # 设置方法参数
    window = 4
    walk = 1  # 每个节点游走次数
    walk_length = 20# 游走长度（增加以更好利用元路径）
    embed_size = 128
    neg = 5
    sigmoid_reg = True
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f'使用设备: {device}')
    
    # 读取数据集
    print('\n=== 加载数据 ===')
    print('读取异构图数据...')
    demo_edge = pd.read_csv('./heterogeneous_graph.csv', index_col=0)
    print(f'数据文件读取完成，共有 {len(demo_edge):,} 条边')
    
    edges = [demo_edge]
    
    # 初始化异构信息网络
    print('\n=== 构建异构信息网络 ===')
    hin = load_a_HIN_from_pandas(edges, print_graph=True)
    hin.window = window
    
    # 定义元路径
    print('\n=== 定义元路径 ===')
    print('为MOOC推荐系统定义有意义的元路径...')
    print('节点类型: U(User), C(Course), V(Video), K(Knowledge/Concept)')
    
    hin.add_meta_path(
        'UCU', 
        ['U', 'C', 'U'],
    )
    

    hin.add_meta_path(
        'UCVCU',
        ['U', 'C', 'V', 'C', 'U'],
        '通过课程视频内容连接的用户'
    )
    

    hin.add_meta_path(
        'UCKCU',
        ['U', 'C', 'K', 'C', 'U'],
        '学习相同知识概念的用户'
    )
    
    hin.add_meta_path(
        'UCKCU',
        ['U', 'C', 'V','K','V' 'C', 'U'],
    )

    
    # 设置元路径权重（根据重要性调整）
    meta_path_weights = {
        'UCU': 2.0,    # 用户-课程-用户：最重要，直接反映用户兴趣相似性
        'UCKCU': 1.5,  # 通过知识概念连接的用户：重要
        'UCVCU': 1.0,  # 通过视频连接的用户：中等重要
        'UCVKVCU': 0.5,  # 通过视频和知识概念连接的用户：较低重要性
    }
    
    print(f'\n元路径权重设置:')
    for name, weight in meta_path_weights.items():
        print(f'  {name}: {weight}')
    
    # 生成训练样本
    print('\n=== 生成训练样本 ===')
    print(f'参数设置:')
    print(f'  - 游走长度: {walk_length}')
    print(f'  - 每节点游走次数: {walk}')
    print(f'  - 窗口大小: {window}')
    print(f'  - 负采样数: {neg}')
    
    dataset = NSTrainSet(
        hin.sample(walk_length, walk, meta_path_weights), 
        hin.node_size, 
        neg=neg
    )
    print(f'训练数据集准备完成，总样本数: {len(dataset):,}')
    
    # 初始化模型
    print('\n=== 初始化模型 ===')
    hin2vec = HIN2vec(hin.node_size, hin.path_size, embed_size, sigmoid_reg)
    hin2vec = hin2vec.to(device)
    print(f'模型参数:')
    print(f'  - 节点数: {hin.node_size:,}')
    print(f'  - 路径类型数: {hin.path_size:,}')
    print(f'  - 嵌入维度: {embed_size}')
    print(f'  - Sigmoid正则化: {sigmoid_reg}')
    
    # 设置训练参数
    n_epoch = 30
    batch_size = 2000
    log_interval = 200
    
    print(f'\n=== 训练参数 ===')
    print(f'  - 训练轮数: {n_epoch}')
    print(f'  - 批次大小: {batch_size}')
    print(f'  - 日志间隔: {log_interval}')
    
    data_loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    optimizer = optim.AdamW(hin2vec.parameters(), lr=0.001)
    loss_function = nn.BCELoss()
    
    # 开始训练
    print('\n=== 开始训练 ===')
    for epoch in range(n_epoch):
        print(f'\n第 {epoch + 1}/{n_epoch} 轮训练')
        train(log_interval, hin2vec, device, data_loader, optimizer, loss_function, epoch)
    
    # 保存模型
    print('\n=== 保存模型 ===')
    torch.save(hin2vec, 'hin2vec_metapath.pt')
    print('完整模型已保存到: hin2vec_metapath.pt')
    
    # 保存嵌入向量
    node_vec_fname = 'node_vec_metapath.txt'
    print(f'\n保存节点嵌入向量到: {node_vec_fname}')
    node_embeds = pd.DataFrame(hin2vec.start_embeds.weight.data.cpu().numpy())
    node_embeds.rename(hin.id2node).to_csv(node_vec_fname, sep=' ')
    
    # 可选：保存元路径嵌入向量
    path_vec_fname = 'meta_path_vec.txt'
    print(f'保存元路径嵌入向量到: {path_vec_fname}')
    path_embeds = pd.DataFrame(hin2vec.path_embeds.weight.data.cpu().numpy())
    path_embeds.rename(hin.id2path).to_csv(path_vec_fname, sep=' ')
    
    print('\n=== 训练完成 ===')
    print('生成的文件:')
    print(f'  - {node_vec_fname}: 节点嵌入向量')
    print(f'  - {path_vec_fname}: 元路径嵌入向量')
    print(f'  - hin2vec_metapath.pt: 完整模型')


if __name__ == '__main__':
    # Windows multiprocessing support
    import multiprocessing as mp
    mp.freeze_support()
    main()
