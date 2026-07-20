"""
基于元路径的异构信息网络游走器
Meta-path based Random Walk for Heterogeneous Information Network
"""

import random
import numpy as np
import pandas as pd
import networkx as nx
from collections import defaultdict
from itertools import product
import time


class MetaPath:
    """元路径定义类"""
    
    def __init__(self, name, node_types, description=""):
        """
        初始化元路径
        :param name: 元路径名称
        :param node_types: 节点类型序列，例如 ['User', 'Course', 'User']
        :param description: 元路径描述
        """
        self.name = name
        self.node_types = node_types
        self.length = len(node_types) - 1  # 边的数量
        self.description = description
    
    def __repr__(self):
        path_str = '-'.join(self.node_types)
        return f"MetaPath({self.name}: {path_str})"


class MetaPathWalker:
    """基于元路径的游走器"""
    
    def __init__(self, window=None):
        self.graph = nx.DiGraph()
        self.node_size = 0
        self._path_size = 0
        
        def new_id():
            i = self.node_size
            self.node_size += 1
            return i
        
        self._node2id = defaultdict(new_id)
        self._id2type = {}
        self._window = window
        self._node_types = set()
        self._path2id = None
        self._id2path = None
        self._id2node = None
        
        # 元路径相关
        self.meta_paths = []
        self._type_neighbors = defaultdict(lambda: defaultdict(list))  # {node_id: {type: [neighbor_ids]}}
    
    @property
    def id2node(self):
        return self._id2node
    
    @property
    def id2path(self):
        return self._id2path
    
    @property
    def window(self):
        return self._window
    
    @window.setter
    def window(self, val):
        if not self._window:
            self._window = val
        else:
            raise ValueError("window只能被设定一次")
    
    @property
    def path_size(self):
        if not self._path_size:
            raise ValueError("run sample() first to count path size")
        return self._path_size
    
    def add_edge(self, source_node, source_class, dest_node, dest_class, edge_class, weight):
        """添加边到图中"""
        i = self._node2id[source_node]
        j = self._node2id[dest_node]
        self._id2type[i] = source_class
        self._id2type[j] = dest_class
        self._node_types.add(source_class)
        self._node_types.add(dest_class)
        self.graph.add_edge(i, j, weight=weight)
        
        # 按类型组织邻居节点
        self._type_neighbors[i][dest_class].append(j)
    
    def add_meta_path(self, name, node_types, description=""):
        """添加元路径定义"""
        meta_path = MetaPath(name, node_types, description)
        self.meta_paths.append(meta_path)
        print(f"添加元路径: {meta_path}")
        return meta_path
    
    def _get_neighbors_by_type(self, node_id, target_type):
        """获取指定类型的邻居节点"""
        return self._type_neighbors[node_id].get(target_type, [])
    
    def _metapath_walk(self, start_node, meta_path):
        """
        基于元路径进行一次游走
        :param start_node: 起始节点ID
        :param meta_path: MetaPath对象
        :return: 游走路径（节点ID列表）
        """
        # 检查起始节点类型是否匹配
        if self._id2type[start_node] != meta_path.node_types[0]:
            return [start_node]  # 类型不匹配，返回单节点路径
        
        walk = [start_node]
        current_node = start_node
        
        # 按照元路径指定的类型序列进行游走
        for step in range(meta_path.length):
            target_type = meta_path.node_types[step + 1]
            neighbors = self._get_neighbors_by_type(current_node, target_type)
            
            if not neighbors:
                break  # 没有符合类型的邻居，终止游走
            
            # 根据边权重选择下一个节点
            weights = [self.graph[current_node][neighbor]['weight'] for neighbor in neighbors]
            total_weight = sum(weights)
            
            if total_weight > 0:
                probs = [w / total_weight for w in weights]
                next_node = random.choices(neighbors, weights=probs, k=1)[0]
            else:
                next_node = random.choice(neighbors)
            
            walk.append(next_node)
            current_node = next_node
        
        return walk
    
    def _random_walk_with_metapaths(self, start_node, walk_length, meta_path_weights=None):
        """
        使用多个元路径进行混合游走
        :param start_node: 起始节点
        :param walk_length: 目标游走长度
        :param meta_path_weights: 元路径权重字典 {meta_path_name: weight}
        :return: 游走路径
        """
        if not self.meta_paths:
            raise ValueError("请先使用add_meta_path()添加元路径定义")
        
        # 如果没有指定权重，使用均匀分布
        if meta_path_weights is None:
            meta_path_weights = {mp.name: 1.0 for mp in self.meta_paths}
        
        # 筛选适用于当前起始节点的元路径
        start_type = self._id2type[start_node]
        applicable_paths = [mp for mp in self.meta_paths if mp.node_types[0] == start_type]
        
        if not applicable_paths:
            return [start_node]  # 没有适用的元路径
        
        walk = [start_node]
        current_node = start_node
        
        while len(walk) < walk_length:
            # 根据当前节点类型选择适用的元路径
            current_type = self._id2type[current_node]
            applicable_paths = [mp for mp in self.meta_paths if mp.node_types[0] == current_type]
            
            if not applicable_paths:
                break
            
            # 根据权重选择元路径
            path_weights = [meta_path_weights.get(mp.name, 1.0) for mp in applicable_paths]
            total_weight = sum(path_weights)
            path_probs = [w / total_weight for w in path_weights]
            selected_path = random.choices(applicable_paths, weights=path_probs, k=1)[0]
            
            # 沿着选定的元路径游走
            sub_walk = self._metapath_walk(current_node, selected_path)
            
            # 将子路径添加到总路径中（跳过起始节点以避免重复）
            if len(sub_walk) > 1:
                walk.extend(sub_walk[1:])
                current_node = sub_walk[-1]
            else:
                break  # 无法继续游走
        
        return walk[:walk_length]  # 截断到目标长度
    
    def sample(self, length, n_repeat, meta_path_weights=None):
        """
        基于元路径生成训练样本
        :param length: 游走长度
        :param n_repeat: 每个节点重复游走次数
        :param meta_path_weights: 元路径权重字典
        :return: 训练样本列表 [(start_id, end_id, path_type_id), ...]
        """
        if not self.window:
            raise ValueError("window not set")
        
        if not self.meta_paths:
            raise ValueError("请先使用add_meta_path()添加元路径定义")
        
        # 初始化路径类型映射
        if not self._path2id:
            print('初始化路径类型映射...')
            self._path2id = {}
            path_id = 0
            for w in range(1, self._window + 1):
                for path_types in product(self._node_types, repeat=w + 1):
                    self._path2id[path_types] = path_id
                    path_id += 1
            
            self._path_size = len(self._path2id)
            self._id2node = {v: k for k, v in self._node2id.items()}
            self._id2path = {v: k for k, v in self._path2id.items()}
            print(f'路径类型映射初始化完成，路径类型数: {self._path_size}')
        
        samples = []
        total_walks = n_repeat * self.node_size
        walk_count = 0
        
        print(f'\n开始基于元路径的随机游走...')
        print(f'使用的元路径:')
        for mp in self.meta_paths:
            weight = meta_path_weights.get(mp.name, 1.0) if meta_path_weights else 1.0
            print(f'  - {mp.name}: {"-".join(mp.node_types)} (权重: {weight})')
        print(f'总游走次数: {total_walks:,}')
        
        start_time = time.time()
        
        for repeat in range(n_repeat):
            print(f'\n第 {repeat + 1}/{n_repeat} 轮游走')
            round_start = time.time()
            
            for start_node in range(self.node_size):
                walk_count += 1
                
                # 执行元路径游走
                walk = self._random_walk_with_metapaths(start_node, length, meta_path_weights)
                
                # 生成训练样本
                cur_len = 0
                for i, node_id in enumerate(walk):
                    cur_len = min(cur_len + 1, self._window + 1)
                    if cur_len >= 2:
                        for path_length in range(1, cur_len):
                            path_types = tuple([self._id2type[t] for t in walk[i - path_length:i + 1]])
                            if path_types in self._path2id:
                                sample = (walk[i - path_length], walk[i], self._path2id[path_types])
                                samples.append(sample)
                
                # 更新进度
                if walk_count % 1000 == 0:
                    progress = (walk_count / total_walks) * 100
                    elapsed = time.time() - start_time
                    if walk_count > 0:
                        eta = elapsed * total_walks / walk_count - elapsed
                        bar_length = 30
                        filled = int(bar_length * walk_count // total_walks)
                        bar = '█' * filled + '░' * (bar_length - filled)
                        print(f'\r游走进度: [{bar}] {progress:.1f}% ({walk_count:,}/{total_walks:,}) '
                              f'ETA: {eta/60:.1f}分钟', end='', flush=True)
            
            round_time = time.time() - round_start
            print(f'\n第 {repeat + 1} 轮完成，用时: {round_time:.1f}秒，当前样本数: {len(samples):,}')
        
        total_time = time.time() - start_time
        print(f'\n游走完成！总用时: {total_time/60:.1f}分钟')
        print(f'生成训练样本: {len(samples):,}')
        print(f'平均每次游走生成样本: {len(samples)/total_walks:.1f}')
        
        return samples
    
    def print_statistics(self):
        """打印图统计信息"""
        print(f'\n=== 图统计信息 ===')
        print(f'节点总数: {self.node_size:,}')
        print(f'边总数: {self.graph.number_of_edges():,}')
        print(f'节点类型: {self._node_types}')
        
        # 统计各类型节点数量
        type_counts = defaultdict(int)
        for node_type in self._id2type.values():
            type_counts[node_type] += 1
        
        print(f'\n各类型节点数量:')
        for node_type, count in sorted(type_counts.items()):
            print(f'  {node_type}: {count:,}')
        
        print(f'\n定义的元路径数量: {len(self.meta_paths)}')


def load_a_HIN_from_pandas(edges, print_graph=False):
    """
    从pandas DataFrame加载异构信息网络
    :param edges: DataFrame或DataFrame列表
    :param print_graph: 是否打印图统计信息
    :return: MetaPathWalker对象
    """
    
    def reverse(df):
        """生成反向边"""
        df = df.rename({
            'source_node': 'dest_node', 
            'dest_node': 'source_node',
            'source_class': 'dest_class', 
            'dest_class': 'source_class'
        }, axis=1)
        df.edge_class = df.edge_class.map(lambda x: '-'.join(reversed(x.split('-'))))
        return df
    
    print('从边数据加载图...')
    g = MetaPathWalker()
    
    if isinstance(edges, list):
        print('合并多个边数据框...')
        edges = pd.concat(edges, sort=False)
    
    print(f'原始边数: {len(edges):,}')
    print('生成反向边...')
    edges = pd.concat([edges, reverse(edges)], ignore_index=True)
    print(f'添加反向边后总边数: {len(edges):,}')
    
    print('添加边到图中...')
    total_edges = len(edges)
    for index, row in edges.iterrows():
        if index % 10000 == 0:
            progress = (index / total_edges) * 100
            bar_length = 30
            filled = int(bar_length * index // total_edges)
            bar = '█' * filled + '░' * (bar_length - filled)
            print(f'\r边处理进度: [{bar}] {progress:.1f}% ({index:,}/{total_edges:,})', 
                  end='', flush=True)
        
        g.add_edge(
            row['source_node'], row['source_class'],
            row['dest_node'], row['dest_class'], 
            row['edge_class'], row['weight']
        )
    
    print(f'\r边处理进度: [{"█" * 30}] 100.0% ({total_edges:,}/{total_edges:,})')
    print('边添加完成!')
    
    if print_graph:
        g.print_statistics()
    
    print('图加载完成!')
    return g


if __name__ == '__main__':
    # 测试代码
    print("测试元路径游走器...")
    
    walker = MetaPathWalker()
    walker.window = 3
    
    # 构建简单测试图（使用实际的节点类型标识）
    walker.add_edge('U1', 'U', 'C1', 'C', 'UC', 1.0)
    walker.add_edge('U2', 'U', 'C1', 'C', 'UC', 1.0)
    walker.add_edge('C1', 'C', 'U1', 'U', 'CU', 1.0)
    walker.add_edge('C1', 'C', 'U2', 'U', 'CU', 1.0)
    walker.add_edge('C1', 'C', 'V1', 'V', 'CV', 1.0)
    walker.add_edge('V1', 'V', 'C1', 'C', 'VC', 1.0)
    
    # 添加元路径（使用实际的节点类型标识：U, C, V, K）
    walker.add_meta_path('UCU', ['U', 'C', 'U'], '学习相同课程的用户')
    walker.add_meta_path('CUC', ['C', 'U', 'C'], '被相同用户学习的课程')
    
    walker.print_statistics()
    
    # 测试游走
    print("\n测试游走...")
    samples = walker.sample(length=5, n_repeat=2)
    print(f"生成样本数: {len(samples)}")
    print(f"样本示例: {samples[:5]}")
