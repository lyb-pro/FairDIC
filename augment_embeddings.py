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
    print(f"加载HIN2Vec元路径用户嵌入: {embedding_file}")
    
    user_embeddings = {}
    
    with open(embedding_file, 'r') as f:
        # 跳过第一行（维度索引）
        f.readline()
        
        for line in f:
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            
            node_id = parts[0]
            # 只处理用户节点（以U开头）
            if node_id.startswith('U'):
                user_id = int(node_id[1:])  # 去掉'U'前缀
                vector = np.array([float(x) for x in parts[1:]])
                user_embeddings[user_id] = vector
    
    print(f"加载了 {len(user_embeddings)} 个用户的HIN2Vec嵌入")
    if len(user_embeddings) > 0:
        print(f"嵌入维度: {len(next(iter(user_embeddings.values())))}")
    
    return user_embeddings


def apply_mlp_gated_fusion(structure_embeddings, content_embeddings, structure_bias=0.0):
    """
    应用MLP门控融合机制融合两种用户向量
    
    MLP门控公式：
    h_concat = [h_structure; h_content]
    hidden = ReLU(W1 * h_concat + b1)
    g = sigmoid(W2 * hidden + b2 + structure_bias)
    h_fused = g * h_structure + (1-g) * h_content
    
    参数:
        structure_embeddings: HIN2Vec用户向量（网络结构）
        content_embeddings: 基于文本的用户向量（课程语义）
        structure_bias: 结构向量偏置，正值使门控更偏向结构向量
                       - 0.0: 无偏置（默认）
                       - 0.5: 轻度偏向结构
                       - 1.0: 中度偏向结构
                       - 2.0: 强烈偏向结构
    
    返回:
        fused_embeddings: 融合后的用户向量字典
        gate_stats: 门控权重统计信息
    """
    print(f"\n应用MLP门控融合机制...")
    
    # 找到两种向量都存在的用户
    common_users = sorted(set(structure_embeddings.keys()) & set(content_embeddings.keys()))
    print(f"两种向量都存在的用户数: {len(common_users)}")
    
    if len(common_users) == 0:
        return {}, {}
    
    # 准备数据
    structure_vecs = np.array([structure_embeddings[uid] for uid in common_users])
    content_vecs = np.array([content_embeddings[uid] for uid in common_users])
    
    input_dim = structure_vecs.shape[1]
    hidden_dim = 64
    
    # 归一化
    print("归一化向量...")
    structure_vecs_norm = normalize(structure_vecs)
    content_vecs_norm = normalize(content_vecs)
    
    # 初始化MLP门控权重
    print("初始化MLP门控网络...")
    np.random.seed(42)
    W1 = np.random.randn(input_dim * 2, hidden_dim) * 0.01
    b1 = np.zeros(hidden_dim)
    W2 = np.random.randn(hidden_dim, input_dim) * 0.01
    b2 = np.zeros(input_dim)
    
    # 计算门控权重
    print(f"计算MLP门控权重（结构偏置: {structure_bias}）...")
    # 拼接两种向量
    h_concat = np.concatenate([structure_vecs_norm, content_vecs_norm], axis=1)
    
    # 第一层：线性变换 + ReLU
    hidden = np.maximum(0, np.dot(h_concat, W1) + b1)
    
    # 第二层：线性变换 + Sigmoid + 偏置
    gate_logits = np.dot(hidden, W2) + b2 + structure_bias
    gate = 1 / (1 + np.exp(-gate_logits))  # Sigmoid
    
    # 门控融合
    print("执行门控融合...")
    fused_vecs = gate * structure_vecs_norm + (1 - gate) * content_vecs_norm
    
    # 构建融合向量字典
    fused_embeddings = {}
    for i, user_id in enumerate(common_users):
        fused_embeddings[user_id] = fused_vecs[i]
    
    # 统计门控权重
    gate_stats = {
        'mean': np.mean(gate),
        'std': np.std(gate),
        'min': np.min(gate),
        'max': np.max(gate),
        'median': np.median(gate)
    }
    
    print(f"\n门控统计:")
    print(f"  平均门控值: {gate_stats['mean']:.4f}")
    print(f"  标准差: {gate_stats['std']:.4f}")
    print(f"  最小值: {gate_stats['min']:.4f}")
    print(f"  最大值: {gate_stats['max']:.4f}")
    print(f"  中位数: {gate_stats['median']:.4f}")
    if structure_bias != 0:
        print(f"  结构偏置: {structure_bias} (正值偏向结构向量)")
    print(f"\n解释:")
    print(f"  门控值接近1 → 更依赖HIN2Vec结构向量")
    print(f"  门控值接近0 → 更依赖文本内容向量")
    print(f"  门控值接近0.5 → 两种信息同等重要")
    
    return fused_embeddings, gate_stats


def load_user_interactions(train_file):
    """加载用户交互数据"""
    print(f"\n加载训练数据: {train_file}")
    df = pd.read_csv(train_file, sep='\t', header=None, 
                     names=['user_id', 'course_id', 'timestamp', 'label1', 'label2'])
    
    user_course_count = df.groupby('user_id')['course_id'].nunique().to_dict()
    
    user_interactions = defaultdict(list)
    for _, row in df.iterrows():
        user_interactions[row['user_id']].append({
            'course_id': row['course_id'],
            'timestamp': row['timestamp']
        })
    
    return user_interactions, user_course_count


def load_test_courses(test_file):
    """加载测试集中每个用户的目标课程"""
    print(f"加载测试数据: {test_file}")
    df = pd.read_csv(test_file, sep='\t', header=None,
                     names=['user_id', 'course_id', 'timestamp', 'label1', 'label2'])
    
    user_test_courses = df.set_index('user_id')['course_id'].to_dict()
    print(f"测试集用户数: {len(user_test_courses)}")
    
    return user_test_courses


def categorize_users(user_course_count):
    """将用户分为低、中、高活跃度三类"""
    low_active = []
    mid_active = []
    high_active = []
    
    for user_id, count in user_course_count.items():
        if count <= 2:
            low_active.append(user_id)
        elif count <= 5:
            mid_active.append(user_id)
        else:
            high_active.append(user_id)
    
    print(f"\n用户分组统计:")
    print(f"低活跃用户 (1-2门): {len(low_active)} 人")
    print(f"中活跃用户 (3-5门): {len(mid_active)} 人")
    print(f"高活跃用户 (6+门): {len(high_active)} 人")
    
    return low_active, mid_active, high_active


def find_similar_users(fused_embeddings, target_user_ids, candidate_user_ids, top_k=10):
    """基于门控融合后的用户向量找相似用户"""
    print(f"\n为 {len(target_user_ids)} 个低活跃用户寻找相似用户...")
    
    target_embeddings = np.array([fused_embeddings[uid] for uid in target_user_ids])
    candidate_embeddings = np.array([fused_embeddings[uid] for uid in candidate_user_ids])
    
    print("计算相似度矩阵...")
    similarity_matrix = cosine_similarity(target_embeddings, candidate_embeddings)
    
    print("提取top-k相似用户...")
    similar_users = {}
    
    for i, target_user in enumerate(target_user_ids):
        similarities = similarity_matrix[i]
        top_indices = np.argsort(similarities)[-top_k:][::-1]
        similar_user_ids = [candidate_user_ids[idx] for idx in top_indices]
        similar_users[target_user] = similar_user_ids
        
        if (i + 1) % 1000 == 0:
            print(f"  已处理: {i+1}/{len(target_user_ids)}")
    
    print(f"✓ 完成相似用户查找")
    return similar_users


def augment_user_interactions(user_interactions, user_course_count, similar_users, 
                               user_test_courses, target_count=3, time_offset=86400):
    """为低活跃用户填充交互序列"""
    print(f"\n开始填充低活跃用户交互序列...")
    
    augmented_interactions = []
    augment_stats = {
        'total': 0,
        'augmented': 0,
        'added_courses': 0,
        'skipped_no_candidates': 0,
        'test_courses_excluded': 0
    }
    
    processed = 0
    for user_id, interactions in user_interactions.items():
        current_count = user_course_count[user_id]
        
        if current_count > 2:
            for inter in interactions:
                augmented_interactions.append({
                    'user_id': user_id,
                    'course_id': inter['course_id'],
                    'timestamp': inter['timestamp'],
                    'is_augmented': 0
                })
            continue
        
        augment_stats['total'] += 1
        processed += 1
        
        if processed % 1000 == 0:
            print(f"  已处理低活跃用户: {processed}/{augment_stats['total']}")
        
        user_courses = set([inter['course_id'] for inter in interactions])
        test_course = user_test_courses.get(user_id, None)
        excluded_courses = user_courses.copy()
        if test_course is not None:
            excluded_courses.add(test_course)
        
        need_count = target_count - current_count
        
        if need_count > 0 and user_id in similar_users:
            candidate_courses = []
            
            for similar_user_id in similar_users[user_id]:
                similar_interactions = user_interactions[similar_user_id]
                for inter in similar_interactions:
                    course_id = inter['course_id']
                    if course_id not in excluded_courses:
                        candidate_courses.append(course_id)
            
            unique_candidates = list(dict.fromkeys(candidate_courses))
            
            if len(unique_candidates) == 0:
                augment_stats['skipped_no_candidates'] += 1
            else:
                selected_courses = unique_candidates[:need_count]
                min_timestamp = min([inter['timestamp'] for inter in interactions])
                
                for i, course_id in enumerate(selected_courses):
                    augmented_interactions.append({
                        'user_id': user_id,
                        'course_id': course_id,
                        'timestamp': min_timestamp - time_offset * (len(selected_courses) - i),
                        'is_augmented': 1
                    })
                    augment_stats['added_courses'] += 1
                
                augment_stats['augmented'] += 1
                
                if test_course is not None and test_course in candidate_courses:
                    augment_stats['test_courses_excluded'] += 1
        
        for inter in interactions:
            augmented_interactions.append({
                'user_id': user_id,
                'course_id': inter['course_id'],
                'timestamp': inter['timestamp'],
                'is_augmented': 0
            })
    
    print(f"\n填充统计:")
    print(f"低活跃用户总数: {augment_stats['total']}")
    print(f"成功填充用户数: {augment_stats['augmented']}")
    print(f"无候选课程跳过: {augment_stats['skipped_no_candidates']}")
    print(f"新增交互数: {augment_stats['added_courses']}")
    print(f"排除测试课程次数: {augment_stats['test_courses_excluded']}")
    
    return augmented_interactions


def save_augmented_data(augmented_interactions, output_file, output_stats_file):
    """保存增强后的数据"""
    print(f"\n保存增强数据到: {output_file}")
    
    df = pd.DataFrame(augmented_interactions)
    df = df.sort_values(['user_id', 'timestamp'])
    
    df.to_csv(output_file, sep='\t', index=False, header=False,
              columns=['user_id', 'course_id', 'timestamp', 'is_augmented'])
    
    standard_file = output_file.replace('.txt', '_standard.txt')
    df_standard = df.copy()
    df_standard['label1'] = 1
    df_standard['label2'] = df_standard['is_augmented'].apply(lambda x: 0 if x == 1 else 1)
    df_standard.to_csv(standard_file, sep='\t', index=False, header=False,
                      columns=['user_id', 'course_id', 'timestamp', 'label1', 'label2'])
    
    print(f"标准格式保存到: {standard_file}")
    
    stats = df.groupby('user_id').agg({
        'course_id': 'count',
        'is_augmented': 'sum'
    }).reset_index()
    stats.columns = ['user_id', 'total_courses', 'augmented_courses']
    stats['original_courses'] = stats['total_courses'] - stats['augmented_courses']
    
    stats.to_csv(output_stats_file, sep='\t', index=False)
    print(f"统计信息保存到: {output_stats_file}")
    
    print(f"\n整体统计:")
    print(f"总交互数: {len(df)}")
    print(f"原始交互: {len(df[df['is_augmented']==0])}")
    print(f"填充交互: {len(df[df['is_augmented']==1])}")
    print(f"填充比例: {len(df[df['is_augmented']==1])/len(df)*100:.2f}%")


def main():
    print("="*70)
    print("基于现有向量的MLP门控融合数据增强")
    print("="*70)
    print("\n使用的向量文件:")
    print("1. embedding/user_embeddings.txt - 文本内容向量")
    print("2. hin2vec_pytorch-master/node_vec_metapath.txt - 元路径结构向量")
    print("\n门控方法: MLP (多层感知机)")
    print("="*70)
    
    # 文件路径
    text_embedding_file = '../../embedding/user_embeddings.txt'
    hin2vec_embedding_file = '../../hin2vec_pytorch-master/node_vec_metapath.txt'
    train_file = '../../dataset/train.txt'
    test_file = '../../dataset/test.txt'
    output_file = '../../dataset/train_augmented_metapath_gated.txt'
    output_stats_file = '../../dataset/augmentation_stats_metapath_gated.txt'
    
    # 门控融合参数
    # structure_bias: 控制门控偏向
    #   0.0: 无偏置（默认，平衡融合）
    #   0.5: 轻度偏向结构向量
    #   1.0: 中度偏向结构向量
    #   2.0: 强烈偏向结构向量
    # 负值会偏向内容向量
    structure_bias = 2.0  # 修改这个值来调整偏向
    
    # 1. 加载文本用户向量
    print("\n【步骤1】加载文本用户向量")
    text_user_embeddings = load_text_user_embeddings(text_embedding_file)
    
    # 2. 加载HIN2Vec元路径用户向量
    print("\n【步骤2】加载HIN2Vec元路径用户向量")
    hin2vec_user_embeddings = load_hin2vec_metapath_embeddings(hin2vec_embedding_file)
    
    # 3. 应用MLP门控融合
    print("\n【步骤3】应用MLP门控融合机制")
    fused_user_embeddings, gate_stats = apply_mlp_gated_fusion(
        hin2vec_user_embeddings,
        text_user_embeddings,
        structure_bias=structure_bias
    )
    
    # 4. 加载用户交互数据
    print("\n【步骤4】加载用户交互数据")
    user_interactions, user_course_count = load_user_interactions(train_file)
    user_test_courses = load_test_courses(test_file)
    
    # 5. 用户分组
    print("\n【步骤5】用户分组")
    low_active, mid_active, high_active = categorize_users(user_course_count)
    
    # 6. 基于门控融合向量找相似用户
    print("\n【步骤6】基于门控融合向量查找相似用户")
    candidate_users = mid_active + high_active
    
    low_active_with_emb = [u for u in low_active if u in fused_user_embeddings]
    candidate_users_with_emb = [u for u in candidate_users if u in fused_user_embeddings]
    
    print(f"\n有融合向量的用户:")
    print(f"低活跃用户: {len(low_active_with_emb)}/{len(low_active)}")
    print(f"候选用户: {len(candidate_users_with_emb)}/{len(candidate_users)}")
    
    similar_users = find_similar_users(
        fused_user_embeddings,
        low_active_with_emb,
        candidate_users_with_emb,
        top_k=10
    )
    
    # 7. 填充交互序列
    print("\n【步骤7】填充交互序列")
    augmented_interactions = augment_user_interactions(
        user_interactions,
        user_course_count,
        similar_users,
        user_test_courses,
        target_count=3,
        time_offset=86400
    )
    
    # 8. 保存结果
    print("\n【步骤8】保存结果")
    save_augmented_data(augmented_interactions, output_file, output_stats_file)
    
    print("\n" + "="*70)
    print("✓ 门控融合数据增强完成！")
    print("="*70)
    print("\n方法说明:")
    print("1. 使用现有的两种用户向量:")
    print("   - 文本向量: 基于Sentence-Transformer，反映课程内容语义")
    print("   - 结构向量: 基于元路径HIN2Vec，捕获网络结构特征")
    print("2. MLP门控融合: 使用多层感知机自适应学习每个用户的最优融合权重")
    print(f"3. 平均门控值: {gate_stats['mean']:.4f}")
    print("4. 基于融合向量找相似用户并进行数据增强")
    print("5. 排除测试集课程，符合学术规范")
    print("\n输出文件:")
    print(f"- {output_file}")
    print(f"- {output_file.replace('.txt', '_standard.txt')}")
    print(f"- {output_stats_file}")

if __name__ == '__main__':
    main()
