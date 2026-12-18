"""
生成用户的嵌入向量
基于用户学习的课程序列，融合课程向量生成128维向量
方法：简单平均（所有课程权重相同）+ L2归一化
"""

import os
import numpy as np
from collections import defaultdict

print("=" * 70)
print("生成用户嵌入向量")
print("=" * 70)

# 创建输出目录
os.makedirs('embedding', exist_ok=True)

# 步骤1: 加载课程嵌入向量
print("\n步骤1: 加载课程嵌入向量...")

if not os.path.exists('embedding/course_embeddings.npy'):
    print("  ✗ 错误: 未找到课程嵌入文件")
    print("  请先运行 generate_course_embeddings.py 生成课程向量")
    exit(1)

course_embeddings_matrix = np.load('embedding/course_embeddings.npy')
print(f"  ✓ 课程嵌入加载成功")
print(f"  ✓ 嵌入矩阵形状: {course_embeddings_matrix.shape}")

# 步骤2: 读取用户-课程交互数据
print("\n步骤2: 读取用户-课程交互数据...")

user_courses = defaultdict(list)

with open('filtered_data/user_course_interactions.txt', 'r', encoding='utf-8') as f:
    for line in f:
        parts = line.strip().split('\t')
        if len(parts) >= 2:
            user_id = int(parts[0])
            course_id = int(parts[1])
            user_courses[user_id].append(course_id)

print(f"  ✓ 读取 {len(user_courses)} 个用户的学习记录")

# 统计用户学习课程数量
course_counts = [len(courses) for courses in user_courses.values()]
print(f"  ✓ 平均每用户学习课程数: {np.mean(course_counts):.2f}")
print(f"  ✓ 最少学习课程数: {np.min(course_counts)}")
print(f"  ✓ 最多学习课程数: {np.max(course_counts)}")

# 步骤3: 生成用户嵌入向量
print("\n步骤3: 生成用户嵌入向量...")
print("  方法: 简单平均（所有课程权重相同）+ L2归一化")

num_users = max(user_courses.keys()) + 1
user_embeddings_matrix = np.zeros((num_users, 128))

for user_id, course_ids in user_courses.items():
    # 获取这些课程的嵌入向量
    course_vecs = [course_embeddings_matrix[cid] for cid in course_ids]
    
    if len(course_vecs) > 0:
        # 简单平均：所有课程权重相同
        user_embedding = np.mean(course_vecs, axis=0)
        
        # L2归一化
        norm = np.linalg.norm(user_embedding)
        if norm > 0:
            user_embedding = user_embedding / norm
        
        user_embeddings_matrix[user_id] = user_embedding
    
    if (user_id + 1) % 5000 == 0:
        print(f"  已处理 {user_id + 1} 个用户...")

# 保存用户嵌入
np.save('embedding/user_embeddings.npy', user_embeddings_matrix)
print(f"  ✓ 用户嵌入已保存: embedding/user_embeddings.npy")
print(f"  ✓ 嵌入矩阵形状: {user_embeddings_matrix.shape}")

# 步骤4: 生成统计信息
print("\n步骤4: 生成统计信息...")

user_norms = np.linalg.norm(user_embeddings_matrix, axis=1)
non_zero_users = np.sum(user_norms > 0)

print(f"\n用户嵌入统计:")
print(f"  总用户数: {user_embeddings_matrix.shape[0]}")
print(f"  非零向量数: {non_zero_users}")
print(f"  向量维度: {user_embeddings_matrix.shape[1]}")
print(f"  平均范数: {user_norms[user_norms > 0].mean():.4f}")
print(f"  范数标准差: {user_norms[user_norms > 0].std():.4f}")

# 步骤5: 示例展示
print("\n步骤5: 嵌入向量示例...")

print("\n用户嵌入示例（用户0的前10维）:")
print(f"  {user_embeddings_matrix[0][:10]}")

# 计算一个用户和其学习过的课程的相似度
if len(user_courses[0]) > 0:
    user_vec = user_embeddings_matrix[0]
    course_id = user_courses[0][0]
    course_vec = course_embeddings_matrix[course_id]
    
    # 归一化课程向量
    course_vec_norm = course_vec / np.linalg.norm(course_vec) if np.linalg.norm(course_vec) > 0 else course_vec
    
    similarity = np.dot(user_vec, course_vec_norm)
    print(f"\n用户0与其学习的课程{course_id}的余弦相似度: {similarity:.4f}")

print("\n" + "=" * 70)
print("用户嵌入向量生成完成！")
print("=" * 70)
print("\n生成的文件:")
print("  1. embedding/user_embeddings.npy     - 用户嵌入向量 (shape: [n_users, 128])")
print("\n说明:")
print("  - 用户向量 = 其学习过的所有课程向量的简单平均")
print("  - 所有课程权重相同，不使用时间衰减")
print("  - 最后进行L2归一化，使所有用户向量的范数为1")
print("=" * 70)
