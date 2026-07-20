"""
生成课程的嵌入向量
基于课程名称和描述，使用sentence-transformers生成128维向量
"""

import os
import json
import numpy as np
from sentence_transformers import SentenceTransformer

print("=" * 70)
print("生成课程嵌入向量")
print("=" * 70)

# 创建输出目录
os.makedirs('embedding', exist_ok=True)

# 步骤1: 读取课程ID映射
print("\n步骤1: 读取课程ID映射...")

course_id_to_index = {}
index_to_course_id = {}

with open('mappings/course_id_mapping.txt', 'r', encoding='utf-8') as f:
    next(f)  # 跳过表头
    for line in f:
        parts = line.strip().split('\t')
        if len(parts) >= 2:
            index = int(parts[0])
            course_id = parts[1]
            course_id_to_index[course_id] = index
            index_to_course_id[index] = course_id

print(f"  ✓ 读取 {len(course_id_to_index)} 个课程ID映射")

# 步骤2: 读取课程数据并整合文本
print("\n步骤2: 整合课程文本数据...")

course_texts = {}  # {course_index: text}
course_info = {}   # {course_index: {name, about}}

with open('filtered_data/course_2018.json', 'r', encoding='utf-8') as f:
    for line in f:
        try:
            course = json.loads(line.strip())
            course_id = course.get('id', '')
            name = course.get('name', '')
            about = course.get('about', '')
            
            # 清理about字段中的HTML标签
            import re
            about_clean = re.sub(r'<[^>]+>', '', about)
            about_clean = re.sub(r'\s+', ' ', about_clean).strip()
            
            # 组合课程名称和描述
            text = f"{name}. {about_clean}"
            
            if course_id in course_id_to_index:
                index = course_id_to_index[course_id]
                course_texts[index] = text
                course_info[index] = {
                    'id': course_id,
                    'name': name,
                    'about': about_clean[:200]  # 保存前200字符用于查看
                }
        except Exception as e:
            continue

print(f"  ✓ 整合 {len(course_texts)} 门课程的文本数据")

# 步骤3: 保存课程文本文件
print("\n步骤3: 保存课程文本文件...")

with open('embedding/course_texts.txt', 'w', encoding='utf-8') as f:
    f.write('课程编号\t课程名称\t课程描述\n')
    for index in sorted(course_texts.keys()):
        info = course_info[index]
        f.write(f"{index}\t{info['name']}\t{info['about']}\n")

print(f"  ✓ 课程文本文件已保存: embedding/course_texts.txt")

# 步骤4: 使用sentence-transformers生成课程嵌入
print("\n步骤4: 生成课程嵌入向量...")
print("  正在加载sentence-transformers模型...")

try:
    # 使用多语言模型，支持中文
    model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
    print("  ✓ 模型加载成功")
except Exception as e:
    print(f"  ✗ 模型加载失败: {e}")
    print("  提示: 请先安装 sentence-transformers: pip install sentence-transformers")
    exit(1)

# 准备文本列表（按课程编号顺序）
texts_list = []
indices_list = []

for index in sorted(course_texts.keys()):
    texts_list.append(course_texts[index])
    indices_list.append(index)

print(f"  正在编码 {len(texts_list)} 门课程...")

# 批量编码
course_embeddings_raw = model.encode(texts_list, show_progress_bar=True, batch_size=32)

print(f"  ✓ 原始嵌入维度: {course_embeddings_raw.shape}")

# 降维到128维（如果原始维度不是128）
if course_embeddings_raw.shape[1] != 128:
    print(f"  正在降维到128维...")
    from sklearn.decomposition import PCA
    pca = PCA(n_components=128)
    course_embeddings_128 = pca.fit_transform(course_embeddings_raw)
    print(f"  ✓ PCA降维完成，解释方差比: {pca.explained_variance_ratio_.sum():.4f}")
else:
    course_embeddings_128 = course_embeddings_raw

# 创建完整的课程嵌入矩阵（包括所有课程编号）
max_course_index = max(course_id_to_index.values())
course_embeddings_matrix = np.zeros((max_course_index + 1, 128))

for i, index in enumerate(indices_list):
    course_embeddings_matrix[index] = course_embeddings_128[i]

# 保存课程嵌入
np.save('embedding/course_embeddings.npy', course_embeddings_matrix)
print(f"  ✓ 课程嵌入已保存: embedding/course_embeddings.npy")
print(f"  ✓ 嵌入矩阵形状: {course_embeddings_matrix.shape}")

# 步骤5: 生成统计信息
print("\n步骤5: 生成统计信息...")

course_norms = np.linalg.norm(course_embeddings_matrix, axis=1)
non_zero_courses = np.sum(course_norms > 0)

print(f"\n课程嵌入统计:")
print(f"  总课程数: {course_embeddings_matrix.shape[0]}")
print(f"  非零向量数: {non_zero_courses}")
print(f"  向量维度: {course_embeddings_matrix.shape[1]}")
print(f"  平均范数: {course_norms[course_norms > 0].mean():.4f}")
print(f"  范数标准差: {course_norms[course_norms > 0].std():.4f}")

# 步骤6: 示例展示
print("\n步骤6: 嵌入向量示例...")

print("\n课程嵌入示例（课程0的前10维）:")
print(f"  {course_embeddings_matrix[0][:10]}")

print("\n" + "=" * 70)
print("课程嵌入向量生成完成！")
print("=" * 70)
print("\n生成的文件:")
print("  1. embedding/course_texts.txt        - 课程文本数据")
print("  2. embedding/course_embeddings.npy   - 课程嵌入向量 (shape: [n_courses, 128])")
print("=" * 70)
