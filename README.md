# FairDIC：基于双层信息补偿的公平课程推荐

**FairDIC: Fair Course Recommendation under Interaction Imbalance via Dual-Level Information Compensation**

FairDIC 面向 MOOC 场景，旨在缩小不同活跃度用户之间的推荐性能差距。针对交互稀疏与不平衡问题，FairDIC 在表示层通过门控机制融合异构信息网络（HIN）的结构信息与课程文本语义，在行为层根据相似用户的选课记录为低活跃用户补充伪交互。

---

## 方法流程

```
表示层补偿
  异构图 → 元路径游走 + HIN2Vec → 用户结构嵌入
  课程文本 → Sentence-BERT → 按用户聚合 → 用户语义嵌入
                ↓
         MLP 门控融合
                ↓
行为层补偿
  相似用户检索 → 为低活跃用户补充伪交互
                ↓
         下游推荐模型训练（如 BPR）
```

| 模块 | 说明 | 对应代码 |
|------|------|----------|
| 结构特征提取 | 元路径引导随机游走 + HIN2Vec | `hin2vec/main_metapath.py`、`hin2vec/metapath_walker.py`、`hin2vec/model.py` |
| 文本特征提取 | 用 Sentence-BERT 编码课程标题和描述，按用户取均值 | `generate_course_embeddings.py`、`generate_user_embeddings.py` |
| 门控融合 | MLP 自适应融合结构/文本向量 | `augment_embeddings.py` |
| 行为层补偿 | 检索相似用户，为低活跃用户补充伪交互 | `augment_embeddings.py` |

---

## 环境依赖

- Python ≥ 3.8
- CUDA（可选，用于加速 HIN2Vec 训练）

```bash
cd FairDIC
pip install -r requirements.txt
```

使用 `BPR - MOOC` 评估时还需安装 `tensorboardX`。

```bash
pip install tensorboardX
```

## 快速开始

### Step 0：进入项目目录（已进入可跳过）

```bash
cd FairDIC
```

### Step 1：结构路径 — 元路径游走 + HIN2Vec

在脚本中指定 `heterogeneous_graph/` 下的 CSV 文件，按表头设置索引列。

```bash
python hin2vec/main_metapath.py
```

### Step 2：文本路径 — 课程 / 用户语义嵌入

已有用户向量保存在 `Vector/mooc/` 和 `Vector/icra/` 下，可直接用于 Step 3。重新生成时需准备课程 ID 映射、课程文本和选课记录。

```bash
python generate_course_embeddings.py
python generate_user_embeddings.py
```

使用 `paraphrase-multilingual-MiniLM-L12-v2` 编码课程文本，再用 PCA 降至 128 维。

### Step 3：门控融合 + 行为层补偿

在脚本中配置 `node_vec_metapath.txt`、`user_embeddings.txt`、训练集和测试集的路径及输出目录。

```bash
python augment_embeddings.py
```

### Step 4：下游推荐评估

将 FairDIC 输出的增强训练集接入下游推荐模型（如 BPR），评估推荐准确性和群体公平性。

## 引用

若本代码对您的研究有帮助，请引用以下论文。

```
FairDIC: Fair Course Recommendation under Interaction Imbalance via Dual-Level Information Compensation
```
