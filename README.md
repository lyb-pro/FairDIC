# FairHINT

**FairHINT**: Fairness Course Recommendation via Fusing Heterogeneous Information Networks and Textual Content

面向 MOOC 场景的公平性课程推荐方法。通过异构信息网络（HIN）结构嵌入与课程文本语义嵌入的门控融合，为低活跃用户生成可靠伪交互，在提升推荐准确率的同时缩小用户群体间的性能差距。

---

## 方法流程

```
异构图构建 → 元路径游走 + HIN2Vec（结构嵌入）
                ↓
课程文本 → Sentence-BERT（文本嵌入）→ 用户级聚合
                ↓
         MLP 门控融合
                ↓
    相似用户检索 → 低活跃用户数据增强
                ↓
         下游推荐模型训练（如 BPR）
```

| 模块 | 说明 | 对应代码 |
|------|------|----------|
| 结构特征提取 | 元路径引导随机游走 + HIN2Vec | `metapath_walker.py`, `model.py`, `main_metapath.py` |
| 文本特征提取 | Sentence-BERT 编码课程标题/描述 | `generate_course_embeddings.py`（课程）；`embedding/user_embeddings.*`（用户） |
| 门控融合 | MLP 自适应融合结构/文本向量 | `augment_with_existing_embeddings.py` |
| 相似用户增强 | 为劣势组用户补充伪交互 | `augment_with_existing_embeddings.py` |

---

## 环境依赖

- Python ≥ 3.8
- CUDA（可选，用于加速 HIN2Vec 训练）

```bash
cd FairHINT
pip install -r requirements.txt
```

评估阶段若使用 `BPR - MOOC`，还需：

```bash
pip install tensorboardX
```


## 快速开始
### Step 0：进入项目目录

```bash
cd FairHINT
```

### Step 1：结构路径 — 元路径游走 + HIN2Vec

从异构图学习节点结构嵌入。

```bash
python main_metapath.py
```

### Step 2：文本路径 — 课程 / 用户语义嵌入
```bash
python generate_course_embeddings.py
```

使用模型：`paraphrase-multilingual-MiniLM-L12-v2`，再 PCA 投影到 128 维。

### Step 3：门控融合 + 公平性数据增强

```bash
python augment_with_existing_embeddings.py
```


### Step 4：下游推荐评估
FairHINT 输出增强训练集后，可接入任意基座推荐器。


## 引用

若本代码对您的研究有帮助，请引用 FairHINT 论文：

```
FairHINT: Fairness Course Recommendation via Fusing Heterogeneous Information Networks and Textual Content
```
