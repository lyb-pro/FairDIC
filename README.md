# FairHINT

**FairHINT**: Fairness Course Recommendation via Fusing Heterogeneous Information Networks and Textual Content

面向 MOOC 场景的公平性课程推荐方法。通过异构信息网络（HIN）结构嵌入与课程文本语义嵌入的门控融合，为低活跃用户生成可靠伪交互，在提升推荐准确率的同时缩小用户群体间的性能差距。

---

## 方法流程（对应论文）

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
| 推荐评估 | 在增强数据上训练推荐器 | 同级目录 `BPR - MOOC/` |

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

---

## 目录结构

```
FairHINT/
├── main_metapath.py              # Step1: 元路径 HIN2Vec 训练入口
├── metapath_walker.py            # 异构图加载与元路径游走
├── model.py                      # HIN2Vec 模型与负采样数据集
├── generate_course_embeddings.py # （可选）生成课程文本嵌入
├── augment_with_existing_embeddings.py  # Step2: 门控融合 + 数据增强
├── heterogeneous_graph.csv       # 异构信息网络边表
├── xuetangx.csv                  # 原始课程/交互相关数据
├── node_vec_metapath.txt         # 结构节点嵌入（训练后生成，仓库已提供）
├── meta_path_vec.txt             # 元路径嵌入
├── hin2vec_metapath.pt           # 完整 HIN2Vec 模型
├── embedding/
│   ├── user_embeddings.txt       # 用户文本嵌入
│   ├── course_embeddings.txt     # 课程文本嵌入
│   └── course_texts.txt          # 课程文本原文
└── data/
    ├── mooc.train.txt            # MOOCCube 训练集
    ├── mooc.test.txt             # MOOCCube 测试集
    ├── mooc.test.negative.txt    # 测试负样本
    ├── icra.train.txt            # ICRA 训练集
    ├── icra.test.txt
    └── icra.test.negative.txt
```

---

## 数据说明

### 数据集（论文）

| 数据集 | 用户数 | 课程数 | 交互数 | 稀疏度 |
|--------|--------|--------|--------|--------|
| MOOCCube | 28,110 | 380 | 112,866 | 98.94% |
| ICRA | 11,528 | 1,812 | 25,344 | 99.88% |

### 交互文件格式

`data/*.train.txt` / `*.test.txt`（制表符分隔，无表头）：

```
user_id    course_id    timestamp    label    flag
```

- `label`：训练时非 0 样本参与学习（与 BPR 加载逻辑一致）
- `flag`：0/1，可用于标记增强交互等

### 异构图格式

`heterogeneous_graph.csv`：

```
,dest_node,source_node,weight,source_class,dest_class,edge_class
0,C263,U0,1.0,U,C,U-C
```

节点类型：`U`（用户）、`C`（课程）、`V`（视频）、`K`（知识概念）。

### 嵌入格式

- **结构嵌入** `node_vec_metapath.txt`：首行为维度索引；后续行为 `节点ID 维1 维2 ...`，用户节点形如 `U0`、`U1`
- **文本嵌入** `embedding/user_embeddings.txt`：`user_id<TAB>维1 维2 ...`（128 维）

---

## 快速开始（推荐：使用已提供嵌入）

仓库已包含预训练的结构嵌入与文本嵌入，可直接做门控融合与数据增强：

```bash
cd FairHINT

# 门控融合 + 为低活跃用户生成增强训练集
python augment_with_existing_embeddings.py
```

输出：

- `data/mooc.augment.train.txt`：增强后的训练数据
- `data/augmentation_stats_metapath_gated.txt`：增强统计

然后将增强数据拷贝到推荐代码目录并训练（见下文「下游推荐评估」）。

---

## 完整复现流程

### Step 0：进入项目目录

```bash
cd FairHINT
```

### Step 1：结构路径 — 元路径游走 + HIN2Vec

从异构图学习节点结构嵌入。

```bash
python main_metapath.py
```

**主要超参数**（与论文 Implementation Details 一致）：

| 参数 | 默认值 | 含义 |
|------|--------|------|
| `walk` | 1 | 每个节点游走次数（论文可调 1/5/10/15/20） |
| `walk_length` | 20 | 游走长度（论文可调 3/5/10/15/20） |
| `window` | 4 | 上下文窗口 |
| `embed_size` | 128 | 嵌入维度 |
| `neg` | 5 | 负采样数 |
| `n_epoch` | 30 | 训练轮数 |
| `batch_size` | 2000 | 批大小 |
| 优化器 | AdamW, lr=0.001 | — |

**元路径及权重**（代码中已配置）：

| 元路径 | 权重 | 语义 |
|--------|------|------|
| U–C–U | 2.0 | 共修课程的用户相似 |
| U–C–K–C–U | 1.5 | 共享知识概念 |
| U–C–V–C–U | 1.0 | 共享课程视频 |
| U–C–V–K–V–C–U | 0.5 | 视频 + 知识概念复合关联 |

**输出文件**：

- `node_vec_metapath.txt`：节点结构嵌入
- `meta_path_vec.txt`：元路径嵌入
- `hin2vec_metapath.pt`：完整模型

> 说明：图规模较大时，游走与训练较耗时。若已有 `node_vec_metapath.txt`，可跳过本步。

### Step 2：文本路径 — 课程 / 用户语义嵌入

仓库已提供：

- `embedding/course_embeddings.txt` / `.npy`
- `embedding/user_embeddings.txt` / `.npy`

用户文本向量由用户所学课程的文本嵌入均值聚合得到（对应论文 mean pooling）。

若需从原始课程文本重新生成课程嵌入（需额外准备 `mappings/`、`filtered_data/course_2018.json`）：

```bash
python generate_course_embeddings.py
```

使用模型：`paraphrase-multilingual-MiniLM-L12-v2`，再 PCA 投影到 128 维。

### Step 3：门控融合 + 公平性数据增强

```bash
python augment_with_existing_embeddings.py
```

流程：

1. 加载结构嵌入 `node_vec_metapath.txt` 与文本嵌入 `embedding/user_embeddings.txt`
2. MLP 门控融合：  
   \(\mathbf{g}=\sigma(W_2\,\mathrm{ReLU}(W_1[\mathbf{u}^s;\mathbf{u}^t]+\mathbf{b}_1)+\mathbf{b}_2)\)  
   \(\mathbf{u}^f=\mathbf{g}\odot\mathbf{u}^s+(1-\mathbf{g})\odot\mathbf{u}^t\)
3. 按交互数划分用户：劣势组（当前实现：仅 1 门课）、优势组（≥2 门）
4. 基于融合向量余弦相似度检索 Top-K 相似优势用户（默认 K=10）
5. 向劣势用户补充伪交互（默认不超过其原交互数的 30%，并排除测试集课程）

可调参数（脚本内）：

| 参数 | 默认 | 说明 |
|------|------|------|
| `structure_bias` | 2.0 | 门控偏向结构向量的偏置（0=平衡；越大越偏结构） |
| `top_k` | 10 | 相似用户数 |
| `max_augment_ratio` | 0.3 | 最大增强比例 |

> 论文中活动阈值示例：MOOCCube 上 \(\tau_l=3,\tau_h=5\)。当前脚本以「1 门课用户」为增强目标；若需严格对齐论文阈值，请修改 `categorize_users()` 中的分组逻辑。

### Step 4：下游推荐评估（BPR）

FairHINT 输出增强训练集后，可接入任意基座推荐器。本仓库同级提供 BPR 实现：

```bash
# 将增强数据放到 BPR 数据目录
copy data\mooc.augment.train.txt "..\BPR - MOOC\data\mooc.augment.train.txt"

cd "..\BPR - MOOC"
python main.py --factor_num=32 --epochs=50 --batch_size=4096 --lr=0.01 --lamda=0.001
```

`BPR - MOOC/config.py` 中：

- `dataset = 'mooc'`：使用 MOOCCube；可改为 `'icra'`
- 原始训练：`mooc.train.txt`
- 增强训练：`mooc.augment.train.txt`（`use_augmented=True` 时加载）

评估指标：

- 准确率：HR@K、NDCG@K
- 公平性：MAD、WGFI（及 DP/EO）

---

## 使用 ICRA 数据集

1. 将 `config.py`（或增强脚本中的路径）改为 ICRA：
   - `data/icra.train.txt`
   - `data/icra.test.txt`
   - `data/icra.test.negative.txt`
2. 若需重新学习结构嵌入，请准备对应的 `heterogeneous_graph.csv` 后重新运行 `main_metapath.py`
3. 同步替换文本嵌入文件后，再运行增强与推荐训练

---

## 常见问题

**Q: 没有 GPU 能否训练？**  
可以。`main_metapath.py` 会自动选择 `cuda:0` 或 `cpu`，CPU 更慢。

**Q: 能否跳过 HIN2Vec 训练？**  
可以。直接使用已有的 `node_vec_metapath.txt` 与 `embedding/user_embeddings.txt`，从 Step 3 开始即可。

**Q: 增强脚本报找不到文件？**  
请在 `FairHINT/` 根目录下执行命令，不要在子目录中运行。

**Q: Windows 下多进程报错？**  
HIN2Vec / BPR 入口已调用 `multiprocessing.freeze_support()`；DataLoader 的 `num_workers` 建议保持为 0。

---

## 引用

若本代码对您的研究有帮助，请引用 FairHINT 论文：

```
FairHINT: Fairness Course Recommendation via Fusing Heterogeneous Information Networks and Textual Content
```
