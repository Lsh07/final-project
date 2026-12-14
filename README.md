# NumPy OpenCLIP 图文检索

《Python 程序设计》Final Project：**不使用 PyTorch / OpenCLIP 框架，只用 NumPy 复现一个已经微调好的 OpenCLIP ViT-B/32 双塔前向计算**，并完成文本检索图像、图像检索文本的演示。

项目不训练任何参数，全部权重来自课程提供的 `openclip.npz`。核心工作是把 9 组 TODO（共 46 个步骤）补全为可运行的 NumPy 代码，并保证输出与教师提供的独立 FP32 参考在 `rtol=5e-4, atol=5e-5` 内一致。

![双塔数据流](docs/architecture.png)

## 演示效果

文本 → 图像（图库共 10 张候选）：

```text
$ python test.py --text "a 1948 Tucker 48 automobile on display"
...\demo_data\images\n24_013f8125-c120-525a-89c1-e12d6ae07bc6.jpg
```

图像 → 文本：

```text
$ python test.py --image demo_data/images/n24_0008f3ae-3f53-53e7-8439-163c0024c186.jpg
caption: Alex Mather, left, and Adam Hansmann, co-founders of the subscription-based sports news website, The Athletic, pose for a portrait in their headquarters in San Francisco in 2017.
headline: The Athletic Lays Off 8 Percent of Staff
```

| 文本 → 图像 | 图像 → 文本 |
| --- | --- |
| ![t2i](docs/demo-text-to-image.png) | ![i2t](docs/demo-image-to-text.png) |

## 数据流：输入什么、经过什么、输出什么

| 阶段 | 模块 | 输入 | 输出 |
| --- | --- | --- | --- |
| 图像预处理 | `preprocess_image.py` | 任意 JPG/PNG | `[B, 3, 224, 224]`，float32，OpenCLIP 均值/方差标准化 |
| 图像切块 | `ImageEncoder.patchify` | `[B, 3, 224, 224]` | `[B, 49, 3072]`，7×7 个 32×32 图块 |
| 图像嵌入 | `ImageEncoder.embed` | `[B, 49, 3072]` | `[B, 50, 768]`，49 patch + 1 CLS，加位置编码 |
| 图像编码 | 12 × `TransformerBlock` | `[B, 50, 768]` | `[B, 50, 768]` |
| 图像池化 | `ImageEncoder.__call__` | `[B, 50, 768]` | `[B, 512]`，取 CLS → LN → 投影 → L2 |
| 文本预处理 | `preprocess_text.py` | 任意 Unicode 文本 | `[B, 77]`，SOT + BPE + EOT + PAD |
| 文本嵌入 | `TextEncoder.embed` | `[B, 77]` | `[B, 77, 512]`，词向量 + 位置编码 |
| 文本编码 | 12 × `TransformerBlock(causal=True)` | `[B, 77, 512]` | `[B, 77, 512]` |
| 文本池化 | `TextEncoder.__call__` | `[B, 77, 512]` | `[B, 512]`，取首个 EOT → LN → 投影 → L2 |
| 相似度 | `CLIP.similarity` | 两个 `[B, 512]` | `[N, M]` 余弦相似度矩阵 |
| 损失（训练视角） | `CLIP.contrastive_loss` | 配对的两组 `[B, 512]` | 对称 InfoNCE 标量 |
| 检索（推理） | `CLIP.rank` | `[N]` 分数 | 降序索引，取 Top-K |

两个塔的输出都做了 L2 归一化，所以矩阵乘法 `images @ texts.T` 直接就是余弦相似度。

## 目录结构

```text
.
├── clip.py               # 加载权重、相似度、对称对比损失、排序
├── image_encoder.py      # ViT-B/32 图像塔
├── text_encoder.py       # 文本塔（因果注意力 + EOT 池化）
├── preprocess_image.py   # 图像 resize/crop/归一化（课程提供）
├── preprocess_text.py    # 原始 BPE 分词与 77 长度编码（课程提供）
├── test.py               # 参考校验、单条查询、交互模式
├── data.csv              # 20,000 条原始图文记录（未入库，见下）
├── openclip.npz          # 613 MB 微调权重（未入库，见下）
├── demo_data/            # 10 张图片、cases.json、教师参考特征
├── docs/                 # 架构图、演示结果、校验日志
└── requirements.txt
```

## 环境与权重

- Python 3.9+（本机验证：Python 3.13.14）
- NumPy、Pillow，无需 GPU、无需联网

```bash
python -m pip install -r requirements.txt
```

仓库**不包含**两个大文件，需要从课程附件复制到项目根目录：

| 文件 | 大小 | 用途 |
| --- | ---: | --- |
| `openclip.npz` | 约 613 MB | 微调后的 ViT-B/32 权重 + BPE merges，运行必需 |
| `data.csv` | 约 24 MB | 20,000 条原始记录，仅 `--full-gallery` 恢复数据时需要 |

`openclip.npz` 超过 GitHub 单文件 100 MB 限制，因此没有提交；目录结构与课程附件保持一致，放回根目录即可运行。

## 运行

```bash
# 1. 数值校验：预处理 token、图像/文本嵌入、对称损失、10 个检索样例
python test.py --check

# 2. 单条文本查询
python test.py --text "a 1948 Tucker 48 automobile on display"

# 3. 单条图像查询
python test.py --image demo_data/images/n24_0008f3ae-3f53-53e7-8439-163c0024c186.jpg

# 4. 交互模式：直接输入文字或粘贴图片路径，q 退出
python test.py --interactive

# 5. 导出检索结果（图片 + caption + results.json）
python test.py --text "ice cream shop" --output results
```

首次运行会把 613 MB 权重读入内存；在本机 CPU 上模型加载约 0.6 秒，单张图 / 单段文本前向约 0.3 秒。`test.py` 默认把 OpenBLAS 线程数限制为 4，避免小矩阵多线程反而变慢。

## 验证结果

`python test.py --check` 的实际输出（完整日志见 [`docs/check.log`](docs/check.log)）：

```text
PASS: image/text embeddings agree with teacher FP32 reference
PASS: symmetric CLIP loss = 1.2921942248535493e-05
T2I-01 ... T2I-05 PASS
I2T-01 ... I2T-05 PASS
Passed 10/10 curated examples; 10 candidates; this is not dataset accuracy.
```

补充统计（10 张图的固定小图库）：

- 图像嵌入、文本嵌入均为 `[10, 512]`；
- 双向 Top-1 均为 10/10；
- 正确配对余弦相似度均值 0.782，最低 0.743；
- 非配对最高相似度 0.679，仍低于最低的正确配对，但余量只有约 0.064。

因此这组结果只能说明**前向数值正确、演示样例可复现**，不能当作 20,000 条数据上的准确率。图库越小，随机猜中的概率越高，10/10 的说服力有限。

## 实现要点

### 1. Patchify：先拆网格，再转置，最后展平

```python
grid = images.reshape(B, 3, 7, 32, 7, 32)
grid = grid.transpose(0, 2, 4, 1, 3, 5)   # [B,7,7,3,32,32]
patches = grid.reshape(B, 49, 3072)
```

不能直接 `reshape(B, 49, 3072)`：那样会按“通道 → 行像素”的内存顺序切分，把不同 patch 的像素混在一起。转置后 49 个 patch 才成为 token 轴，patch 内按 C,H,W 展平，与卷积 `kernel_size=32, stride=32` 的顺序一致。

### 2. 多头注意力：只转置最后两轴

```python
qkv = x @ self.qkv_weight.T + self.qkv_bias
q, k, v = qkv[..., :768], qkv[..., 768:1536], qkv[..., 1536:]
q = q.reshape(B, L, 12, 64).transpose(0, 2, 1, 3)   # [B,12,L,64]
scores = q @ k.transpose(0, 1, 3, 2) / np.sqrt(64)
```

对 4 维数组写 `k.T` 会把 batch、head 轴一起反转，矩阵维度直接错位；必须写 `transpose(0,1,3,2)`，只交换最后两个轴。softmax 先减行最大值再取 exp，避免 `exp` 溢出。

### 3. 权重方向：`[out,in]` 与 `[in,out]` 不能混

OpenCLIP 的线性层（`in_proj`、`out_proj`、`c_fc`、`c_proj`）按 `[out,in]` 存储，所以统一写 `x @ W.T + b`；但 `visual.proj` 和 `text_projection` 已经是 `[in,out]`，直接 `x @ W`，再转置就会得到完全错误的 512 维向量。这个错误不会报形状异常（768×768 的文本投影转置后仍可相乘），只会让数值悄悄偏离参考。

### 4. 文本塔：因果掩码 + 首个 EOT

12 层都传 `causal=True`，位置 `i` 的 query 只能看到 `0..i` 的 key。池化时不能用最后一个非 PAD token，而要取**第一个 EOT=49407**：EOT 之前的 token 才是这句话；用户文本内部即使出现 EOT，也仍然取第一个。`text_projection` 同样不转置。

### 5. 对称对比损失

```python
logits = similarity(images, texts) * exp(logit_scale)
for direction in (logits, logits.T):
    shifted = direction - direction.max(axis=1, keepdims=True)
    loss = log(exp(shifted).sum(axis=1)) - shifted.diagonal()
```

两个方向（图→文、文→图）各算一次交叉熵再平均。这里同样先减行最大值；正确项用 `shifted[i, i]`，不能重新 exp 后再取 log，否则会丢失数值稳定性。

## 9 组 TODO 对照

| 编号 | 位置 | 内容 |
| --- | --- | --- |
| TODO-01 | `ImageEncoder.patchify` | 224×224 → 49×3072 |
| TODO-02 | `MultiHeadAttention.split_heads` | 特征轴拆成 12/8 个头 |
| TODO-03 | `MultiHeadAttention.__call__` | QKV、缩放点积、softmax、合并、输出投影 |
| TODO-04 | `TransformerBlock.__call__` | Pre-LN、两条残差、GELU MLP |
| TODO-05 | `ImageEncoder.embed` | patch 投影、CLS 拼接、位置编码 |
| TODO-06 | `ImageEncoder.__call__` | 12 层、CLS 池化、投影、L2 |
| TODO-07 | `TextEncoder.__call__` | 因果 12 层、EOT 池化、投影、L2 |
| TODO-08 | `CLIP.similarity` | 双向余弦矩阵 |
| TODO-09 | `CLIP.contrastive_loss` | 对称 InfoNCE |

## 说明

- `preprocess_image.py`、`preprocess_text.py`、权重加载、排序和测试脚本由课程提供；本次完成的是上述 9 组 TODO。
- `demo_data/reference.npz` 是教师用独立 FP32 实现生成的特征，只用于校验，不参与学生代码的计算。
- 10 个 demo 样例是课程挑选的“微调成功案例”，不代表整体准确率；项目本身不包含微调训练代码。
