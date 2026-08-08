# 面向初学者的字符级 RNN

这是一个使用 PyTorch 张量和自动求导完成的中文字符级 RNN 项目。它会阅读一段文本，学习“当前字符之后通常出现什么字符”，然后根据给定开头继续生成文字。

## 0. 第一次打开项目：只做这一件事

安装完成后先运行：

```powershell
python learn.py
```

它不会进行耗时的完整训练，而是拿一条很短的真实样本，只更新一次参数，并在终端依次展示：

```text
文本
  -> 字符编号
  -> 输入与向右错一位的答案
  -> 字符向量（Embedding）
  -> RNN 逐字更新隐藏状态
  -> 下一个字符的预测分数
  -> 交叉熵损失
  -> 反向传播得到梯度
  -> 手写 SGD 更新参数
```

运行时看到的形状、损失和参数变化都来自正式训练调用的同一组函数，不是另外编写的示意结果。项目没有使用 `DataLoader`、`CrossEntropyLoss`、`loss.backward()`、PyTorch 优化器和 `multinomial` 隐藏关键逻辑；分批、损失、BPTT、梯度裁剪、SGD 更新和概率抽样都能在项目代码中逐行找到。

遇到切片、`@` 矩阵乘法、广播、倒序循环或原地更新等语法时，对照 [`docs/CODE_SYNTAX.md`](docs/CODE_SYNTAX.md)。文档使用的都是本项目真实语句，并解释了形状为什么这样变化。

项目优先保证三件事：代码结构符合标准 Python 项目习惯；主流程按学习顺序拆分；关键语句都带有中文解释。模型不继承 `nn.Module`，也不使用 `nn.Embedding`、`nn.RNN` 和 `nn.Linear`；训练不使用封装好的损失函数、自动求导和优化器。参数枚举、设备迁移、保存恢复、字符查询、时间循环、交叉熵、BPTT 和参数更新均显式写出。

## 1. 项目结构

```text
rnn_from_scratch/
├── data/
│   └── corpus.txt                 # UTF-8 中文训练语料
├── src/rnn_project/
│   ├── config.py                  # 所有可调整参数
│   ├── data.py                    # 读取、编码、切分和分批
│   ├── model.py                   # 逐步展开的 RNN 模型运算
│   ├── training.py                # 训练与保存模型
│   ├── generation.py              # 加载模型与生成文字
│   └── cli.py                     # 标准命令行入口
├── tests/                         # 按模块组织的自动测试
├── train.py                       # 适合新手的训练入口
├── learn.py                       # 用一个批次讲清完整逻辑链
├── generate.py                    # 适合新手的生成入口
├── pyproject.toml                 # 项目元数据、依赖和安装规则
└── requirements.txt               # 兼容常见安装命令
```

`src/` 布局可以防止 Python 意外导入项目根目录中的同名文件，是可安装 Python 项目的常见结构。业务代码、测试、数据和运行产物也分别放在不同目录中。

## 2. 安装项目

以下命令适用于 Windows PowerShell。

```powershell
cd E:\rnn_from_scratch
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e .
```

`venv` 会创建项目独立的 Python 环境，避免不同项目的依赖互相影响。`-e` 表示以可编辑方式安装，因此修改 `src/rnn_project` 中的代码后无需重复安装。

## 3. 先运行测试

```powershell
python -m unittest discover -s tests -v
```

测试会依次检查字符编码、训练样本错位关系、模型张量形状、参数更新和文字生成。看到所有项目显示 `ok`，说明环境和各模块能够正常配合。

## 4. 训练模型

```powershell
python train.py
```

也可以使用安装后提供的标准命令：

```powershell
rnn-demo train
```

训练流程严格按以下顺序运行：

1. `load_corpus` 使用 UTF-8 读取 `data/corpus.txt`。
2. `Vocabulary` 为每个不同字符分配一个整数编号。
3. `CharacterSequenceDataset` 把长文本切成输入和答案。
4. `BatchLoader` 用项目内的循环把多个样本组成批次。
5. `CharacterRNN` 根据输入预测每个位置的下一个字符。
6. `cross_entropy_loss_and_gradient` 手写 softmax、损失及其梯度。
7. `backward_through_time` 手写链式法则，`update_parameters` 用 SGD 更新参数。
8. 训练结果保存到 `artifacts/char_rnn.pt`。

## 5. 理解一个训练样本

假设原文是“学习是一场探索”，序列长度是 4。

```text
输入：学 习 是 一
答案：习 是 一 场
```

答案比输入向右移动一位。模型读到“学”时尝试预测“习”，读到“习”时尝试预测“是”。一次预测整段序列可以充分利用 PyTorch 的批量计算能力。

张量中字母的含义如下：

```text
B = batch size，批次中有多少个样本
T = time steps，每个样本有多少个连续字符
E = embedding size，每个字符向量有多少个数字
H = hidden size，RNN 用多少个数字记录上下文
V = vocabulary size，语料中有多少种不同字符
```

数据经过模型时，形状按照下面的顺序变化：

```text
字符编号 [B, T]
    ↓ 按编号查询字符向量表
字符向量 [B, T, E]
    ↓ 逐时间步计算 tanh(input @ W_xh + hidden @ W_hh + bias)
隐藏状态 [B, T, H]
    ↓ hidden @ W_hy + output_bias
预测分数 [B, T, V]
```

## 6. 生成文字

训练完成后运行：

```powershell
python generate.py
```

或者运行：

```powershell
rnn-demo generate
```

生成阶段先让模型阅读开头“学习”，然后根据预测概率抽取下一个字符。新字符会再次成为输入，这个过程一直重复到达到指定长度。

## 7. 修改参数

所有常用参数都在 `src/rnn_project/config.py` 的 `ProjectConfig` 中。初学时建议只尝试以下参数：

- `epochs`：训练轮数越多，耗时越长，模型通常学得更充分。
- `prompt`：生成文字使用的开头；字符必须在训练语料中出现过。
- `generate_length`：开头之后继续生成多少个字符。
- `temperature`：数值越低越保守，越高越随机，并且必须大于 0。
- `force_cpu`：设为 `True` 后始终使用 CPU。

自带语料很小，只用于展示完整流程，因此不代表真实文本生成质量。可以用更长的 UTF-8 文本替换 `data/corpus.txt`，但要相应增加训练时间。

## 8. 推荐阅读顺序

第一次阅读时依次打开 `config.py`、`data.py`、`model.py`、`training.py`、`generation.py`。先理解每个模块的输入和输出，再跟随中文注释阅读函数内部，不需要一开始就研究 PyTorch 的底层矩阵实现。

遇到英文单词时可以查看 [`docs/PYTHON_WORDS.md`](docs/PYTHON_WORDS.md)。文档分别解释了 Python 语法、项目结构、数据处理、PyTorch、RNN 和张量形状中的常用单词。

阅读模型时请同时打开 [`docs/MODEL_STEPS.md`](docs/MODEL_STEPS.md)。该文档按照参数、字符向量查询、单步隐藏状态、输出分数和时间循环的顺序解释每个公式与张量形状。
