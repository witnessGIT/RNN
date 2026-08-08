# RNN 模型逐步运算

模型代码位于 `src/rnn_project/model.py`。它没有使用 `nn.Embedding`、`nn.RNN` 和 `nn.Linear`，而是把这三层的核心前向过程拆成可以单独阅读的方法。

## 1. 五组可以学习的参数

假设词表大小为 `V`，字符向量维度为 `E`，隐藏维度为 `H`。

```text
embedding_table          [V, E]  每个字符对应一行向量
weight_input_to_hidden   [E, H]  当前字符到新记忆的权重
weight_hidden_to_hidden  [H, H]  旧记忆到新记忆的权重
weight_hidden_to_output  [H, V]  新记忆到字符分数的权重
bias_hidden              [H]     新记忆的偏置
bias_output              [V]     字符分数的偏置
```

这些参数都是普通 `torch.Tensor`。`model.py` 的 `named_parameters()` 显式列出训练需要更新的六个张量，不依赖 `nn.Module` 自动发现。

## 2. 查询字符向量

字符编号直接作为行号查询字符向量表：

```python
embedded_sequence = embedding_table[token_ids]
```

如果输入编号形状是 `[B,T]`，查询结果就是 `[B,T,E]`。这个操作等价于 `nn.Embedding` 最核心的前向行为，但现在可以直接看到向量表。

## 3. 计算一个时间步的新记忆

先计算当前字符带来的信息：

```text
input_information = current_input @ weight_input_to_hidden
[B,E] @ [E,H] → [B,H]
```

再计算旧记忆带来的信息：

```text
memory_information = previous_hidden @ weight_hidden_to_hidden
[B,H] @ [H,H] → [B,H]
```

把两部分和偏置相加，再经过 `tanh`：

```text
current_hidden = tanh(input_information + memory_information + bias_hidden)
```

这就是普通 Elman RNN 的核心公式。`tanh` 把数值限制在 `-1` 到 `1` 之间，并引入非线性。

## 4. 计算候选字符分数

```text
logits = current_hidden @ weight_hidden_to_output + bias_output
[B,H] @ [H,V] → [B,V]
```

`logits` 是每种候选字符的原始分数，并不是概率。`training.py` 中的 `cross_entropy_loss_and_gradient` 显式用 `exp`、求和、除法和 `log` 计算 softmax 交叉熵；生成阶段也显式把分数转换成概率。

## 5. 沿时间循环

模型使用 Python 的 `for` 循环逐个读取字符：

```text
第 0 个字符 + 全零记忆 → hidden_0 → logits_0
第 1 个字符 + hidden_0 → hidden_1 → logits_1
第 2 个字符 + hidden_1 → hidden_2 → logits_2
```

每一步的新隐藏状态都会传给下一步，这就是 RNN 能保存前文信息的原因。最后用 `torch.stack` 把每一步的 `[B,V]` 合并为 `[B,T,V]`。

## 6. 反向传播也在项目中展开

`training.py` 的 `backward_through_time` 从最后一个时间步向前循环。每一步依次计算输出层梯度、`tanh` 梯度、输入权重梯度、循环权重梯度和字符向量梯度，并把隐藏状态梯度继续传给前一时间步。

项目只让 PyTorch 完成以下基础数值工作：

- `Tensor`：保存并高效计算多维数字。
- 矩阵乘法、加减乘除、`exp`、`log` 和 `tanh`。
- 模型文件的底层序列化，以及张量的 CPU/GPU 搬运。

参数枚举、模型状态字典、设备迁移和存档恢复对应的项目级逻辑，也分别写在 `CharacterRNN.named_parameters`、`state_dict`、`to` 和 `load_state_dict` 中。

分批、损失、梯度、裁剪、SGD 更新和按概率抽样都由项目代码显式实现。
