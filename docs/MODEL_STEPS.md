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

`nn.Parameter` 不是一个神经网络层。它只是告诉 PyTorch：“这个张量是模型需要学习和保存的参数。”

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

`logits` 是每种候选字符的原始分数，并不是概率。训练时 `CrossEntropyLoss` 会完成所需的概率与损失计算；生成时 `softmax` 会把它转换成总和为 1 的概率。

## 5. 沿时间循环

模型使用 Python 的 `for` 循环逐个读取字符：

```text
第 0 个字符 + 全零记忆 → hidden_0 → logits_0
第 1 个字符 + hidden_0 → hidden_1 → logits_1
第 2 个字符 + hidden_1 → hidden_2 → logits_2
```

每一步的新隐藏状态都会传给下一步，这就是 RNN 能保存前文信息的原因。最后用 `torch.stack` 把每一步的 `[B,V]` 合并为 `[B,T,V]`。

## 6. PyTorch 还负责什么

项目仍然使用 PyTorch 完成以下通用工作：

- `Tensor`：保存并高效计算多维数字。
- `nn.Parameter`：登记需要学习的参数。
- `loss.backward()`：自动计算梯度。
- `Adam`：根据梯度更新参数。
- 模型保存、设备选择和随机抽样。

这样既能看清 RNN 的每一步前向运算，也不需要手写容易出错的微积分求导、显卡运算和参数更新器。
