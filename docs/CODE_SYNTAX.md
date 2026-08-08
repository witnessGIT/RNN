# 项目重点 Python / PyTorch 语法

这份文档不脱离项目讲抽象语法。每一节都对应当前代码中的真实语句；建议先运行 `python learn.py`，再对照行号阅读。

## 1. 类型标注与返回多个结果

```python
def forward_with_cache(
    model: CharacterRNN, token_ids: torch.Tensor
) -> tuple[torch.Tensor, ForwardCache]:
```

- `model: CharacterRNN` 表示调用者应该传入 `CharacterRNN` 对象。
- `-> tuple[...]` 表示函数返回一个元组，其中包含预测张量和缓存对象。
- 类型标注主要帮助阅读器、编辑器和检查工具理解代码，不会自动改变计算。

```python
logits, cache = forward_with_cache(model, inputs)
```

这是“元组拆包”：函数返回两个对象，左边两个名字按位置分别接收它们。

## 2. 张量形状拆包

```python
batch_size, time_steps, vocab_size = logits.shape
```

若 `logits.shape` 是 `[32, 6, 225]`，三个变量就依次得到 `32`、`6`、`225`。本项目统一使用：

```text
B = batch size，批次中的样本数
T = time steps，每条样本的字符数
E = embedding size，字符向量维度
H = hidden size，隐藏状态维度
V = vocabulary size，候选字符数
```

## 3. 切片中的冒号

```python
current_input = embeddings[:, time_index, :]
```

`embeddings` 的形状是 `[B,T,E]`：

- 第一个 `:` 表示保留所有批次。
- `time_index` 表示只取当前时间步。
- 最后一个 `:` 表示保留字符向量的全部维度。
- 最终形状因此变成 `[B,E]`。

```python
prompt_tensor[:, :-1]
```

`:-1` 表示从开头取到最后一个元素之前，不包含最后一个元素。

## 4. 矩阵乘法 `@`

```python
input_information = current_input @ model.weight_input_to_hidden
```

`@` 是矩阵乘法，不是逐元素相乘：

```text
[B,E] @ [E,H] -> [B,H]
```

中间两个 `E` 必须相同，结果保留外侧的 `B` 和 `H`。

## 5. 转置

```python
current_hidden.transpose(0, 1) @ current_logits_gradient
```

`current_hidden` 原形状是 `[B,H]`，`transpose(0, 1)` 交换第 0、1 维后得到 `[H,B]`：

```text
[H,B] @ [B,V] -> [H,V]
```

结果形状正好与 `weight_hidden_to_output` 相同，所以它能作为该权重的梯度。

## 6. 广播

```python
shifted_logits = logits - row_maximum
```

`logits` 是 `[B,T,V]`，`row_maximum` 是 `[B,T,1]`。最后一维的 `1` 会自动扩展到 `V`，使每组候选字符分数减去同一个最大值。这个自动扩展规则叫广播。

`keepdim=True` 的作用就是保留这个长度为 `1` 的维度，方便后续广播。

## 7. `reshape(-1, vocab_size)`

```python
flat_probabilities = probabilities.reshape(-1, vocab_size)
```

`-1` 表示“这一维请根据元素总数自动推断”。`[B,T,V]` 会变成 `[B*T,V]`，每个字符位置占一行。

## 8. 高级索引

```python
correct_probabilities = flat_probabilities[row_indices, flat_targets]
```

两个一维索引会成对使用。第 `i` 次取：

```python
flat_probabilities[row_indices[i], flat_targets[i]]
```

因此它可以一次取出每个位置正确字符对应的概率。

## 9. 列表与字典推导式

```python
gradients = {
    name: torch.zeros_like(parameter)
    for name, parameter in model.named_parameters()
}
```

它等价于先创建空字典，再循环每个参数，并按参数名字保存同形状的全零张量。这里的全零张量用于累加梯度。

## 10. 倒序循环

```python
for time_index in range(time_steps - 1, -1, -1):
```

`range(开始, 停止, 步长)` 不包含“停止”值。假设 `time_steps=3`，它依次产生 `2, 1, 0`。BPTT 必须倒序，是因为后一个隐藏状态依赖前一个隐藏状态。

## 11. 原地运算和下划线

```python
gradient.mul_(scale)
parameter -= learning_rate * gradients[name]
```

- `mul_` 末尾的下划线是 PyTorch 约定，表示直接修改原张量。
- `-=` 也是原地赋值，把右侧结果写回 `parameter`。
- 参数只有被真正写回，模型才算完成了一次学习。

## 12. `with torch.no_grad()`

```python
with torch.no_grad():
    gradients = backward_through_time(model, cache, logits_gradient)
```

`with` 会在缩进代码运行期间启用一个临时环境。这里明确关闭 PyTorch 自动求导，证明项目使用的是 `training.py` 中手写的链式法则，而不是 `loss.backward()`。

## 13. `detach()`、`clone()` 与 `item()`

```python
before = parameter.detach().clone()
```

- `detach()` 表示这个观察副本不参与自动求导。
- `clone()` 复制真实数据；如果不复制，更新前后的变量可能仍指向同一块数据。

```python
loss = tensor.item()
```

`item()` 把只有一个数的张量转换成普通 Python 数字，便于打印和累计。

## 14. 装饰器 `@dataclass` 和 `@torch.no_grad()`

- `@dataclass` 放在类上方，为只保存数据的类自动生成初始化等常用方法。
- `@torch.no_grad()` 放在生成函数上方，表示整个函数都不建立自动求导图，因为生成阶段只预测、不学习。

## 15. 推荐逐行阅读顺序

1. `data.py`：文字如何变成样本和批次。
2. `model.py`：一个字符如何更新记忆并产生分数。
3. `training.py:forward_with_cache`：多个时间步如何连接。
4. `training.py:cross_entropy_loss_and_gradient`：预测如何变成误差。
5. `training.py:backward_through_time`：误差如何变成每个参数的梯度。
6. `training.py:clip_gradients` 和 `update_parameters`：梯度如何真正改变模型。
7. `generation.py`：训练后的模型如何循环生成字符。
