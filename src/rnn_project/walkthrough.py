"""用一个迷你批次逐行走过项目正式采用的手写训练链。"""

import torch

from .config import ProjectConfig
from .data import CharacterSequenceDataset, Vocabulary, load_corpus
from .model import CharacterRNN
from .training import (
    backward_through_time,
    clip_gradients,
    cross_entropy_loss_and_gradient,
    forward_with_cache,
    update_parameters,
)


def shape(tensor: torch.Tensor) -> str:
    return "[" + ", ".join(str(size) for size in tensor.shape) + "]"


def run_walkthrough(config: ProjectConfig) -> None:
    """只更新一次参数，并显示正式训练代码中的每个阶段。"""
    torch.manual_seed(config.random_seed)
    print("\n=== 字符级 RNN：一条样本的完整旅行 ===")
    print("这里调用的每个函数，也是 train.py 正式训练时调用的函数。\n")

    text = load_corpus(config.corpus_path)
    vocabulary = Vocabulary(list(text))
    token_ids = vocabulary.encode(text)
    print("1. 文本 -> 词表 -> 字符编号（data.py）")
    print(f"   原文开头：{text[:30]!r}")
    print(f"   不同字符数：{len(vocabulary)}")
    print(f"   前 12 个编号：{token_ids[:12]}\n")

    sequence_length = min(6, len(token_ids) - 1)
    dataset = CharacterSequenceDataset(token_ids, sequence_length)
    inputs, targets = dataset[0]
    inputs, targets = inputs.unsqueeze(0), targets.unsqueeze(0)
    print("2. 字符编号 -> 输入和答案（data.py）")
    print(f"   输入：{vocabulary.decode(inputs[0].tolist())}")
    print(f"   答案：{vocabulary.decode(targets[0].tolist())}")
    print(f"   形状：{shape(inputs)}，答案比输入向右移动一位。\n")

    model = CharacterRNN(len(vocabulary), embedding_size=8, hidden_size=12)
    print("3. 字符向量 -> RNN 记忆 -> 预测分数（model.py/training.py）")
    with torch.no_grad():
        logits, cache = forward_with_cache(model, inputs)
    print(f"   字符向量：{shape(cache.embeddings)} = [B,T,E]")
    for time_index, hidden in enumerate(cache.hidden_states[1:]):
        predicted_id = int(logits[0, time_index].argmax().item())
        current = vocabulary.decode([int(inputs[0, time_index])])
        predicted = vocabulary.decode([predicted_id])
        print(f"   t={time_index}: 读 {current!r} -> 记忆 {shape(hidden)} -> 猜 {predicted!r}")
    print(f"   全部预测分数：{shape(logits)} = [B,T,V]\n")

    print("4. 手写 softmax 与交叉熵（training.py）")
    with torch.no_grad():
        loss, logits_gradient = cross_entropy_loss_and_gradient(logits, targets)
    print(f"   损失：{loss:.4f}")
    print(f"   损失对预测分数的梯度：{shape(logits_gradient)}\n")

    print("5. 手写沿时间反向传播 BPTT（training.py）")
    with torch.no_grad():
        gradients = backward_through_time(model, cache, logits_gradient)
    print(f"   共算出 {len(gradients)} 组参数梯度。")
    print(
        "   hidden->hidden 梯度范数："
        f"{gradients['weight_hidden_to_hidden'].norm().item():.6f}\n"
    )

    print("6. 手写梯度裁剪与 SGD 更新（training.py）")
    before = model.weight_hidden_to_hidden.detach().clone()
    with torch.no_grad():
        total_norm = clip_gradients(gradients, config.gradient_clip)
        update_parameters(model, gradients, config.learning_rate)
    change = (model.weight_hidden_to_hidden.detach() - before).abs().mean().item()
    print(f"   裁剪前全部梯度范数：{total_norm:.6f}")
    print(f"   参数平均变化量：{change:.8f}")
    print("\n完整链路结束。正式训练只是对更多批次重复以上 6 步。")
