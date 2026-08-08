"""完整展开前向传播、损失、反向传播和参数更新。"""

# math.sqrt 和 math.exp 分别用于梯度范数及困惑度计算。
import math
# dataclass 自动生成缓存对象的初始化方法，避免手写重复赋值。
from dataclasses import dataclass
# Path 作为模型保存路径的类型，兼容不同操作系统。
from pathlib import Path

# torch 在本项目中只承担张量和基础数学运算，不负责自动求导。
import torch

# ProjectConfig 集中提供学习率、轮数、文件路径等配置。
from .config import ProjectConfig
# 数据模块提供手写分批器、词表以及数据准备入口。
from .data import BatchLoader, Vocabulary, create_data_loader
# CharacterRNN 提供显式的单时间步前向公式和模型参数。
from .model import CharacterRNN


@dataclass
class ForwardCache:
    """保存反向传播会用到的每一步中间结果。"""

    token_ids: torch.Tensor  # 原始字符编号 [B,T]，用于计算字符向量表梯度。
    embeddings: torch.Tensor  # 查询后的字符向量 [B,T,E]。
    hidden_states: list[torch.Tensor]  # 从初始记忆到最后记忆，共 T+1 项。


def choose_device(force_cpu: bool) -> torch.device:
    """在允许的情况下选择显卡，否则使用 CPU。"""
    # 只有硬件支持 CUDA 且用户没有强制 CPU，才能使用显卡。
    can_use_cuda = torch.cuda.is_available() and not force_cpu
    # 条件表达式根据上面的布尔值在两个设备名称之间选择。
    return torch.device("cuda" if can_use_cuda else "cpu")


def forward_with_cache(
    model: CharacterRNN, token_ids: torch.Tensor
) -> tuple[torch.Tensor, ForwardCache]:
    """显式执行 RNN 前向传播，同时保留 BPTT 所需的中间值。"""
    # 元组拆包：把 [B,T] 的两个维度分别取出。
    batch_size, time_steps = token_ids.shape
    # 用编号作为行号查询参数表，把 [B,T] 变成 [B,T,E]。
    embeddings = model.look_up_embeddings(token_ids)
    # 在读第一个字符前，RNN 的记忆是 [B,H] 全零张量。
    hidden = model.create_initial_hidden(batch_size, token_ids.device)

    # hidden_states[0] 是读入任何字符前的全零记忆。
    hidden_states = [hidden]
    # 空列表稍后按时间顺序收集每一步的 [B,V] 分数。
    logits_at_each_step: list[torch.Tensor] = []
    # range(time_steps) 依次产生 0 到 T-1，显式展开时间维度。
    for time_index in range(time_steps):
        # 冒号表示保留全部批次和向量维，只选择当前时间位置。
        current_input = embeddings[:, time_index, :]
        # 单步公式同时产生字符分数和要传给下一步的新记忆。
        logits, hidden = model.forward_one_step(current_input, hidden)
        # append 保留本步分数，循环结束后才能重新拼成完整序列。
        logits_at_each_step.append(logits)
        # 保存本步记忆，反向传播会按相反顺序读取它。
        hidden_states.append(hidden)

    # stack 在第 1 维插入时间轴，把 T 个 [B,V] 合成 [B,T,V]。
    all_logits = torch.stack(logits_at_each_step, dim=1)
    # 把三个中间结果装进一个有名字的缓存对象。
    cache = ForwardCache(token_ids, embeddings, hidden_states)
    # 一个函数可以用元组同时返回预测结果和缓存。
    return all_logits, cache


def cross_entropy_loss_and_gradient(
    logits: torch.Tensor, targets: torch.Tensor
) -> tuple[float, torch.Tensor]:
    """手写 softmax 交叉熵，并直接求出损失对 logits 的梯度。"""
    # 从 [B,T,V] 中分别取出批次、时间步和候选字符数。
    batch_size, time_steps, vocab_size = logits.shape

    # 先减去每行最大值，避免 exp(很大的数) 发生数值溢出。
    row_maximum = logits.max(dim=-1, keepdim=True).values
    # 广播让每一行 V 个分数都减去该行的同一个最大值。
    shifted_logits = logits - row_maximum
    # softmax 分子：逐元素计算 e 的 shifted_logits 次方。
    exponentials = torch.exp(shifted_logits)
    # softmax 分母：每行指数之和；除法再通过广播作用到整行。
    probabilities = exponentials / exponentials.sum(dim=-1, keepdim=True)

    # 把 [B,T] 位置转换成一维行号，逐行取出正确字符的概率。
    # -1 让 PyTorch 自动推断 B*T，把三维概率表摊成二维。
    flat_probabilities = probabilities.reshape(-1, vocab_size)
    # 答案同样按相同顺序摊平，确保位置一一对应。
    flat_targets = targets.reshape(-1)
    # arange 创建 0..B*T-1，作为二维概率表的行号。
    row_indices = torch.arange(flat_targets.numel(), device=targets.device)
    # 两个索引张量配对，取得每一行“正确字符”所在列的概率。
    correct_probabilities = flat_probabilities[row_indices, flat_targets]
    # 逐项取负对数再求平均；item 把单值张量转换成 Python 浮点数。
    loss = -torch.log(correct_probabilities).mean().item()

    # softmax + 交叉熵的导数是 probability - one_hot(target)。
    # clone 创建独立副本，避免改坏后续可能仍需观察的 probabilities。
    gradient = flat_probabilities.clone()
    # 正确类别对应 one_hot 中的 1，所以在那些位置减 1。
    gradient[row_indices, flat_targets] -= 1.0
    # 损失使用 mean，因此梯度也必须除以位置总数 B*T。
    gradient /= flat_targets.numel()
    # 把二维梯度恢复成和 logits 相同的 [B,T,V] 再返回。
    return loss, gradient.reshape(batch_size, time_steps, vocab_size)


def backward_through_time(
    model: CharacterRNN,
    cache: ForwardCache,
    logits_gradient: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """按时间倒序手写链式法则，得到每个模型参数的梯度。"""
    # 反向传播同样需要知道 B 和 T，才能创建状态并倒序循环。
    batch_size, time_steps = cache.token_ids.shape
    # 字典推导式为每个参数创建同形状的全零梯度累加器。
    gradients = {
        name: torch.zeros_like(parameter)
        for name, parameter in model.named_parameters()
    }
    # 最后一步之后没有未来记忆，所以“未来传回的梯度”从全零开始。
    gradient_from_future = torch.zeros(
        batch_size, model.hidden_size, device=cache.token_ids.device
    )

    # 后面的隐藏状态依赖前面的隐藏状态，所以必须从最后一步向前算。
    for time_index in range(time_steps - 1, -1, -1):
        # +1 是因为 hidden_states[0] 专门保存循环开始前的初始记忆。
        current_hidden = cache.hidden_states[time_index + 1]
        # 不加 1 的位置正好是本步使用的旧记忆。
        previous_hidden = cache.hidden_states[time_index]
        # 取得本时间步的字符向量 [B,E]。
        current_input = cache.embeddings[:, time_index, :]
        # 取得损失对本时间步输出分数的梯度 [B,V]。
        current_logits_gradient = logits_gradient[:, time_index, :]

        # logits = hidden @ W_hy + b_y
        gradients["weight_hidden_to_output"] += (
            current_hidden.transpose(0, 1) @ current_logits_gradient
        )
        # 偏置被批次中的每个样本共用，所以沿批次维求和。
        gradients["bias_output"] += current_logits_gradient.sum(dim=0)
        # 隐藏状态既影响本步输出，也影响未来；两条链的梯度要相加。
        hidden_gradient = (
            current_logits_gradient @ model.weight_hidden_to_output.transpose(0, 1)
            + gradient_from_future
        )

        # hidden = tanh(value)，tanh 的导数为 1 - hidden²。
        before_tanh_gradient = hidden_gradient * (1.0 - current_hidden.square())

        # value = input @ W_xh + previous_hidden @ W_hh + b_h
        gradients["weight_input_to_hidden"] += (
            current_input.transpose(0, 1) @ before_tanh_gradient
        )
        gradients["weight_hidden_to_hidden"] += (
            previous_hidden.transpose(0, 1) @ before_tanh_gradient
        )
        # 隐藏偏置同样被所有样本共用，因此沿批次维累加。
        gradients["bias_hidden"] += before_tanh_gradient.sum(dim=0)

        # 链式法则继续传到本时间步查询到的字符向量。
        input_gradient = (
            before_tanh_gradient @ model.weight_input_to_hidden.transpose(0, 1)
        )
        # 找回本步每个样本使用的是字符向量表中的哪一行。
        token_ids_at_step = cache.token_ids[:, time_index]
        # index_add_ 把重复字符的梯度累加到同一行，而不是互相覆盖。
        gradients["embedding_table"].index_add_(
            0, token_ids_at_step, input_gradient
        )

        # 这一项继续传给前一个时间步，形成“沿时间反向传播”。
        gradient_from_future = (
            before_tanh_gradient @ model.weight_hidden_to_hidden.transpose(0, 1)
        )

    # 返回名字到梯度的映射，参数更新时用相同名字配对。
    return gradients


def clip_gradients(
    gradients: dict[str, torch.Tensor], maximum_norm: float
) -> float:
    """按全部梯度的总范数进行裁剪，并返回裁剪前的范数。"""
    # 生成器表达式依次计算每组梯度的平方和，再求全部参数的总和。
    squared_norm = sum(gradient.square().sum() for gradient in gradients.values())
    # 欧几里得范数是平方和开根号。
    total_norm = math.sqrt(squared_norm.item())
    # 只有超过上限才缩小；较小梯度保持原样。
    if total_norm > maximum_norm:
        # 比例小于 1；极小常数防止理论上的除零问题。
        scale = maximum_norm / (total_norm + 1e-12)
        # 所有参数梯度必须乘相同比例，才能保持原来的方向。
        for gradient in gradients.values():
            # 下划线结尾表示原地修改，字典中的张量会直接变小。
            gradient.mul_(scale)
    # 返回裁剪前数值，便于教学输出或训练诊断。
    return total_norm


def update_parameters(
    model: CharacterRNN,
    gradients: dict[str, torch.Tensor],
    learning_rate: float,
) -> None:
    """手写 SGD：新参数 = 旧参数 - 学习率 × 梯度。"""
    # no_grad 明确禁止自动求导：这里执行的是我们自己推导的更新公式。
    with torch.no_grad():
        # named_parameters 同时给出名字和张量，以名字找到对应梯度。
        for name, parameter in model.named_parameters():
            # -= 是原地赋值；这行就是 SGD 的全部参数更新逻辑。
            parameter -= learning_rate * gradients[name]


def train_one_epoch(
    model: CharacterRNN,
    loader: BatchLoader,
    device: torch.device,
    learning_rate: float,
    gradient_clip: float,
) -> float:
    """让模型学习一遍全部数据，每个批次都走完整手写训练链。"""
    # 从零开始累加本轮每个批次的损失。
    total_loss = 0.0
    # 分批器每次产出一对 [B,T] 的问题和答案。
    for inputs, targets in loader:
        # 模型和数据必须位于同一设备，矩阵运算才能执行。
        inputs = inputs.to(device)
        targets = targets.to(device)
        # 整个训练链使用手写梯度，不创建 PyTorch 自动求导图。
        with torch.no_grad():
            # 第一步：前向计算并保存反向传播所需中间值。
            logits, cache = forward_with_cache(model, inputs)
            # 第二步：算损失，以及损失对输出分数的起始梯度。
            loss, logits_gradient = cross_entropy_loss_and_gradient(logits, targets)
            # 第三步：沿计算图和时间轴反向应用链式法则。
            gradients = backward_through_time(model, cache, logits_gradient)
            # 第四步：防止普通 RNN 的梯度爆炸。
            clip_gradients(gradients, gradient_clip)
            # 第五步：用手写 SGD 改变每个参数。
            update_parameters(model, gradients, learning_rate)
        # 把 Python 浮点损失加入本轮统计。
        total_loss += loss
    # 除以批次数，得到这一轮易于比较的平均损失。
    return total_loss / len(loader)


def save_model(
    model: CharacterRNN, vocabulary: Vocabulary, path: Path
) -> None:
    """保存模型参数、尺寸和词表，供生成阶段完整恢复。"""
    # 创建 artifacts 等父目录；已存在时不报错。
    path.parent.mkdir(parents=True, exist_ok=True)
    # 普通字典把恢复模型所需的四类信息放进同一个存档。
    checkpoint = {
        "model_state": model.state_dict(),
        "vocabulary": vocabulary.to_dict(),
        "embedding_size": model.embedding_size,
        "hidden_size": model.hidden_size,
    }
    # 把字典序列化到磁盘；这里不参与模型学习逻辑。
    torch.save(checkpoint, path)


def run_training(config: ProjectConfig) -> None:
    """按数据、模型、手写训练循环、保存结果的顺序运行。"""
    # 固定随机数，使参数初始化、数据打乱和生成更容易复现。
    torch.manual_seed(config.random_seed)
    # 根据配置选择实际计算设备。
    device = choose_device(config.force_cpu)
    # 一次完成读文本、建词表、切样本和创建手写分批器。
    loader, vocabulary = create_data_loader(
        config.corpus_path, config.sequence_length, config.batch_size
    )
    # 创建随机初始化的 RNN，再把全部参数移动到目标设备。
    model = CharacterRNN(
        len(vocabulary), config.embedding_size, config.hidden_size
    ).to(device)

    # 先显示本次训练的基本规模，便于判断配置是否符合预期。
    print(f"设备：{device} | 词表大小：{len(vocabulary)} | 每轮批次数：{len(loader)}")
    # epoch 从 1 开始更符合人的阅读习惯，结束值要写 config.epochs + 1。
    for epoch in range(1, config.epochs + 1):
        # 每轮完整遍历一次全部训练批次。
        loss = train_one_epoch(
            model,
            loader,
            device,
            config.learning_rate,
            config.gradient_clip,
        )
        # 困惑度是 e 的损失次方；限制到 20 防止显示时溢出。
        perplexity = math.exp(min(loss, 20))
        # 格式化字符串控制轮数、损失和困惑度的小数位。
        print(
            f"第 {epoch:02d}/{config.epochs:02d} 轮 | "
            f"损失：{loss:.4f} | 困惑度：{perplexity:.2f}"
        )

    # 所有轮次完成后才保存最终参数和配套词表。
    save_model(model, vocabulary, config.model_path)
    # 明确告诉用户产物位置。
    print(f"训练完成，模型已保存到：{config.model_path}")
