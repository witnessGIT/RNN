"""组织模型训练和存档流程。"""

# math 提供指数函数，用于把平均损失换算成困惑度。
import math

# torch 提供设备选择、优化器、随机种子和模型保存能力。
import torch
# nn 包含交叉熵损失和梯度裁剪等神经网络工具。
from torch import nn
# DataLoader 类型标注说明 loader 是一个自动提供训练批次的对象。
from torch.utils.data import DataLoader

# 从配置模块导入项目所有可调参数。
from .config import ProjectConfig
# 从数据模块导入词表类型和创建数据批次的函数。
from .data import Vocabulary, create_data_loader
# 从模型模块导入本项目要训练的字符级 RNN。
from .model import CharacterRNN


def choose_device(force_cpu: bool) -> torch.device:
    """在允许的情况下选择显卡，否则稳定地使用 CPU。"""
    can_use_cuda = torch.cuda.is_available() and not force_cpu
    return torch.device("cuda" if can_use_cuda else "cpu")


def train_one_epoch(
    model: CharacterRNN,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_function: nn.Module,
    device: torch.device,
    gradient_clip: float,
) -> float:
    """让模型完整学习一遍训练数据，并返回这一轮的平均损失。"""
    # 训练模式会启用网络中专门用于训练的行为。
    model.train()
    total_loss = 0.0

    # DataLoader 每次提供一批输入及其对应的正确答案。
    for inputs, targets in loader:
        # 数据和模型必须位于同一设备上才能计算。
        inputs = inputs.to(device)
        targets = targets.to(device)
        # 清除上一批遗留的梯度，避免无意中累加。
        optimizer.zero_grad()
        # 前向传播得到每个位置对所有字符的预测分数。
        logits, _ = model(inputs)
        # CrossEntropyLoss 需要把字符类别放在第二维，所以先交换维度。
        loss = loss_function(logits.transpose(1, 2), targets)
        # 反向传播自动计算每个参数应该如何调整。
        loss.backward()
        # 裁剪过大的梯度，让普通 RNN 的训练更加稳定。
        nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
        # Adam 根据刚才算出的梯度更新模型参数。
        optimizer.step()
        # item() 把单个张量数值转换成便于统计的 Python 浮点数。
        total_loss += loss.item()

    # 用总损失除以批次数，得到更容易比较的平均值。
    return total_loss / len(loader)


def save_model(model: CharacterRNN, vocabulary: Vocabulary, path) -> None:
    """同时保存模型参数、模型尺寸和词表，保证之后可以完整恢复。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "model_state": model.state_dict(),
        "vocabulary": vocabulary.to_dict(),
        "embedding_size": model.embedding_size,
        "hidden_size": model.hidden_size,
    }
    torch.save(checkpoint, path)


def run_training(config: ProjectConfig) -> None:
    """按准备数据、创建模型、循环训练、保存结果四步完成训练。"""
    torch.manual_seed(config.random_seed)
    device = choose_device(config.force_cpu)
    loader, vocabulary = create_data_loader(
        config.corpus_path, config.sequence_length, config.batch_size
    )
    model = CharacterRNN(
        len(vocabulary), config.embedding_size, config.hidden_size
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    loss_function = nn.CrossEntropyLoss()

    print(f"设备：{device} | 词表大小：{len(vocabulary)} | 每轮批次数：{len(loader)}")
    for epoch in range(1, config.epochs + 1):
        loss = train_one_epoch(
            model, loader, optimizer, loss_function, device, config.gradient_clip
        )
        # 困惑度越接近 1 越好；限制指数输入可以避免显示时数值溢出。
        perplexity = math.exp(min(loss, 20))
        print(
            f"第 {epoch:02d}/{config.epochs:02d} 轮 | "
            f"损失：{loss:.4f} | 困惑度：{perplexity:.2f}"
        )

    save_model(model, vocabulary, config.model_path)
    print(f"训练完成，模型已保存到：{config.model_path}")
