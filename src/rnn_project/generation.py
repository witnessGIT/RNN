"""加载训练结果，并逐字符生成新的文本。"""

# 导入 PyTorch，用于创建张量、读取存档和按概率抽样。
import torch

# 导入配置类，取得模型路径和文字生成参数。
from .config import ProjectConfig
# 导入词表，在文字与字符编号之间转换。
from .data import Vocabulary
# 导入模型类，用保存的参数重建相同网络。
from .model import CharacterRNN
# 复用训练模块的设备选择规则，保证训练和生成行为一致。
from .training import choose_device


def load_model(path, device: torch.device) -> tuple[CharacterRNN, Vocabulary]:
    """从存档恢复词表、模型结构和已经学到的参数。"""
    # 先检查文件是否存在，避免让用户面对难懂的底层读取错误。
    if not path.exists():
        raise FileNotFoundError("没有找到模型，请先运行 python train.py。")
    # 在指定设备读取存档；weights_only=True 限制读取安全的权重数据类型。
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    # 从存档恢复训练时使用的字符及其编号顺序。
    vocabulary = Vocabulary.from_dict(checkpoint["vocabulary"])
    # 使用存档中的尺寸创建与训练时结构完全相同的空模型。
    model = CharacterRNN(
        len(vocabulary), checkpoint["embedding_size"], checkpoint["hidden_size"]
    ).to(device)
    # 把训练得到的参数放入刚刚创建的模型结构。
    model.load_state_dict(checkpoint["model_state"])
    # 同时返回模型和词表，因为文字生成需要二者配合。
    return model, vocabulary


@torch.no_grad()
def generate_text(
    model: CharacterRNN,
    vocabulary: Vocabulary,
    prompt: str,
    length: int,
    temperature: float,
    device: torch.device,
) -> str:
    """先阅读开头，再根据概率重复抽取并追加下一个字符。"""
    if not prompt:
        raise ValueError("开头文字不能为空。")
    if length < 0:
        raise ValueError("生成长度不能小于 0。")
    if temperature <= 0:
        raise ValueError("温度必须大于 0。")

    prompt_ids = vocabulary.encode(prompt)
    # 增加批次维度后，输入形状由 [时间] 变成模型要求的 [1, 时间]。
    prompt_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    # 先读最后一字之前的内容，因为最后一字会在生成循环中作为首次输入。
    if len(prompt_ids) > 1:
        _, hidden = model.forward(prompt_tensor[:, :-1])
    else:
        # 单字开头没有更早的上下文，所以让 RNN 自动创建全零隐藏状态。
        hidden = None
    current_id = prompt_ids[-1]
    generated_ids: list[int] = []

    for _ in range(length):
        current = torch.tensor([[current_id]], dtype=torch.long, device=device)
        logits, hidden = model.forward(current, hidden)
        # 先取唯一批次、最后时间步的 V 个分数，再用温度调节随机程度。
        scaled_logits = logits[0, -1] / temperature
        # 减去最大分数，防止下一行 exp 发生数值溢出。
        shifted_logits = scaled_logits - scaled_logits.max()
        # softmax 分子是每个平移后分数的指数。
        exponentials = torch.exp(shifted_logits)
        # 每个指数除以全部指数之和，得到总和为 1 的概率。
        probabilities = exponentials / exponentials.sum()
        # 手写按概率抽样：随机数落入哪一段累计概率，就选哪个字符。
        random_number = torch.rand((), device=device)
        cumulative_probabilities = torch.cumsum(probabilities, dim=0)
        current_id = int((cumulative_probabilities < random_number).sum().item())
        generated_ids.append(current_id)

    return prompt + vocabulary.decode(generated_ids)


def run_generation(config: ProjectConfig) -> None:
    """完成选择设备、加载模型、生成文本和显示结果四个步骤。"""
    # 固定随机种子，使相同模型和参数更容易生成相同结果。
    torch.manual_seed(config.random_seed)
    # 根据配置和显卡可用状态选择实际计算设备。
    device = choose_device(config.force_cpu)
    # 从配置指定的位置恢复模型和配套词表。
    model, vocabulary = load_model(config.model_path, device)
    # 把配置中的开头、长度和温度交给核心生成函数。
    result = generate_text(
        model,
        vocabulary,
        config.prompt,
        config.generate_length,
        config.temperature,
        device,
    )
    # 把最终文字输出到终端，方便用户直接阅读或复制。
    print(result)
