"""集中保存项目配置，让初学者只修改一个地方。"""

# dataclass 可以自动生成配置对象的初始化方法，减少重复代码。
from dataclasses import dataclass
# Path 用统一写法处理 Windows、Linux 和 macOS 文件路径。
from pathlib import Path


# 当前文件位于“项目根目录/src/rnn_project”中，因此向上两级就是项目根目录。
PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class ProjectConfig:
    """把所有可调参数放在一个对象中，避免散落在不同文件。"""

    # 指定训练语料的位置；Path 比普通字符串更适合处理文件路径。
    corpus_path: Path = PROJECT_ROOT / "data" / "corpus.txt"
    # 指定训练完成后模型参数的保存位置。
    model_path: Path = PROJECT_ROOT / "artifacts" / "char_rnn.pt"
    # 每个训练样本连续读取 32 个字符。
    sequence_length: int = 32
    # 每次把 32 个样本一起交给模型，通常比逐个训练更高效。
    batch_size: int = 32
    # Embedding 会把每个字符编号转换成 64 维向量。
    embedding_size: int = 64
    # RNN 用 128 个数字保存已经读过的上下文信息。
    hidden_size: int = 128
    # 完整阅读全部训练数据 30 次。
    epochs: int = 30
    # 学习率控制手写 SGD 每次更新参数的幅度。
    learning_rate: float = 0.01
    # 梯度裁剪可以减轻普通 RNN 常见的梯度爆炸问题。
    gradient_clip: float = 5.0
    # 固定随机种子，使多次运行更容易得到相近结果。
    random_seed: int = 42
    # 默认优先使用显卡；改成 True 可以强制使用 CPU。
    force_cpu: bool = False
    # 生成文字时先把这段文字交给模型作为开头。
    prompt: str = "学习"
    # 模型会在开头后面继续生成 120 个字符。
    generate_length: int = 120
    # 温度越低结果越保守，越高结果越随机，并且必须大于零。
    temperature: float = 0.8
