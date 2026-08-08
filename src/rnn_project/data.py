"""完成“读取文本 → 建立词表 → 制作训练批次”的数据准备工作。"""

# 导入 Path，以跨平台方式读取文件路径。
from pathlib import Path

# 导入 PyTorch，用它把字符编号转换成张量。
import torch


class Vocabulary:
    """负责在可读字符和模型使用的整数编号之间互相转换。"""

    def __init__(self, characters: list[str]) -> None:
        # 去重并排序可以让相同语料每次生成一致的字符编号。
        self.characters = sorted(set(characters))
        # 空词表无法训练，所以尽早给出容易理解的错误。
        if not self.characters:
            raise ValueError("词表不能为空，请检查训练语料。")
        # 这个字典用于把字符编码成整数，例如“学”可能变成 15。
        self.char_to_id = {char: index for index, char in enumerate(self.characters)}

    def __len__(self) -> int:
        """返回词表包含的不同字符数量。"""
        return len(self.characters)

    def encode(self, text: str) -> list[int]:
        """把字符串转换成模型可以接收的整数列表。"""
        try:
            return [self.char_to_id[char] for char in text]
        except KeyError as error:
            raise ValueError(f"字符 {error.args[0]!r} 不在训练词表中。") from error

    def decode(self, token_ids: list[int]) -> str:
        """把模型生成的整数编号重新转换成可读文字。"""
        return "".join(self.characters[int(token_id)] for token_id in token_ids)

    def to_dict(self) -> dict[str, list[str]]:
        """返回可以安全写入模型存档的普通字典。"""
        return {"characters": self.characters}

    @classmethod
    def from_dict(cls, state: dict[str, list[str]]) -> "Vocabulary":
        """从模型存档中的字典恢复词表。"""
        return cls(state["characters"])


class CharacterSequenceDataset:
    """把一长串字符编号切成“输入”和“正确答案”组成的样本。"""

    def __init__(self, token_ids: list[int], sequence_length: int) -> None:
        # 序列至少包含一个字符，否则样本没有意义。
        if sequence_length < 1:
            raise ValueError("序列长度必须大于 0。")
        # 数据必须比输入多一个字符，才能提供下一个字符作为答案。
        if len(token_ids) <= sequence_length:
            raise ValueError("语料长度必须大于序列长度。")
        # long 是 PyTorch 中字符编号应使用的整数类型。
        self.tokens = torch.tensor(token_ids, dtype=torch.long)
        self.sequence_length = sequence_length

    def __len__(self) -> int:
        """返回语料一共可以切出多少个训练样本。"""
        return len(self.tokens) - self.sequence_length

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        """取得一个样本；答案始终比输入向右移动一个字符。"""
        inputs = self.tokens[index : index + self.sequence_length]
        targets = self.tokens[index + 1 : index + self.sequence_length + 1]
        return inputs, targets


def load_corpus(path: Path) -> str:
    """使用统一的 UTF-8 编码读取训练文本。"""
    text = path.read_text(encoding="utf-8")
    if not text.strip():
        raise ValueError(f"训练语料是空的：{path}")
    return text


def create_data_loader(
    path: Path, sequence_length: int, batch_size: int, shuffle: bool = True
) -> tuple["BatchLoader", Vocabulary]:
    """依次建立词表、数据集和项目自己实现的分批器。"""
    text = load_corpus(path)
    vocabulary = Vocabulary(list(text))
    token_ids = vocabulary.encode(text)
    dataset = CharacterSequenceDataset(token_ids, sequence_length)
    loader = BatchLoader(dataset, batch_size=batch_size, shuffle=shuffle)
    return loader, vocabulary


class BatchLoader:
    """显式把若干训练样本堆叠成批次，不把分批逻辑藏进 DataLoader。"""

    def __init__(
        self, dataset: CharacterSequenceDataset, batch_size: int, shuffle: bool
    ) -> None:
        if batch_size < 1:
            raise ValueError("批次大小必须大于 0。")
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle

    def __len__(self) -> int:
        """不足一个完整批次的剩余样本也算一个批次。"""
        sample_count = len(self.dataset)
        return (sample_count + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        """生成 [B,T] 输入与答案；这里就是完整的 shuffle 和 batch 逻辑。"""
        sample_indices = list(range(len(self.dataset)))
        if self.shuffle:
            sample_indices = torch.randperm(len(self.dataset)).tolist()

        for start in range(0, len(sample_indices), self.batch_size):
            current_indices = sample_indices[start : start + self.batch_size]
            samples = [self.dataset[index] for index in current_indices]
            inputs = torch.stack([sample[0] for sample in samples])
            targets = torch.stack([sample[1] for sample in samples])
            yield inputs, targets
