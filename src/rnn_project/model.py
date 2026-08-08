"""逐步实现字符级 RNN，让每一次具体运算都能直接看到。"""

# math 提供平方根，用于控制随机参数的初始范围。
import math

# PyTorch 只负责张量及基础数学计算，不使用自动求导和网络层基类。
import torch


class CharacterRNN:
    """不用 Embedding、RNN 和 Linear 层，逐步写出普通 RNN 前向计算。"""

    def __init__(self, vocab_size: int, embedding_size: int, hidden_size: int) -> None:
        """创建字符向量表、循环计算参数和输出计算参数。"""
        # 词表只有一种字符时没有真正的“下一个字符分类”问题。
        if vocab_size < 2:
            raise ValueError("词表至少需要两个不同字符。")
        # 向量维度和隐藏状态维度必须是正整数。
        if embedding_size < 1 or hidden_size < 1:
            raise ValueError("字符向量维度和隐藏状态维度必须大于 0。")

        # V 表示词表大小，也就是一共有多少种候选字符。
        self.vocab_size = vocab_size
        # E 表示每个字符向量包含多少个可学习数字。
        self.embedding_size = embedding_size
        # H 表示隐藏状态用多少个数字记录上下文。
        self.hidden_size = hidden_size

        # [V,E]：每一行是一个字符的向量；稍后直接用字符编号选中对应行。
        self.embedding_table = torch.empty(vocab_size, embedding_size)
        # [E,H]：把当前字符向量从 E 维转换成 H 维信息。
        self.weight_input_to_hidden = torch.empty(embedding_size, hidden_size)
        # [H,H]：把上一时刻的记忆转换成当前时刻可以继续使用的信息。
        self.weight_hidden_to_hidden = torch.empty(hidden_size, hidden_size)
        # [H]：隐藏层偏置为每个隐藏维度提供一个可学习的基础偏移量。
        self.bias_hidden = torch.zeros(hidden_size)
        # [H,V]：把当前隐藏状态转换成 V 个候选字符的原始分数。
        self.weight_hidden_to_output = torch.empty(hidden_size, vocab_size)
        # [V]：输出偏置为每一种候选字符提供一个可学习的基础分数。
        self.bias_output = torch.zeros(vocab_size)

        # 单独调用初始化方法，让“创建参数”和“给参数初值”成为清晰的两步。
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """给权重设置较小随机值，避免所有神经元从完全相同状态开始。"""
        # 字符向量的范围由向量维度决定，维度越大，单个初值越小。
        embedding_bound = 1.0 / math.sqrt(self.embedding_size)
        # 隐藏计算权重的范围由隐藏维度决定。
        hidden_bound = 1.0 / math.sqrt(self.hidden_size)
        # uniform_ 表示直接把张量填成指定区间内均匀分布的随机数。
        self.embedding_table.uniform_(-embedding_bound, embedding_bound)
        # 初始化“当前输入到隐藏状态”的权重。
        self.weight_input_to_hidden.uniform_(-embedding_bound, embedding_bound)
        # 初始化“旧隐藏状态到新隐藏状态”的权重。
        self.weight_hidden_to_hidden.uniform_(-hidden_bound, hidden_bound)
        # 初始化“隐藏状态到输出分数”的权重。
        self.weight_hidden_to_output.uniform_(-hidden_bound, hidden_bound)

    def named_parameters(self) -> list[tuple[str, torch.Tensor]]:
        """显式列出六个需要学习的参数，不依赖 nn.Module 自动发现。"""
        # 列表中写出的顺序，也是训练代码遍历和更新参数的顺序。
        return [
            ("embedding_table", self.embedding_table),
            ("weight_input_to_hidden", self.weight_input_to_hidden),
            ("weight_hidden_to_hidden", self.weight_hidden_to_hidden),
            ("bias_hidden", self.bias_hidden),
            ("weight_hidden_to_output", self.weight_hidden_to_output),
            ("bias_output", self.bias_output),
        ]

    def to(self, device: torch.device) -> "CharacterRNN":
        """显式把每个参数移动到 CPU 或 GPU，并返回模型自己。"""
        # setattr(obj, name, value) 等价于执行 obj.name = value，但 name 可来自循环。
        for name, parameter in self.named_parameters():
            setattr(self, name, parameter.to(device))
        # 返回 self 后，调用者可以写 CharacterRNN(...).to(device)。
        return self

    def state_dict(self) -> dict[str, torch.Tensor]:
        """显式复制全部参数，组成可以保存的名字到张量映射。"""
        # clone 创建独立数据，防止之后修改模型时连带改变存档字典。
        return {
            name: parameter.detach().clone()
            for name, parameter in self.named_parameters()
        }

    def load_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        """按名字检查并复制存档参数，不依赖 nn.Module 的加载逻辑。"""
        # 当前模型给出期望的参数名字和形状，存档必须逐项匹配。
        for name, parameter in self.named_parameters():
            # 缺少任何参数都说明存档不完整，立即给出明确错误。
            if name not in state:
                raise ValueError(f"模型存档缺少参数：{name}")
            # 形状不同意味着存档与当前模型结构不兼容。
            if state[name].shape != parameter.shape:
                raise ValueError(
                    f"参数 {name} 形状不匹配："
                    f"需要 {tuple(parameter.shape)}，实际 {tuple(state[name].shape)}"
                )
            # copy_ 把存档数值写入现有张量，模型属性仍指向同一参数对象。
            parameter.copy_(state[name].to(parameter.device))

    def create_initial_hidden(
        self, batch_size: int, device: torch.device
    ) -> torch.Tensor:
        """创建 [B,H] 的全零记忆，表示模型还没有读到任何字符。"""
        # 新张量使用与模型权重相同的数据类型，避免运算时类型不一致。
        return torch.zeros(
            batch_size,
            self.hidden_size,
            device=device,
            dtype=self.embedding_table.dtype,
        )

    def look_up_embeddings(self, token_ids: torch.Tensor) -> torch.Tensor:
        """根据字符编号逐行查询向量表，实现 Embedding 层的核心工作。"""
        # token_ids 中的每个整数都会选出 embedding_table 中对应的一行。
        # 输入 [B,T] 经过索引后得到 [B,T,E]，这里没有额外矩阵计算。
        return self.embedding_table[token_ids]

    def calculate_hidden(
        self, current_input: torch.Tensor, previous_hidden: torch.Tensor
    ) -> torch.Tensor:
        """根据当前字符向量和旧记忆计算新记忆。"""
        # [B,E] @ [E,H] 得到 [B,H]，表示当前字符提供的信息。
        input_information = current_input @ self.weight_input_to_hidden
        # [B,H] @ [H,H] 得到 [B,H]，表示此前上下文提供的信息。
        memory_information = previous_hidden @ self.weight_hidden_to_hidden
        # 把当前输入、旧记忆和偏置相加，得到激活函数之前的数值。
        hidden_before_activation = (
            input_information + memory_information + self.bias_hidden
        )
        # tanh 把数值压缩到 -1 和 1 之间，得到本时间步的新隐藏状态。
        current_hidden = torch.tanh(hidden_before_activation)
        # 返回 [B,H]，它会成为下一个时间步的 previous_hidden。
        return current_hidden

    def calculate_logits(self, current_hidden: torch.Tensor) -> torch.Tensor:
        """把当前记忆转换成所有候选字符的原始预测分数。"""
        # [B,H] @ [H,V] 得到 [B,V]，再给每种字符加上输出偏置。
        logits = current_hidden @ self.weight_hidden_to_output + self.bias_output
        # logits 只是原始分数；训练损失稍后会把它转换成概率含义。
        return logits

    def forward_one_step(
        self, current_input: torch.Tensor, previous_hidden: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """只计算一个时间步，完整展示字符向量怎样变成预测结果。"""
        # 第一步根据当前输入和旧记忆更新隐藏状态。
        current_hidden = self.calculate_hidden(current_input, previous_hidden)
        # 第二步根据新隐藏状态计算下一个字符的分数。
        logits = self.calculate_logits(current_hidden)
        # 同时返回预测分数和新记忆，供输出及下一时间步分别使用。
        return logits, current_hidden

    def forward(
        self, token_ids: torch.Tensor, hidden: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """逐时间步处理 [B,T] 字符编号，返回 [B,T,V] 分数和最终记忆。"""
        # 模型要求第一维是批次 B，第二维是时间 T。
        if token_ids.ndim != 2:
            raise ValueError("输入形状必须是 [批次, 时间]。")
        # 分别取出批次大小 B 和时间步数量 T，便于创建记忆和循环。
        batch_size, time_steps = token_ids.shape
        # 先把全部字符编号 [B,T] 查询成字符向量 [B,T,E]。
        embedded_sequence = self.look_up_embeddings(token_ids)

        # 首次调用没有旧记忆，因此创建 [B,H] 的全零记忆。
        if hidden is None:
            current_hidden = self.create_initial_hidden(batch_size, token_ids.device)
        else:
            # 对外保持 PyTorch 常见的 [层数,B,H] 格式，取第零层得到 [B,H]。
            if hidden.shape != (1, batch_size, self.hidden_size):
                raise ValueError("隐藏状态形状必须是 [1, 批次, 隐藏维度]。")
            current_hidden = hidden[0]

        # 使用列表按顺序保存每个时间步得到的 [B,V] 预测分数。
        logits_at_each_step: list[torch.Tensor] = []
        # 从第 0 个字符开始，一直处理到第 T-1 个字符。
        for time_index in range(time_steps):
            # 取当前时间步的所有批次字符向量，形状从 [B,T,E] 变成 [B,E]。
            current_input = embedded_sequence[:, time_index, :]
            # 显式执行一个时间步的隐藏状态计算与输出分数计算。
            current_logits, current_hidden = self.forward_one_step(
                current_input, current_hidden
            )
            # 保存本时间步的 [B,V] 分数，循环结束后再合并。
            logits_at_each_step.append(current_logits)

        # 沿时间维度合并 T 个 [B,V]，最终得到 [B,T,V]。
        all_logits = torch.stack(logits_at_each_step, dim=1)
        # 增加“网络层数”维度，把 [B,H] 变成常见的 [1,B,H]。
        final_hidden = current_hidden.unsqueeze(0)
        # 返回全部时间步的预测分数，以及读完整段序列后的最终记忆。
        return all_logits, final_hidden
