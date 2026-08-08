"""验证模型输出形状、训练更新和文字生成主流程。"""

# unittest 是 Python 自带的自动测试框架。
import unittest

# torch 用于创建测试张量、固定随机结果和比较模型参数。
import torch
# nn 提供训练测试所需的标准交叉熵损失。
# 导入测试所需的数据集和词表。
from rnn_project.data import BatchLoader, CharacterSequenceDataset, Vocabulary
# 导入要验证的逐字符生成函数。
from rnn_project.generation import generate_text
# 导入要验证的标准 RNN 模型。
from rnn_project.model import CharacterRNN
# 导入要验证的单轮训练函数。
from rnn_project.training import (
    backward_through_time,
    cross_entropy_loss_and_gradient,
    forward_with_cache,
    train_one_epoch,
)


class ModelTests(unittest.TestCase):
    """使用很小的模型快速检查各模块能否正确配合。"""

    def setUp(self) -> None:
        # 固定随机种子，使每次测试使用相同的初始随机参数。
        torch.manual_seed(42)
        # 测试固定使用 CPU，避免测试结果依赖是否安装了显卡环境。
        self.device = torch.device("cpu")
        # 创建只含五种字符的迷你词表，使测试运行更快。
        self.vocabulary = Vocabulary(list("你好世界。"))
        # 创建字符向量为四维、隐藏状态为八维的迷你模型。
        self.model = CharacterRNN(len(self.vocabulary), 4, 8)

    def test_forward_shapes_are_easy_to_predict(self) -> None:
        # 这份输入包含两个样本，每个样本有三个字符编号。
        inputs = torch.tensor([[0, 1, 2], [2, 3, 4]])
        # 执行一次前向传播，取得预测分数和最终隐藏状态。
        logits, hidden = self.model.forward(inputs)
        # 每个样本、位置和候选字符都应该有一个预测分数。
        self.assertEqual(logits.shape, (2, 3, len(self.vocabulary)))
        # 单层 RNN 的隐藏状态形状依次是层数、批次和隐藏维度。
        self.assertEqual(hidden.shape, (1, 2, 8))

    def test_one_step_matches_visible_formula(self) -> None:
        # 创建两个样本的当前字符向量 [B,E] 和全零旧记忆 [B,H]。
        current_input = torch.randn(2, 4)
        previous_hidden = torch.zeros(2, 8)
        # 使用模型拆分出的单步方法计算预测分数与新记忆。
        logits, hidden = self.model.forward_one_step(current_input, previous_hidden)
        # 按代码公开的数学公式独立计算一次期望隐藏状态。
        expected_hidden = torch.tanh(
            current_input @ self.model.weight_input_to_hidden
            + previous_hidden @ self.model.weight_hidden_to_hidden
            + self.model.bias_hidden
        )
        # 按公开的输出公式独立计算一次期望预测分数。
        expected_logits = (
            expected_hidden @ self.model.weight_hidden_to_output
            + self.model.bias_output
        )
        # 两种方式应完全一致，证明单步函数没有隐藏额外网络层。
        self.assertTrue(torch.allclose(hidden, expected_hidden))
        self.assertTrue(torch.allclose(logits, expected_logits))

    def test_training_changes_parameters(self) -> None:
        # 准备一段足以切出多个训练样本的重复文字。
        token_ids = self.vocabulary.encode("你好世界。你好世界。")
        # 把字符编号切成长度为三的输入与答案。
        dataset = CharacterSequenceDataset(token_ids, sequence_length=3)
        # 每次向模型提供两个样本，使用项目自己写的分批器。
        loader = BatchLoader(dataset, batch_size=2, shuffle=False)
        # 训练前复制一份“旧记忆到新记忆”参数，以便稍后比较。
        before = self.model.weight_hidden_to_hidden.detach().clone()
        # 完整训练一轮，并取得这一轮的平均损失。
        loss = train_one_epoch(
            self.model, loader, self.device, learning_rate=0.01, gradient_clip=5.0
        )
        # 合法的交叉熵损失应该大于零。
        self.assertGreater(loss, 0)
        # 训练后的参数应该不同，证明优化器确实完成了更新。
        self.assertFalse(torch.equal(before, self.model.weight_hidden_to_hidden))

    def test_manual_gradient_matches_numerical_gradient(self) -> None:
        """用有限差分检查手写 BPTT 的一个梯度元素。"""
        inputs = torch.tensor([[0, 1, 2]])
        targets = torch.tensor([[1, 2, 3]])
        with torch.no_grad():
            logits, cache = forward_with_cache(self.model, inputs)
            _, logits_gradient = cross_entropy_loss_and_gradient(logits, targets)
            gradients = backward_through_time(self.model, cache, logits_gradient)

            parameter = self.model.weight_hidden_to_hidden
            original = parameter[0, 0].item()
            epsilon = 1e-3
            parameter[0, 0] = original + epsilon
            plus_logits, _ = forward_with_cache(self.model, inputs)
            plus_loss, _ = cross_entropy_loss_and_gradient(plus_logits, targets)
            parameter[0, 0] = original - epsilon
            minus_logits, _ = forward_with_cache(self.model, inputs)
            minus_loss, _ = cross_entropy_loss_and_gradient(minus_logits, targets)
            parameter[0, 0] = original

        numerical = (plus_loss - minus_loss) / (2 * epsilon)
        manual = gradients["weight_hidden_to_hidden"][0, 0].item()
        self.assertAlmostEqual(manual, numerical, places=3)

    def test_generation_keeps_prompt_and_adds_characters(self) -> None:
        # 从“你”开始，让未训练的小模型生成五个随机字符。
        generated = generate_text(
            self.model, self.vocabulary, "你", 5, 1.0, self.device
        )
        # 生成结果必须保留用户提供的开头。
        self.assertTrue(generated.startswith("你"))
        # 一个开头字符加五个新字符，总长度应该是六。
        self.assertEqual(len(generated), 6)


if __name__ == "__main__":
    # 直接运行本文件时启动 unittest 测试执行器。
    unittest.main()
