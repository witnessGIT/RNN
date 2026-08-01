"""验证初学者最容易混淆的数据切分和字符转换。"""

# unittest 是 Python 自带的测试框架，不需要另外安装。
import unittest

# 导入这组测试要检查的数据集和词表类。
from rnn_project.data import CharacterSequenceDataset, Vocabulary


class DataTests(unittest.TestCase):
    """集中测试数据模块中可以独立观察的行为。"""

    def test_vocabulary_can_encode_and_decode(self) -> None:
        # 使用重复字符建词表，顺便验证词表能够自动去重。
        vocabulary = Vocabulary(list("学习学习"))
        # 把两个汉字转换成模型使用的整数编号。
        token_ids = vocabulary.encode("学习")
        # 再把编号转回文字，结果应该和原文完全一致。
        self.assertEqual(vocabulary.decode(token_ids), "学习")

    def test_target_is_input_shifted_right(self) -> None:
        # 用五个编号创建长度为三的训练序列。
        dataset = CharacterSequenceDataset([0, 1, 2, 3, 4], sequence_length=3)
        # 取出第一个输入及其对应的正确答案。
        inputs, targets = dataset[0]
        # 输入应该从第零个编号开始连续取三个。
        self.assertEqual(inputs.tolist(), [0, 1, 2])
        # 答案应该整体向右移动一位，用于预测下一个字符。
        self.assertEqual(targets.tolist(), [1, 2, 3])


if __name__ == "__main__":
    # 直接运行本文件时，启动 unittest 并执行上面的测试方法。
    unittest.main()
