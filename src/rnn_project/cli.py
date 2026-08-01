"""提供符合标准项目习惯的命令行入口。"""

# argparse 是 Python 自带的命令行参数解析工具，不需要额外安装。
import argparse

# 导入默认配置，避免命令行入口中散落参数。
from .config import ProjectConfig
# 导入文字生成主流程。
from .generation import run_generation
# 导入模型训练主流程。
from .training import run_training


def build_parser() -> argparse.ArgumentParser:
    """声明用户可以使用的命令和中文帮助信息。"""
    # 创建参数解析器，并设置用户运行帮助命令时看到的项目简介。
    parser = argparse.ArgumentParser(description="字符级 RNN 教学项目")
    # command 只能是 train 或 generate，输错时 argparse 会自动提示。
    parser.add_argument("command", choices=["train", "generate"], help="要执行的任务")
    # 返回配置完成的解析器，方便 main 函数使用或测试。
    return parser


def main() -> None:
    """解析命令，并把具体工作交给对应模块。"""
    # 读取终端参数，并把结果保存成拥有 command 属性的对象。
    args = build_parser().parse_args()
    # 创建默认配置；需要调整参数时只修改 config.py。
    config = ProjectConfig()
    # 用户选择 train 时启动训练流程。
    if args.command == "train":
        run_training(config)
    else:
        # 唯一的另一个合法选项是 generate，因此这里启动生成流程。
        run_generation(config)
