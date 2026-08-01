"""保留最直观的生成入口；请先完成模型训练。"""

# 导入配置类，用它读取模型路径、开头和生成长度等参数。
from rnn_project.config import ProjectConfig
# 导入生成主流程，让这个入口文件保持简单清楚。
from rnn_project.generation import run_generation


def main() -> None:
    """使用默认配置加载模型并生成文字。"""
    run_generation(ProjectConfig())


if __name__ == "__main__":
    # 只有直接运行本文件时才生成文字，被导入时不会产生额外输出。
    main()
