"""保留最直观的训练入口；项目安装后直接运行本文件即可。"""

# 导入配置类，用一个对象集中保存全部训练参数。
from rnn_project.config import ProjectConfig
# 导入训练主流程，入口文件不再重复编写底层训练代码。
from rnn_project.training import run_training


def main() -> None:
    """使用默认配置启动完整训练流程。"""
    run_training(ProjectConfig())


if __name__ == "__main__":
    # 只有直接运行本文件时才启动训练，被其他文件导入时不会自动训练。
    main()
