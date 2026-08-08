"""初学者入口：用一次参数更新看懂项目的完整逻辑链。"""

from rnn_project.config import ProjectConfig
from rnn_project.walkthrough import run_walkthrough


def main() -> None:
    run_walkthrough(ProjectConfig(force_cpu=True))


if __name__ == "__main__":
    main()
