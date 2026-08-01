"""面向初学者的字符级 RNN 项目。"""

# 在包顶层公开配置类，外部使用时更容易找到。
from .config import ProjectConfig
# 在包顶层公开模型类，说明它是项目的核心对象。
from .model import CharacterRNN

# __all__ 明确规定使用星号导入时允许公开的名称。
__all__ = ["CharacterRNN", "ProjectConfig"]
# __version__ 保存当前项目版本，便于确认正在使用哪一版代码。
__version__ = "1.0.0"
