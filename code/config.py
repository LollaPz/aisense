# 配置文件，定义项目路径和超参数
from pathlib import Path

# 项目根目录
ROOT_DIR = Path(__file__).parent.parent

# 数据路径
RAW_DATA_DIR = ROOT_DIR / 'data' / 'raw'
PROCESSED_DATA_DIR = ROOT_DIR / 'data' / 'processed'

# 模型与日志路径
MODELS_DIR = ROOT_DIR / 'models'
LOG_DIR = ROOT_DIR / 'logs'

# 超参数
SEQ_LEN = 128          # 序列长度
BATCH_SIZE = 64        # 批次大小
EMBEDDING_DIM = 64     # 嵌入维度
HIDDEN_DIM = 128       # GRU 隐藏层维度
LEARNING_RATE = 1e-3   # 学习率
EPOCHS = 20            # 训练轮数
DEVICE = "cpu"          # 部署设备（API 服务用 cpu）
