import torch


class ModelConfig:
    # 设备配置
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    # 模型输入配置
    IMG_SIZE = 1024
    IN_CHANS = 3
    NUM_CLASSES = 5  # 背景+4类养殖物，对应项目书测试集

    # Swin Transformer主干配置（对应项目书4.3.1-4.3.5节）
    EMBED_DIM = 96
    DEPTHS = [2, 2, 6, 2]
    NUM_HEADS = [3, 6, 12, 24]
    WINDOW_SIZE = 7
    MLP_RATIO = 4.0
    QKV_BIAS = True
    DROP_RATE = 0.0
    ATTENTION_DROP_RATE = 0.0
    DROP_PATH_RATE = 0.1

    # 训练配置（对应项目书5.3节）
    BATCH_SIZE = 4
    LEARNING_RATE = 1e-4
    WEIGHT_DECAY = 1e-4
    PRETRAIN_EPOCHS = 100
    FINETUNE_EPOCHS = 50

    # 模型权重路径
    PRETRAIN_WEIGHTS_PATH = "./weights/pretrain_swin.pth"
    FINAL_WEIGHTS_PATH = "./weights/bijianet_final.pth"