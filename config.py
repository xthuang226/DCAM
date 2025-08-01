class Config:
    # 数据
    SEQ_LEN = 1000
    K = 6
    STEP = 1
    NUM_CLASSES = 919

    # 模型
    EMBED_DIM = 100
    LSTM_HIDDEN = 128
    LOCAL_CNN_OUT = 480
    GLOBAL_OUT = 512
    FUSION_DIM = 1024

    # 训练
    BATCH_SIZE = 256
    LR = 1e-4
    EPOCHS = 100