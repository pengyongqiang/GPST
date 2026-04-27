# config.py

MODEL_PATH = "plm/hfl_chinese-roberta-wwm-ext-large"

TRAIN_PATH = "dataset/hate/train_fixed.json"
TEST_PATH = "dataset/hate/test_fixed.json"
LEXICON_PATH = "dataset/hate/annotated_lexicon.json"

BATCH_SIZE = 8
EPOCHS = 10
LR = 2e-5
MAX_LEN = 512

SAVE_DIR = "outputs"
DEVICE = "cuda"
