

MODEL_FAMILY = "Swin"
MODEL_SIZE_OPTIONS = ["t", "s", "b", "v2_t", "v2_s", "v2_b"]
DEFAULT_MODEL_SIZE = "t"
MODEL_SIZE_TYPE = str

# File and Directory related constants
IMAGE_EXTENSIONS = ["jpg", "jpeg", "tif", "tiff", "png", "JPG", "JPEG", "PNG"]
TRAIN_DIR_NAME = "TRN"
VALID_DIR_NAME = "VAL"
TEST_DIR_NAME = "TST"

NAME_MODEL_DIR = "Model"
NAME_LOGS_FILE = "trainlog.csv"
NAME_STATUS_FILE = "run_info.yaml"

# If True, only the head layers are trained. Otherwise, train all layers.
# FLAG_HEAD_ONLY = False

# Training algorithm related constants
DEFAULT_BATCH_SIZE = 4
DEFAULT_LEARNING_RATE = 0.0001
DEFAULT_EPOCHS = 10
DEFAULT_PATIENCE = 7   # Possible values are None or any integer >= 1

# Output parameters
MODEL_FILE_PREFIX = "SWIN_"

# Load parameters
SHUFFLE_DATA = True
NUM_WORKERS = 6
