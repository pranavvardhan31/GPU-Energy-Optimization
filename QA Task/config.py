MODEL_NAME = "facebook/nllb-200-distilled-600M"

SOURCE_LANG = "eng_Latn"

TARGET_LANGS = {
    "hindi": "hin_Deva",
    "telugu": "tel_Telu"
}

MAX_SAMPLES = None
BATCH_SIZE = 16
MAX_LENGTH = 256

OUTPUT_FILE = "outputs/dolly_translated.csv"
OUTPUT_DIR = "outputs"

############################################################################

# MODEL_NAME = "ai4bharat/indictrans2-en-indic-dist-200M"

# SOURCE_LANG = "eng_Latn"
# TARGET_LANGS = {
#     "hindi":  "hin_Deva",
#     "telugu": "tel_Telu"
# }

# MAX_SAMPLES = None
# BATCH_SIZE = 16
# MAX_LENGTH = 256

# OUTPUT_DIR = "outputs"