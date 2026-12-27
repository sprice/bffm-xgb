"""Identity of the standalone distribution, independent of the research variants."""

MODEL_ID = "imago"
DISPLAY_NAME = "Imago"
DEVELOPER = "Superfive"
WEBSITE = "https://superfive.co"
REPO = f"slowworks/{MODEL_ID}"
LEGACY_REPO = "shawnprice/imago"
DEFAULT_VERSION = "1.0.0"

# Both standalone folder names can exist during migration.
STANDALONE_DIRS = frozenset({MODEL_ID, "compact"})
