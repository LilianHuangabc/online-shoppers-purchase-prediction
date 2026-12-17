"""Project-wide constants: paths, column groups, random seed, plot style."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "online_shoppers_intention.csv"
FIG_DIR = ROOT / "figures"
RESULTS_DIR = ROOT / "results"

RANDOM_STATE = 42
TEST_SIZE = 0.20

TARGET = "Revenue"

# Count and duration features for the three page categories, plus Google Analytics metrics.
PAGE_COUNTS = ["Administrative", "Informational", "ProductRelated"]
DURATIONS = ["Administrative_Duration", "Informational_Duration", "ProductRelated_Duration"]
RATES = ["BounceRates", "ExitRates"]
PAGE_VALUES = "PageValues"
SPECIAL_DAY = "SpecialDay"

# Integer-coded categories with no published labels: treated as categorical, not numeric.
CODED_CATEGORIES = ["OperatingSystems", "Browser", "Region", "TrafficType"]
OTHER_CATEGORIES = ["Month", "VisitorType"]
BINARY = ["Weekend"]

MONTH_ORDER = ["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

# Plot style: light surface, recessive grid, two fixed series colors.
COLOR_NO = "#257de0"    # sessions without a purchase (slot 1, blue)
COLOR_YES = "#f47230"   # sessions with a purchase (slot 2, orange)
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e6e6e6"
