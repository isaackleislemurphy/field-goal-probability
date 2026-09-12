"""Project constants"""

import os

# columns relevant to the kicking game
KICKING_COLUMNS = [
    # pri-key like quantities
    "play_id",
    "game_id",
    "home_team",
    "away_team",
    "season_type",
    "week",
    "game_date",
    "season",
    # play configuration
    "yardline_100",
    "half_seconds_remaining",
    "game_seconds_remaining",
    "desc",
    "kicker_player_id",
    "kicker_player_name",
    # kick types
    "extra_point_attempt",
    "field_goal_attempt",
    # nfl model outputs
    "fg_prob",
    "extra_point_prob",
    # information about the play
    "aborted_play",
    "penalty",
    "success",
    # context / environmental information
    "stadium",
    "weather",
    "roof",
    "surface",
]

# linear offsets in the model
FIXED_EFFECT_COLUMNS = ["extra_point_attempt", "outdoors", "grass", "altitude", "k_ball"]

# ten yard endzone plus assume seven yards for the hold
END_ZONE_PLUS_HOLD_DIST = 17

# save test results along this path
DEFAULT_OUTPUT_PATH = "/Users/ikleisle-murphy/Downloads/fangraphs_demo_"
os.makedirs(DEFAULT_OUTPUT_PATH, exist_ok=True)

# https://en.wikipedia.org/wiki/Empower_Field_at_Mile_High
MILE_HIGH_NAMES = (
    "Empower Field at Mile High",
    "Broncos Stadium",
    "Sports Authority Field",
    "Invesco Field",
)

# calculate birthdays relative to this date of each season
LEAGUE_BIRTH_DATE = "09-01"

# age ranges
MIN_AGE, MAX_AGE = 21, 41

# number of most-recent seasons in the training window.
# bump this up as you get more compute
TRAINING_WINDOW = 7

LAST_FULL_SEASON = 2025
