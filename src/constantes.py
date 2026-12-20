"""Constantes partagées : monde, directions et vocabulaire de tokens."""

import string

import numpy as np

WORLD_SIZE = 150.0
HOME_POS = np.array([75.0, 75.0], dtype=np.float32)
HOME_RADIUS = 7.0
PERCEPTION_RADIUS = 11.0
AGENT_STEP_SIZE = 9.5
NUM_AGENTS = 5
NUM_OBJECTS = 1
MODE_COULEURS_MONDE = "MULTICOLORE"

SQRT2_2 = math.sqrt(2.0) / 2.0
DIRECTIONS = {
    "DIR_N":  np.array([0.0, 1.0]),
    "DIR_S":  np.array([0.0, -1.0]),
    "DIR_E":  np.array([1.0, 0.0]),
    "DIR_O":  np.array([-1.0, 0.0]),
    "DIR_NE": np.array([SQRT2_2, SQRT2_2]),
    "DIR_SO": np.array([-SQRT2_2, -SQRT2_2]),
    "DIR_NO": np.array([-SQRT2_2, SQRT2_2]),
    "DIR_SE": np.array([SQRT2_2, -SQRT2_2]),
}

INVERSE_DIR = {
    "DIR_N": "DIR_S",   "DIR_S": "DIR_N",
    "DIR_E": "DIR_O",   "DIR_O": "DIR_E",
    "DIR_NE": "DIR_SO", "DIR_SO": "DIR_NE",
    "DIR_NO": "DIR_SE", "DIR_SE": "DIR_NO",
}

def format_chemin(chemin):
    return "-".join(d.replace("DIR_", "") for d in chemin)

SENSORY_DIM = 9
FORMES_BASE = {
    "rond":     [1.0, 0.0, 0.0],
    "carre":    [0.0, 1.0, 0.0],
    "triangle": [0.0, 0.0, 1.0],
}
MOUVEMENTS_BASE = {
    "statique": 0.0,
    "oscille":  0.45,
    "vibre":    0.90,
}
DEPLACEMENTS_BASE = {
    "immobile": 0.0,
    "lent":     0.35,
    "rapide":   0.85,
}

SPECIAL_TOKENS = ["<PAD>", "BOS", "EOS", "HOME", "ALLER", "VOIR", "RETOUR"]
DIR_TOKENS = list(DIRECTIONS.keys())
TWO_LETTERS_LOW = [a + b for a in string.ascii_lowercase for b in string.ascii_lowercase]
TWO_LETTERS_UP = [w.upper() for w in TWO_LETTERS_LOW]
ALL_TOKENS = SPECIAL_TOKENS + DIR_TOKENS + TWO_LETTERS_LOW + TWO_LETTERS_UP
TOKEN_TO_ID = {tok: i for i, tok in enumerate(ALL_TOKENS)}
ID_TO_TOKEN = {i: tok for i, tok in enumerate(ALL_TOKENS)}
VOCAB_SIZE = len(ALL_TOKENS)
