"""Constantes partagées : monde, directions et vocabulaire de tokens."""

import math
import string

import numpy as np

WORLD_SIZE = 600.0  # Monde agrandi : dimensions x2, surface x4
HOME_POS = np.array([300.0, 300.0], dtype=np.float32)
HOME_RADIUS = 7.0
PERCEPTION_RADIUS = 11.0
AGENT_STEP_SIZE = 9.5
NUM_AGENTS = 6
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

SENSORY_DIM = 8
FORMES_BASE = {
    "carre": [0.0, 0.0, 0.0], "rond": [0.0, 0.0, 0.0],
    "triangle": [0.0, 0.0, 0.0], "rectangle_fin": [0.0, 0.0, 0.0],
    "hexagone": [0.0, 0.0, 0.0], "etoile": [0.0, 0.0, 0.0],
}
PALETTE_OBJETS = [
    ("rouge_cerise", [0.92, 0.08, 0.12]), ("rouge_framboise", [0.85, 0.12, 0.28]),
    ("bordeaux", [0.42, 0.04, 0.10]), ("orange", [1.00, 0.38, 0.05]),
    ("jaune", [1.00, 0.88, 0.05]), ("vert_pomme", [0.48, 0.82, 0.12]),
    ("vert_emeraude", [0.08, 0.62, 0.28]), ("turquoise", [0.05, 0.72, 0.68]),
    ("cyan", [0.05, 0.82, 0.95]), ("bleu_ciel", [0.25, 0.58, 0.95]),
    ("bleu_cobalt", [0.10, 0.25, 0.90]), ("bleu_marine", [0.04, 0.08, 0.38]),
    ("violet", [0.42, 0.12, 0.78]), ("magenta", [0.86, 0.08, 0.62]),
    ("rose", [0.96, 0.42, 0.68]), ("marron", [0.38, 0.18, 0.08]),
    ("noir", [0.02, 0.02, 0.02]), ("blanc", [0.98, 0.98, 0.98]),
]
TAILLES_OBJETS = {"tres_petit": 0.08, "petit": 0.27, "moyen": 0.50, "grand": 0.73, "tres_grand": 0.92}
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

SPECIAL_TOKENS = ["<PAD>", "BOS", "EOS", "HOME", "ALLER", "VOIR", "RETOUR", "EXPLORATION", "UNK"]
DIR_TOKENS = list(DIRECTIONS.keys())
TWO_LETTERS_LOW = [a + b for a in string.ascii_lowercase for b in string.ascii_lowercase]
TWO_LETTERS_UP = [w.upper() for w in TWO_LETTERS_LOW]
ALL_TOKENS = SPECIAL_TOKENS + DIR_TOKENS + TWO_LETTERS_LOW + TWO_LETTERS_UP
TOKEN_TO_ID = {tok: i for i, tok in enumerate(ALL_TOKENS)}
ID_TO_TOKEN = {i: tok for i, tok in enumerate(ALL_TOKENS)}
VOCAB_SIZE = len(ALL_TOKENS)

# --- Phase 1 : zones climatiques & cycle jour/nuit ---
NB_ZONES = 6
ZONE_NOMS = ["Marais", "Prairie", "Désert", "Forêt", "Toundra", "Savane"]
DUREE_CYCLE_JOURNUIT = 600      # tours par cycle complet
FRACTION_JOUR = 2.0 / 3.0       # journée ≈ 2/3 du cycle, nuit ≈ 1/3
AUBE_CREPUSCULE = 0.10          # fraction du cycle pour chaque transition douce
ENERGIE_INITIALE = 100.0
ENERGIE_MAX = 150.0
COUT_DEPLACEMENT_PAR_PAS = 0.12
COUT_CLIMAT_EXTRA = 0.9         # coût supplémentaire si climat extrême
SEUIL_CLIMAT_EXTREME = 0.30     # écart à 0.5 considéré comme extrême
GAIN_FERTILITE_PAR_PAS = 0.08   # conservé pour compatibilité ; non versé directement aux Kiklos
SEUIL_REGIME_CARNIVORE = 0.85  # à partir de cette valeur, les Kiklos ne récoltent plus de plantes

# --- Phase 3 : flore régénérative ---
NB_PLANTES = 100
ENERGIE_MAX_PLANTE = 100.0
ENERGIE_MIN_PLANTE = 10.0
SEUIL_REACTIVATION_PLANTE = 50.0
RECOLTE_MIN_KIKLOS = 40.0  # Capacité minimale requise pour une récolte.
CROISSANCE_PLANTE_BASE = 0.45
DISTANCE_RECOLTE = 7.0

# --- Phase 2 : obstacles infranchissables ---
NB_OBSTACLES_PAR_ZONE = 2  # Valeur historique du générateur par zone
NB_OBSTACLES_INITIAUX = 3
OBSTACLE_TYPES = ["rocher", "eau"]
OBSTACLE_RAYON_MIN = 4.0
OBSTACLE_RAYON_MAX = 20.0


# --- Phase 4 : énergie, santé, repos et survie ---
SANTE_INITIALE = 100.0
SANTE_MAX = 100.0
DUREE_REPOS_BASE = 20
RECUPERATION_ENERGIE_REPOS = 0.20
COUT_FAIM_PAR_TOUR = 0.03
RECUPERATION_SANTE_REPOS = 0.05
ENERGIE_MAX_RECUPERATION_PAR_REPOS = ENERGIE_MAX * 0.50
DEGATS_CLIMAT_PAR_PAS = 0.10
AGE_MAX_DEFAUT = 18000
STRESS_REVEIL = 0.12
RAYON_PERCEPTION_PREDATEUR = 18.0
TAUX_MUTATION = 0.04
AMPLITUDE_MUTATION = 0.08


# --- Phase 6 : reproduction et généalogie ---
AGE_REPRODUCTION_MIN = 900
AGE_REPRODUCTION_ASSEXUEE = 1500
ENERGIE_REPRODUCTION_MIN = 110.0
ENERGIE_REPRODUCTION_ASSEXUEE = 130.0
COUT_REPRODUCTION_PARENT = 35.0
COUT_REPRODUCTION_ASSEXUEE = 55.0
DELAI_REPRODUCTION = 600
POPULATION_MAX = None  # None = population sans plafond artificiel


# --- Phases 7-8 : faune, prédation et tribus ---
NB_HERBIVORES = 12
NB_PREDATEURS_FAUNE = 3
SEUIL_FAMINE_PREDATION = 45.0
COUT_ATTAQUE_RATEE = 8.0
DEGATS_ATTAQUE_RATEE = 2.0
BONUS_DEFENSE_COMBAT = 0.50
GAIN_ENERGIE_PREDATION = 0.35
RAYON_FUITE_ANIMAL = 16.0
CAPACITE_TRIBU = 6
RAYON_TERRITOIRE_TRIBU = 24.0
SEUIL_DENSITE_TRIBU = 0.003
DISTANCE_FONDATION_HOME = 90.0
DISTANCE_MIN_HOMES_TRIBUS = 70.0
DELAI_ESSAIMAGE = 220
FERTILITE_MIN_HOME = 0.30

# --- Phases 9-10 : essaimage, interactions sociales et compétition ---
DISTANCE_RENCONTRE_INTERTRIBALE = 12.0
DISTANCE_ALLIES_ESSAIMAGE = 60.0
SEUIL_SOCIABILITE_METISSAGE = 0.55
COUT_CONFLIT_RESSOURCE = 0.35


def appliquer_taille_monde(taille):
    """Redimensionne le monde et propage les constantes aux modules déjà importés."""
    global WORLD_SIZE, HOME_POS
    taille = max(200.0, min(2400.0, float(taille)))
    WORLD_SIZE = float(taille)
    HOME_POS = np.array([WORLD_SIZE / 2.0, WORLD_SIZE / 2.0], dtype=np.float32)
    import sys
    for nom_module in ("src.monde", "src.faune", "src.nourriture", "src.interface_pygame"):
        module = sys.modules.get(nom_module)
        if module is None:
            continue
        if hasattr(module, "WORLD_SIZE"):
            module.WORLD_SIZE = WORLD_SIZE
        if hasattr(module, "HOME_POS"):
            module.HOME_POS = HOME_POS
