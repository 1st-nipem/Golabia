"""Monde 2D dynamique, agents et boucle de simulation."""

import colorsys
import math
import os
import random
import time
from datetime import datetime

import numpy as np
import torch

from src.constantes import *  # noqa: F401,F403
from src.cerveaux.emotionnel import CerveauEmotionnel
from src.cerveaux.vlm import VisionLanguageBrain, entrainer_vlm
from src.nourriture import Plante, generer_plantes
from src.genetique import Genome, forme_sensorielle, crossover, muter
from src.faune import Faune
from src.tribus import Tribu
from src.grille_spatiale import GrilleSpatiale


def _distance_sq(a, b):
    """Distance euclidienne au carré entre deux positions 2D, sans tableau temporaire."""
    dx = float(a[0]) - float(b[0])
    dy = float(a[1]) - float(b[1])
    return dx * dx + dy * dy


def _distance(a, b):
    return math.sqrt(_distance_sq(a, b))


def _distance_generale(a, b):
    return math.hypot(*(float(a[i]) - float(b[i]) for i in range(len(a))))


class _BoundedList(list):
    """Liste à capacité maximale, conservant l'API et les tranches des listes."""

    def __init__(self, maxlen, iterable=()):
        self.maxlen = max(1, int(maxlen))
        super().__init__(list(iterable)[-self.maxlen:])

    def _borner(self):
        overflow = len(self) - self.maxlen
        if overflow > 0:
            del self[:overflow]

    def append(self, item):
        super().append(item)
        self._borner()

    def extend(self, items):
        super().extend(items)
        self._borner()

    def insert(self, index, item):
        super().insert(index, item)
        self._borner()

    def __iadd__(self, items):
        self.extend(items)
        return self


class _JournalPersistant(_BoundedList):
    """Journal en mémoire pour l'interface et copie append-only sur disque."""

    def __init__(self, maxlen, dossier="logs"):
        super().__init__(maxlen)
        self.chemin_fichier = None
        self.erreur_ecriture = None
        try:
            os.makedirs(dossier, exist_ok=True)
            horodatage = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
            self.chemin_fichier = os.path.abspath(
                os.path.join(dossier, f"golabia_{horodatage}.log")
            )
            with open(self.chemin_fichier, "a", encoding="utf-8") as fichier:
                fichier.write(
                    f"Journal Golabia — démarrage {datetime.now().isoformat(timespec='seconds')}\n"
                )
                fichier.flush()
        except OSError as erreur:
            # La simulation reste utilisable même si le dossier n'est pas accessible.
            self.erreur_ecriture = str(erreur)

    def append(self, item):
        super().append(item)
        if self.chemin_fichier is None:
            return
        try:
            with open(self.chemin_fichier, "a", encoding="utf-8") as fichier:
                fichier.write(f"{item}\n")
                fichier.flush()
            self.erreur_ecriture = None
        except OSError as erreur:
            self.erreur_ecriture = str(erreur)


NB_MEMOIRES_NAV_ENTRAINEMENT = 50
DELAI_ECHANGE_VISUEL = 20


class _ProfilageSimulation:
    """Mesure les coûts du moteur, activable avec GOLABIA_PROFILE=1."""

    INTERVALLE_RAPPORT = 100

    def __init__(self):
        self.actif = os.environ.get("GOLABIA_PROFILE", "").strip().lower() in {"1", "true", "oui", "yes"}
        self.mesures = {}
        self.nb_tours = 0
        self.temps_detaille_tour_ms = 0.0

    def mesurer(self, nom, fonction, *args, **kwargs):
        if not self.actif:
            return fonction(*args, **kwargs)
        debut = time.perf_counter()
        try:
            return fonction(*args, **kwargs)
        finally:
            duree = (time.perf_counter() - debut) * 1000.0
            stats = self.mesures.setdefault(nom, [0.0, 0.0, 0])
            stats[0] += duree
            stats[1] = max(stats[1], duree)
            stats[2] += 1
            self.temps_detaille_tour_ms += duree

    def terminer_tour(self, duree_totale_ms, tour):
        if not self.actif:
            return
        self.nb_tours += 1
        stats = self.mesures.setdefault("agents_et_traitements_non_detailles", [0.0, 0.0, 0])
        residuel = max(0.0, duree_totale_ms - self.temps_detaille_tour_ms)
        stats[0] += residuel
        stats[1] = max(stats[1], residuel)
        stats[2] += 1
        self.temps_detaille_tour_ms = 0.0
        if self.nb_tours % self.INTERVALLE_RAPPORT == 0:
            print(f"\\n[PROFIL GOLABIA] Tour {tour} — moyenne sur {self.INTERVALLE_RAPPORT} tours (ms)")
            for nom, (total, maximum, appels) in sorted(self.mesures.items(), key=lambda item: item[1][0], reverse=True):
                moyenne = total / max(1, appels)
                print(f"  {nom}: {moyenne:.3f} ms/appel | max {maximum:.3f} ms | {appels} appels")
            self.mesures.clear()



def _selectionner_memoires_navigation(memoire):
    """Transmet au cerveau les 50 trajets les plus récents, sans tronquer la mémoire."""
    return list(memoire[-NB_MEMOIRES_NAV_ENTRAINEMENT:])


class Agent:
    def __init__(self, agent_id, genome=None, pos=None, generation=0, parents=(), couleur_lignee=None):
        self.id = agent_id
        self.genome = genome if genome is not None else Genome.aleatoire(random.Random(agent_id + 1729))
        # Forme immuable précalculée : le rendu Pygame la réutilise à chaque frame.
        self._forme_locale = tuple(self.genome.points_forme(rayon=1.0))
        self.generation = int(generation)
        self.parents = tuple(parents)
        hue = self.genome.get("couleur_peau")
        rgb = colorsys.hsv_to_rgb(hue, 0.68, 0.90)
        self.couleur_lignee = couleur_lignee or tuple(int(channel * 255) for channel in rgb)
        self.cooldown_reproduction = 0
        self.cooldown_combat = 0
        self.cooldown_chasse = 0
        self.cible_chasse = None
        self.tribu_id = None
        self.home_pos = HOME_POS.copy()
        self.home_radius = HOME_RADIUS
        self.pos = np.asarray(pos, dtype=np.float32).copy() if pos is not None else self.home_pos.copy()
        self.trajectoire_visuelle = [self.pos.copy()]
        self.energie = ENERGIE_INITIALE
        self.sante = SANTE_INITIALE
        self.derniere_cause_sante = None
        self.derniere_cause_sante_tour = None
        self.age = 0
        self.longevite = int(AGE_MAX_DEFAUT * (0.65 + 0.70 * self.genome.get("longevite")))
        self.duree_repos = int(DUREE_REPOS_BASE * (0.65 + 0.70 * self.genome.get("duree_repos")))
        self.chronotype = self.genome.chronotype
        self.lieu_repos = "HOME"
        self.tours_repos = 0
        self.energie_recuperee_repos = 0.0
        # Vocabulaire réellement acquis par cet individu, distinct du lexique tribal.
        self.lexique_personnel = {}
        self.pression_surpopulation = 0.0
        self.tribus_reconnues = set()
        self.rumeurs_connues = set()
        # Noms attribués aux Kiklos étrangers, mémorisés par identifiant.
        self.noms_kiklos_connus = {}
        self.emotions = CerveauEmotionnel()
        self.mode = "REPOS"
        self.chemin_aller = []
        self.cible_rumeur = None
        self.trajet_planifie = []
        self.decouverte = None

    def budget_pas_dynamique(self, tour):
        base = (4 + tour // 10) * (0.75 + self.genome.get("vitesse_max") * 0.5)
        mod_emotion = 0.5 + self.emotions.confiance
        base *= 1.0 + min(0.35, self.pression_surpopulation * 0.12)
        return int(np.clip(round(base * mod_emotion), 2, 30))

    def est_vivant(self):
        return self.energie > 0.0 and self.sante > 0.0 and self.age < self.longevite

    def peut_se_reveiller(self, luminosite):
        """Respecte le créneau d'activité associé au chronotype de départ."""
        lumiere = float(np.clip(luminosite, 0.0, 1.0))
        if self.chronotype == "diurne":
            return lumiere >= 0.20
        if self.chronotype == "nocturne":
            return lumiere <= 0.20
        return 0.15 <= lumiere <= 0.75

    def recuperer(self):
        """Récupération lente, limitée à 50 % de l'énergie max sur toute la vie."""
        energie_avant = self.energie
        sante_avant = self.sante
        disponible = max(0.0, ENERGIE_MAX_RECUPERATION_PAR_REPOS - self.energie_recuperee_repos)
        manque = max(0.0, ENERGIE_MAX - self.energie)
        gain_brut = min(RECUPERATION_ENERGIE_REPOS, disponible, manque)
        self.energie_recuperee_repos += gain_brut
        # Le métabolisme continue pendant le repos : le gain net reste modeste.
        self.energie = min(ENERGIE_MAX, max(0.0, self.energie + gain_brut - COUT_FAIM_PAR_TOUR))
        self.sante = min(SANTE_MAX, self.sante + RECUPERATION_SANTE_REPOS)
        return self.energie - energie_avant, self.sante - sante_avant

    def signature_sociale(self):
        """Signature visuelle héritée, normalisée pour la reconnaissance."""
        return tuple(channel / 255.0 for channel in self.couleur_lignee)

    def reset_a_home(self):
        # Entrer dans le disque Home suffit : conserver la position d'arrivée.
        self.chemin_aller = []
        self.cible_rumeur = None
        self.trajet_planifie = []
        self.decouverte = None
        self.tours_repos = 0
        # Le plafond de récupération de 50 % est cumulatif sur la vie :
        # sortir puis rentrer à nouveau ne doit pas recréer une réserve d'énergie.
        self.mode = "REPOS"


def generer_forme_zone(centre, rayon, nb_sommets=16):
    """Contour polygonal aléatoire et lissé : chaque zone possède une forme unique."""
    profils = [random.uniform(0.68, 1.14) for _ in range(nb_sommets)]
    for _ in range(2):
        profils = [
            (profils[i - 1] + 2.0 * profils[i] + profils[(i + 1) % nb_sommets]) / 4.0
            for i in range(nb_sommets)
        ]
    moyenne = sum(profils) / nb_sommets
    centre = np.asarray(centre, dtype=np.float32)
    return [
        centre + np.array(
            [math.cos(2.0 * math.pi * i / nb_sommets),
             math.sin(2.0 * math.pi * i / nb_sommets)],
            dtype=np.float32,
        ) * (rayon * profil / moyenne)
        for i, profil in enumerate(profils)
    ]


class Zone:
    """Zone climatique de première classe : ses propriétés sont appliquées, pas décoratives."""

    def __init__(self, zone_id, nom, centre, rayon, temperature, humidite, fertilite):
        self.id = zone_id
        self.nom = nom
        self.centre = np.asarray(centre, dtype=np.float32)
        self.rayon = float(rayon)
        self.temperature = float(temperature)
        self.humidite = float(humidite)
        self.fertilite = float(fertilite)
        palette = ((66, 139, 125), (190, 160, 83), (177, 112, 75),
                   (72, 125, 82), (126, 151, 181), (174, 133, 91))
        base = palette[int(zone_id) % len(palette)]
        contraste = 0.82 + 0.28 * self.fertilite
        self.couleur = tuple(int(np.clip(v * contraste, 0, 255)) for v in base)
        # Forme irrégulière propre à chaque zone (contour polygonal aléatoire).
        self.points = generer_forme_zone(self.centre, self.rayon)

    def contient(self, pos):
        """Test d'appartenance au polygone irrégulier de la zone."""
        points = self.points
        if not points or len(points) < 3:
            return _distance_sq(pos, self.centre) <= self.rayon ** 2
        x = float(pos[0])
        y = float(pos[1])
        inside = False
        j = len(points) - 1
        for i in range(len(points)):
            xi, yi = float(points[i][0]), float(points[i][1])
            xj, yj = float(points[j][0]), float(points[j][1])
            if (yi > y) != (yj > y):
                x_intersect = (xj - xi) * (y - yi) / (yj - yi) + xi
                if x < x_intersect:
                    inside = not inside
            j = i
        return inside


class Obstacle:
    """Entité infranchissable (cercle). Types : rocher, eau."""

    def __init__(self, obstacle_id, pos, rayon, type_obstacle):
        self.id = obstacle_id
        self.pos = np.asarray(pos, dtype=np.float32)
        self.rayon = float(rayon)
        self.type = type_obstacle

    def contient(self, pos, marge=0.0):
        return _distance_sq(pos, self.pos) <= (self.rayon + marge) ** 2


def generer_zones(nb_zones=NB_ZONES, taille=None, noms=None):
    """Génère des zones climatiques aux formes aléatoires couvrant le monde."""
    taille = float(WORLD_SIZE if taille is None else taille)
    nb_zones = max(1, int(nb_zones))
    noms = list(noms) if noms else list(ZONE_NOMS)
    cols = max(1, int(math.ceil(math.sqrt(nb_zones))))
    rows = max(1, int(math.ceil(nb_zones / cols)))
    largeur_cellule = taille / cols
    hauteur_cellule = taille / rows
    rayon = 0.62 * math.hypot(largeur_cellule, hauteur_cellule)
    zones = []
    idx = 0
    for r in range(rows):
        for c in range(cols):
            if idx >= nb_zones:
                break
            centre = (
                (c + 0.5) * largeur_cellule + random.uniform(-0.12, 0.12) * largeur_cellule,
                (r + 0.5) * hauteur_cellule + random.uniform(-0.12, 0.12) * hauteur_cellule,
            )
            temperature = random.uniform(0.0, 1.0)
            humidite = random.uniform(0.0, 1.0)
            fertilite = float(np.clip(
                0.2 + 0.8 * humidite * (1.0 - abs(temperature - 0.5) * 2.0), 0.05, 1.0
            ))
            zones.append(Zone(
                idx, ZONE_NOMS[idx % len(ZONE_NOMS)], centre, rayon,
                temperature, humidite, fertilite,
            ))
            idx += 1
    return zones


def generer_obstacles(zones, nb_par_zone=NB_OBSTACLES_PAR_ZONE, nb_total=None):
    """Génère les obstacles par zone, en évitant le Home et les chevauchements.

    nb_total permet de fixer un nombre global pour le décor initial sans
    changer le comportement historique des appels utilisant nb_par_zone.
    """
    obstacles = []
    oid = 0
    if not zones:
        return obstacles
    if nb_total is not None:
        nombre = max(0, int(nb_total))
        emplacements = random.sample(zones, min(nombre, len(zones)))
        if nombre > len(emplacements):
            emplacements.extend(
                zones[index % len(zones)]
                for index in range(nombre - len(emplacements))
            )
    else:
        emplacements = [
            zone for zone in zones for _ in range(max(0, int(nb_par_zone)))
        ]
    for zone in emplacements:
        for _try in range(60):
            angle = random.uniform(0, 2 * math.pi)
            dist = random.uniform(6.0, zone.rayon * 0.8)
            pos = zone.centre + np.array([math.cos(angle), math.sin(angle)], dtype=np.float32) * dist
            if _distance_sq(pos, HOME_POS) < (HOME_RADIUS + 14.0) ** 2:
                continue
            rayon = random.uniform(OBSTACLE_RAYON_MIN, OBSTACLE_RAYON_MAX)
            if any(_distance_sq(pos, o.pos) < (rayon + o.rayon + 6.0) ** 2 for o in obstacles):
                continue
            obstacles.append(Obstacle(oid, pos, rayon, random.choice(OBSTACLE_TYPES)))
            oid += 1
            break
    return obstacles


PARAMETRES_INITIAUX_DEFAUT = {
    "kiklos": NUM_AGENTS,
    "kiklos_par_tribu": 6,
    "nb_tribus": 1,
    "taille_monde": WORLD_SIZE,
    "zones_actives": list(ZONE_NOMS),
    "plantes": NB_PLANTES,
    "obstacles": NB_OBSTACLES_INITIAUX,
    "herbivores": 0,
    "carnivores": 0,
    "predateurs": 0,
    "capacite_tribu": CAPACITE_TRIBU,
    "nom_tribu": "Kavelo",
}


class MondeDynamique2D:
    def __init__(self, mode_couleurs=MODE_COULEURS_MONDE, parametres=None):
        self.mode_couleurs = mode_couleurs
        self._profilage = _ProfilageSimulation()
        self.parametres_initiaux = dict(PARAMETRES_INITIAUX_DEFAUT)
        if parametres:
            self.parametres_initiaux.update(parametres)
        # Redimensionnement du monde AVANT toute génération spatiale.
        appliquer_taille_monde(self.parametres_initiaux.get("taille_monde", WORLD_SIZE))
        self.parametres_initiaux["taille_monde"] = float(WORLD_SIZE)
        self.parametres_initiaux["nb_tribus"] = max(1, min(8, int(self.parametres_initiaux.get("nb_tribus", 1))))
        self.parametres_initiaux["kiklos_par_tribu"] = max(1, int(self.parametres_initiaux.get("kiklos_par_tribu", 6)))
        self.parametres_initiaux["kiklos"] = (
            self.parametres_initiaux["nb_tribus"] * self.parametres_initiaux["kiklos_par_tribu"]
        )
        zones_demandees = self.parametres_initiaux.get("zones_actives") or list(ZONE_NOMS)
        if isinstance(zones_demandees, str):
            zones_demandees = [zones_demandees]
        zones_demandees = [str(nom) for nom in zones_demandees][:8] or list(ZONE_NOMS)[:1]
        self.parametres_initiaux["zones_actives"] = zones_demandees
        for cle in ("plantes", "obstacles", "herbivores", "predateurs"):
            self.parametres_initiaux[cle] = max(0, int(self.parametres_initiaux[cle]))
        self.parametres_initiaux["carnivores"] = max(
            0, min(self.parametres_initiaux["nb_tribus"], int(self.parametres_initiaux.get("carnivores", 0)))
        )
        self.parametres_initiaux["capacite_tribu"] = max(1, int(self.parametres_initiaux["capacite_tribu"]))
        self.parametres_initiaux["nom_tribu"] = str(self.parametres_initiaux["nom_tribu"]).strip() or "Kavelo"
        self.tour = 0
        self._dans_step = False
        self._initialisation_en_cours = False
        self.morts_famine = 0
        self.morts_naturels = 0
        self.morts_sante = 0
        self.zones = generer_zones(
            nb_zones=len(zones_demandees),
            taille=self.parametres_initiaux["taille_monde"],
            noms=zones_demandees,
        )
        self.zones_par_id = {zone.id: zone for zone in self.zones}
        self.obstacles = generer_obstacles(self.zones, nb_total=self.parametres_initiaux["obstacles"])
        self.plantes = generer_plantes(self.zones, self.obstacles, nb_plantes=self.parametres_initiaux["plantes"])
        self.grille_plantes = GrilleSpatiale(24.0)
        self.grille_plantes.reconstruire(self.plantes)
        self.grille_obstacles = GrilleSpatiale(24.0)
        self.grille_obstacles.reconstruire(self.obstacles)
        self.prochain_id_plante = len(self.plantes) + 1
        # Les animaux sont introduits manuellement depuis le menu contextuel.
        self.predateurs = []
        self.objets = []
        self._generer_objets()
        genes_physiques = ("vitesse_max", "perception_radius", "tolerance_temperature",
            "tolerance_humidite", "longevite", "metabolisme", "vision_jour", "vision_nuit",
            "chronotype", "duree_repos", "lieu_repos", "couleur_peau", "nb_sommets",
            "courbure", "taille", "force", "defense", "regime_alimentaire")
        genes_sociaux = ("confiance", "curiosite", "calme", "sociabilite", "taux_apprentissage",
                         "memoire", "agressivite", "altruisme", "cohesion_tribu")
        agents_fondateurs = []
        par_tribu = self.parametres_initiaux["kiklos_par_tribu"]
        for _tribu_index in range(self.parametres_initiaux["nb_tribus"]):
            # Chaque tribu possède son propre génome fondateur : traits communs
            # au sein du groupe, mais radicalement différents d'une tribu à l'autre.
            genome_fondateur = Genome.aleatoire()
            genome_fondateur.set("chronotype", random.random())
            # Le réglage Carnivores fixe le nombre de tribus dont les fondateurs
            # ont un régime carnivore. Les autres tribus restent herbivores ou omnivores.
            if _tribu_index < self.parametres_initiaux["carnivores"]:
                genome_fondateur.set("regime_alimentaire", 0.95)
            else:
                genome_fondateur.set("regime_alimentaire", random.choice((0.10, 0.50)))
            genome_fondateur.set("nb_sommets", random.random())
            genome_fondateur.set("courbure", random.random())
            for _ in range(par_tribu):
                genes = genome_fondateur.genes.copy()
                for gene in genes_physiques:
                    ecart = 0.012 if gene not in ("couleur_peau", "nb_sommets", "courbure") else 0.004
                    genes[gene] = Genome._borne(genes[gene] + random.gauss(0.0, ecart))
                for gene in genes_sociaux:
                    genes[gene] = random.uniform(0.25, 0.95) if gene == "cohesion_tribu" else random.random()
                agents_fondateurs.append(Agent(len(agents_fondateurs), genome=Genome(genes)))
        self.agents = agents_fondateurs
        self.grille_agents = GrilleSpatiale(24.0)
        self.grille_agents.reconstruire(self.agents)
        self.prochain_agent_id = len(self.agents)
        self._initialisation_en_cours = True
        self.faune = Faune(
            self,
            nb_herbivores=self.parametres_initiaux["herbivores"],
            nb_predateurs=self.parametres_initiaux["predateurs"],
        )
        self.grille_faune = GrilleSpatiale(24.0)
        self.grille_faune.reconstruire(self.faune.animaux)
        self._initialisation_en_cours = False
        self.tribus = []
        nb_tribus = self.parametres_initiaux["nb_tribus"]
        par_tribu = self.parametres_initiaux["kiklos_par_tribu"]
        for tribu_id in range(nb_tribus):
            # Emplacement aléatoire : chaque tribu s'installe où le hasard la met,
            # en évitant les obstacles et les homes déjà placés.
            home_tribu = None
            for _ in range(200):
                candidate = np.array([
                    random.uniform(80.0, WORLD_SIZE - 80.0),
                    random.uniform(80.0, WORLD_SIZE - 80.0),
                ], dtype=np.float32)
                if not self.position_libre(candidate, marge=20.0):
                    continue
                if any(_distance_sq(candidate, tribu_existante.home) < DISTANCE_MIN_HOMES_TRIBUS ** 2
                       for tribu_existante in self.tribus):
                    continue
                home_tribu = candidate
                break
            if home_tribu is None:
                home_tribu = np.array([
                    random.uniform(80.0, WORLD_SIZE - 80.0),
                    random.uniform(80.0, WORLD_SIZE - 80.0),
                ], dtype=np.float32)
            membres = self.agents[tribu_id * par_tribu:(tribu_id + 1) * par_tribu]
            signatures = [agent.signature_sociale() for agent in membres]
            signature = tuple(np.mean(signatures, axis=0)) if signatures else (0.5, 0.5, 0.5)
            nom_tribu = (
                self.parametres_initiaux["nom_tribu"] if tribu_id == 0 else Tribu.generer_nom(tribu_id)
            )
            teinte = random.random()
            couleur_tribu = tuple(int(canal * 255) for canal in colorsys.hsv_to_rgb(teinte, 0.62, 0.88))
            tribu = Tribu(
                tribu_id, nom=nom_tribu, couleur=couleur_tribu,
                signature=signature, home=home_tribu, home_radius=random.uniform(14.0, 22.0),
            )
            tribu.capacite = self.parametres_initiaux["capacite_tribu"]
            for agent in membres:
                tribu.accueillir(agent)
                agent.pos = tribu.home + np.array(
                    [random.uniform(-4.0, 4.0), random.uniform(-4.0, 4.0)], dtype=np.float32
                )
            self.tribus.append(tribu)
        self.tribus_par_id = {tribu.id: tribu for tribu in self.tribus}
        self.prochaine_tribu_id = len(self.tribus)
        self._dernier_essaimage_tour = -DELAI_ESSAIMAGE
        # Registre permanent : contrairement à self.agents, il conserve aussi les Kiklos morts.
        self.registre_agents = {agent.id: agent for agent in self.agents}
        self.enfants_par_parent = {}
        self.rumeurs = []
        self._priorite_recolte = {}
        self._metissages_tour = set()
        self._dernier_echange_visuel = {}
        self.logs = _JournalPersistant(2000)
        if self.logs.chemin_fichier:
            print(f"[JOURNAL GOLABIA] {self.logs.chemin_fichier}")
        elif self.logs.erreur_ecriture:
            print(f"[JOURNAL GOLABIA] impossible de créer le fichier : {self.logs.erreur_ecriture}")

    @property
    def dictionnaire_objets(self):
        """Vue agrégée pour l'interface ; la simulation consulte les registres tribaux."""
        resultat = {}
        for tribu in self.tribus:
            for obj_id, entree in tribu.dictionnaire_objets.items():
                resultat.setdefault(obj_id, entree)
        return resultat

    @property
    def dictionnaire_elements(self):
        """Vue agrégée des éléments nommés, réservée aux statistiques."""
        resultat = {}
        for tribu in self.tribus:
            for cle, entree in tribu.dictionnaire_elements.items():
                resultat.setdefault(cle, entree)
        return resultat

    @property
    def nb_zero_shot(self):
        return sum(tribu.nb_zero_shot for tribu in self.tribus)

    def _assurer_cerveau_tribu(self, tribu):
        """Initialise à la demande un modèle indépendant pour cette tribu."""
        if tribu.cerveau is None:
            tribu.cerveau = VisionLanguageBrain(VOCAB_SIZE)
            tribu.optimizer = torch.optim.Adam(tribu.cerveau.parameters(), lr=0.008)
        return tribu.cerveau

    def tenter_reproduction(self):
        """Crée au plus un enfant par tour, par croisement ou mutation asexuée."""
        if POPULATION_MAX is not None and len(self.agents) >= POPULATION_MAX:
            return None

        eligibles = [
            agent for agent in self.agents
            if agent.est_vivant()
            and agent.mode == "REPOS"
            and _distance_sq(agent.pos, agent.home_pos) <= agent.home_radius ** 2
            and agent.age >= AGE_REPRODUCTION_MIN
            and agent.energie >= ENERGIE_REPRODUCTION_MIN
            and agent.cooldown_reproduction <= 0
        ]
        eligibles.sort(key=lambda agent: (-agent.energie, agent.id))
        parents = ()
        if len(eligibles) >= 2:
            paires_intertribales = [
                (a, b) for index, a in enumerate(eligibles)
                for b in eligibles[index + 1:]
                if a.tribu_id != b.tribu_id
                and _distance_sq(a.home_pos, b.home_pos) <= DISTANCE_RENCONTRE_INTERTRIBALE ** 2
                and (a.genome.get("sociabilite") + b.genome.get("sociabilite")) / 2.0
                    >= SEUIL_SOCIABILITE_METISSAGE
            ]
            if paires_intertribales:
                parent_a, parent_b = max(
                    paires_intertribales,
                    key=lambda paire: (
                        paire[0].genome.get("sociabilite") + paire[1].genome.get("sociabilite"),
                        paire[0].energie + paire[1].energie,
                        -paire[0].id,
                        -paire[1].id,
                    ),
                )
            else:
                parent_a, parent_b = eligibles[:2]
            genome = crossover(parent_a.genome, parent_b.genome)
            genome = muter(genome, taux=TAUX_MUTATION, amplitude=AMPLITUDE_MUTATION)
            parents = (parent_a, parent_b)
            cout_parent = COUT_REPRODUCTION_PARENT
            methode = "croisement"
        elif eligibles and eligibles[0].age >= AGE_REPRODUCTION_ASSEXUEE and eligibles[0].energie >= ENERGIE_REPRODUCTION_ASSEXUEE:
            parent_a = eligibles[0]
            genome = muter(parent_a.genome, taux=TAUX_MUTATION, amplitude=AMPLITUDE_MUTATION)
            parents = (parent_a,)
            cout_parent = COUT_REPRODUCTION_ASSEXUEE
            methode = "mutation seule"
        else:
            return None

        for parent in parents:
            parent.energie = max(0.0, parent.energie - cout_parent)
            parent.cooldown_reproduction = DELAI_REPRODUCTION
        generation = max(parent.generation for parent in parents) + 1
        # Toute naissance a lieu au centre du Home transmis par le parent.
        # Un décalage aléatoire pouvait placer l'enfant hors du disque, sans
        # trajet de retour ni capacité à rejoindre le bon foyer.
        position = parent_a.home_pos.copy()
        enfant = Agent(
            self.prochain_agent_id,
            genome=genome,
            pos=position,
            generation=generation,
            parents=tuple(parent.id for parent in parents),
        )
        self.prochain_agent_id += 1
        self.agents.append(enfant)
        self.registre_agents[enfant.id] = enfant
        for parent_id in enfant.parents:
            self.enfants_par_parent.setdefault(parent_id, set()).add(enfant.id)
        # La mère (premier parent) transmet sa tribu, même en cas de métissage :
        # l'enfant naît ainsi membre de la tribu maternelle.
        tribu_parent = parents[0]
        tribu = self._tribu_par_id(tribu_parent.tribu_id, self.tribus[0])
        tribu.accueillir(enfant)
        noms_parents = " + ".join(str(parent.id + 1) for parent in parents)
        self.logs.append(
            f"[T{self.tour}] Naissance kiklos {enfant.id + 1} (G{generation}, {methode}, parents {noms_parents})"
        )
        return enfant

    def _tribu_par_id(self, tribu_id, default=None):
        """Accès O(1), avec resynchronisation si une tribu est ajoutée directement."""
        tribu = self.tribus_par_id.get(tribu_id)
        if tribu is None:
            tribu = next((item for item in self.tribus if item.id == tribu_id), None)
            if tribu is not None:
                self.tribus_par_id[tribu_id] = tribu
        return tribu if tribu is not None else default

    def compter_kiklos_vivants(self, tribu_id=None):
        """Compte exclusivement les Kiklos encore vivants, globalement ou par tribu."""
        return sum(
            1 for agent in self.agents
            if agent.est_vivant() and (tribu_id is None or agent.tribu_id == tribu_id)
        )

    def compter_tribus_vivantes(self):
        """Compte les tribus possédant au moins un Kiklos vivant."""
        tribus_connues = {tribu.id for tribu in self.tribus}
        return len({
            agent.tribu_id for agent in self.agents
            if agent.est_vivant() and agent.tribu_id in tribus_connues
        })

    def compter_kiklos_total(self, tribu_id=None):
        """Compte les Kiklos connus du registre, y compris les morts, par appartenance actuelle/historique."""
        registre = getattr(self, "registre_agents", {})
        if tribu_id is None:
            return len(registre)
        tribu = self._tribu_par_id(tribu_id)
        return len(getattr(tribu, "membres_historiques", ())) if tribu else 0

    def _constater_deces(self, agent, agents_morts):
        """Classe la mort : vieillesse, faim (énergie épuisée) ou blessures (santé = 0)."""
        tribu = self._tribu_par_id(agent.tribu_id)
        if agent.age >= agent.longevite:
            self.morts_naturels += 1
            if tribu:
                tribu.morts_naturels += 1
            cause = "naturellement (vieillesse)"
        elif agent.energie <= 0.0:
            self.morts_famine += 1
            if tribu:
                tribu.morts_famine += 1
            cause = "de faim"
        else:
            self.morts_sante += 1
            if tribu:
                tribu.morts_sante += 1
            cause = "de blessures (santé = 0)"
        agents_morts.append(agent)
        nom_tribu = tribu.nom if tribu else f"tribu_id={agent.tribu_id}"
        cause_detaillee = cause
        if agent.age < agent.longevite and agent.energie > 0.0 and agent.sante <= 0.0:
            cause_detaillee = f"santé épuisée ({agent.derniere_cause_sante or 'cause non identifiée'})"
        x, y = float(agent.pos[0]), float(agent.pos[1])
        self.logs.append(
            f"[T{self.tour}] DÉCÈS | Kiklos={agent.id + 1} | tribu={nom_tribu} "
            f"| cause={cause_detaillee} | âge={agent.age}/{agent.longevite} "
            f"| énergie={agent.energie:.2f} | santé={agent.sante:.2f} "
            f"| position=({x:.2f},{y:.2f}) | dernier_dégât={agent.derniere_cause_sante or 'aucun'} "
            f"| tour_dernier_dégât={agent.derniere_cause_sante_tour or 'inconnu'}"
        )

    def zone_at(self, pos):
        """Zone contenant la position (polygone), sinon la plus proche."""
        for zone in self.zones:
            if zone.contient(pos):
                return zone
        return min(self.zones, key=lambda z: _distance_sq(pos, z.centre))

    def luminosite(self):
        """Luminosité L(t) continue : 0 (nuit noire) à 1 (plein jour), transitions douces."""
        p = (self.tour % DUREE_CYCLE_JOURNUIT) / DUREE_CYCLE_JOURNUIT
        jf, a = FRACTION_JOUR, AUBE_CREPUSCULE
        if p < a:
            return p / a
        if p < jf - a:
            return 1.0
        if p < jf:
            return 1.0 - (p - (jf - a)) / a
        return 0.0

    def _assurer_grilles_a_jour(self):
        """Synchronise les index pour les appels directs hors de Monde.step()."""
        if self._dans_step or self._initialisation_en_cours:
            return
        self.grille_agents.reconstruire(self.agents)
        self.grille_plantes.reconstruire(self.plantes)
        self.grille_obstacles.reconstruire(self.obstacles)
        if hasattr(self, "faune") and hasattr(self, "grille_faune"):
            self.grille_faune.reconstruire(self.faune.animaux)
            if hasattr(self.faune, "_herbivores"):
                self.faune._herbivores = [a for a in self.faune.animaux if not a.carnivore]
                self.faune._predateurs = [a for a in self.faune.animaux if a.carnivore]

    def position_libre(self, pos, marge=0.0):
        """False si la position tombe dans un obstacle voisin de la cellule."""
        self._assurer_grilles_a_jour()
        rayon_max = max((ob.rayon for ob in self.obstacles), default=0.0) + float(marge)
        obstacles = self.grille_obstacles.proches(pos, rayon_max)
        return not any(ob.contient(pos, marge) for ob in obstacles)

    def plantes_les_plus_proches(self, pos):
        """Retourne les plantes à la distance minimale, sans parcourir la flore entière."""
        self._assurer_grilles_a_jour()
        rayon = 24.0
        while rayon <= WORLD_SIZE * 2.0:
            candidates = [
                plante for plante in self.grille_plantes.proches(pos, rayon)
                if plante.actualiser_disponibilite()
                and _distance_sq(plante.pos, pos) <= rayon ** 2
            ]
            if candidates:
                return candidates
            rayon *= 2.0
        return []

    def ajouter_plante(self, pos):
        """Ajoute une plante à la position demandée si le terrain est libre."""
        position = np.clip(np.asarray(pos, dtype=np.float32), 5.0, WORLD_SIZE - 5.0)
        if not self.position_libre(position, marge=2.0):
            return None
        zone = self.zone_at(position)
        humidite = float(np.clip(zone.humidite, 0.0, 1.0))
        couleur = (
            int(35 + 20 * humidite),
            int(115 + 85 * humidite),
            int(45 + 20 * (1.0 - humidite)),
        )
        plante = Plante(
            f"PLANTE_{self.prochain_id_plante}",
            position,
            zone.id,
            taux_croissance=CROISSANCE_PLANTE_BASE,
            couleur=couleur,
        )
        self.prochain_id_plante += 1
        self.plantes.append(plante)
        self.grille_plantes.ajouter(plante, plante.pos)
        return plante

    def ajouter_obstacle(self, pos):
        """Ajoute un obstacle à la position du clic, sans chevauchement."""
        position = np.clip(np.asarray(pos, dtype=np.float32), 8.0, WORLD_SIZE - 8.0)
        if any(_distance_sq(position, tribu.home) < (tribu.home_radius + 10.0) ** 2
               for tribu in self.tribus):
            return None
        rayon = random.uniform(OBSTACLE_RAYON_MIN, OBSTACLE_RAYON_MAX)
        if any(_distance_sq(position, ob.pos) < (rayon + ob.rayon + 2.0) ** 2
               for ob in self.obstacles):
            return None
        obstacle_id = max((ob.id for ob in self.obstacles), default=-1) + 1
        obstacle = Obstacle(obstacle_id, position, rayon, random.choice(OBSTACLE_TYPES))
        self.obstacles.append(obstacle)
        self.grille_obstacles.ajouter(obstacle, obstacle.pos)
        return obstacle

    def ajouter_nouvelle_tribu(self, pos, nombre_fondateurs=3, home_radius=None, genes_fondateurs=None, couleur=None):
        """Crée une tribu indépendante avec un petit groupe aux traits aléatoires."""
        position = np.clip(np.asarray(pos, dtype=np.float32), 12.0, WORLD_SIZE - 12.0)
        if not self.position_libre(position, marge=HOME_RADIUS):
            return None
        if (any(_distance_sq(position, tribu.home) < DISTANCE_MIN_HOMES_TRIBUS ** 2
                for tribu in self.tribus)
                or self.compter_tribus_vivantes() >= 20):
            return None
        if couleur is None:
            hue = random.random()
            rgb = colorsys.hsv_to_rgb(hue, 0.62, 0.88)
            couleur = tuple(int(channel * 255) for channel in rgb)
        else:
            couleur = tuple(max(0, min(255, int(channel))) for channel in couleur)
        rayon_home = float(home_radius) if home_radius is not None else random.uniform(14.0, 22.0)
        tribu = Tribu(self.prochaine_tribu_id, couleur=couleur, home=position,
                      home_radius=rayon_home,
                      signature=tuple(random.random() for _ in range(3)))
        self.prochaine_tribu_id += 1
        tribu.capacite = CAPACITE_TRIBU
        genome_fondateur = self.agents[0].genome if self.agents else Genome.aleatoire()
        genes_fondateurs = dict(genes_fondateurs or {})
        genes_inconnus = set(genes_fondateurs) - set(genome_fondateur.genes)
        if genes_inconnus:
            raise ValueError(f"Gènes fondateurs inconnus : {', '.join(sorted(genes_inconnus))}")
        genes_physiques = ("vitesse_max", "perception_radius", "tolerance_temperature",
            "tolerance_humidite", "longevite", "metabolisme", "vision_jour", "vision_nuit",
            "chronotype", "duree_repos", "lieu_repos", "couleur_peau", "nb_sommets",
            "courbure", "taille", "force", "defense", "regime_alimentaire")
        genes_sociaux = ("confiance", "curiosite", "calme", "sociabilite", "taux_apprentissage",
                         "memoire", "agressivite", "altruisme", "cohesion_tribu")
        for _ in range(max(2, int(nombre_fondateurs))):
            genes = genome_fondateur.genes.copy()
            genes.update({name: Genome._borne(value) for name, value in genes_fondateurs.items()})
            for gene in genes_physiques:
                if gene not in genes_fondateurs:
                    ecart = 0.012 if gene not in ("couleur_peau", "nb_sommets", "courbure") else 0.004
                    genes[gene] = Genome._borne(genes[gene] + random.gauss(0.0, ecart))
            if "nb_sommets" not in genes_fondateurs:
                genes["nb_sommets"] = 1.0
            if "courbure" not in genes_fondateurs:
                genes["courbure"] = 1.0
            for gene in genes_sociaux:
                if gene not in genes_fondateurs:
                    genes[gene] = random.uniform(0.25, 0.95) if gene == "cohesion_tribu" else random.random()
            agent = Agent(self.prochain_agent_id, genome=Genome(genes), pos=position)
            self.prochain_agent_id += 1
            self.agents.append(agent)
            self.registre_agents[agent.id] = agent
            tribu.accueillir(agent)
        signatures = [agent.signature_sociale() for agent in self.agents if agent.tribu_id == tribu.id]
        if signatures:
            tribu.signature = tuple(np.mean(signatures, axis=0))
        self.tribus.append(tribu)
        self.tribus_par_id[tribu.id] = tribu
        self.logs.append(f"[T{self.tour}] Nouvelle tribu créée : {tribu.nom}")
        return tribu

    def predateur_percu(self, agent):
        """Détecte un prédateur proche sans confondre les objets d'apprentissage avec une menace."""
        predateurs = list(self.predateurs) + list(self.faune.predateurs)
        for predateur in predateurs:
            position = getattr(predateur, "pos", None)
            if position is None:
                continue
            if _distance_sq(agent.pos, position) <= RAYON_PERCEPTION_PREDATEUR ** 2:
                return True
        return False

    def _generer_objets(self):
        palette = list(PALETTE_OBJETS)
        formes_keys = list(FORMES_BASE.keys())
        mouv_keys = list(MOUVEMENTS_BASE.keys())
        depl_keys = list(DEPLACEMENTS_BASE.keys())
        for i in range(NUM_OBJECTS):
            while True:
                pos = np.array([
                    random.uniform(12.0, WORLD_SIZE - 12.0),
                    random.uniform(12.0, WORLD_SIZE - 12.0)
                ], dtype=np.float32)
                if _distance_sq(pos, HOME_POS) > 22.0 ** 2:
                    # Spawn biaisé : les zones fertiles accueillent plus d'objets.
                    if random.random() < 0.25 + 0.75 * self.zone_at(pos).fertilite:
                        break
            f_nom = formes_keys[i % len(formes_keys)]
            c_nom, c_rgb = palette[i % len(palette)]
            t_nom = ("tres_petit", "petit", "moyen", "grand", "tres_grand")[i % 5]
            t_val = TAILLES_OBJETS[t_nom]
            m_nom = mouv_keys[i % len(mouv_keys)]
            d_nom = depl_keys[i % len(depl_keys)]
            vitesse_carte = 0.0 if d_nom == "immobile" else (1.8 if d_nom == "lent" else 5.2)
            angle = random.uniform(0, 2 * math.pi)
            vel = np.array([math.cos(angle), math.sin(angle)], dtype=np.float32) * vitesse_carte
            capteur = (
                forme_sensorielle(f_nom) + c_rgb + [t_val] + [MOUVEMENTS_BASE[m_nom]] + [DEPLACEMENTS_BASE[d_nom]]
            )
            self.objets.append({
                "id": f"OBJ_{i+1}",
                "pos": pos,
                "pos_base": pos.copy(),
                "vel": vel,
                "phase": random.uniform(0, 2 * math.pi),
                "attributs": (f_nom, c_nom, t_nom, m_nom, d_nom),
                "capteur": capteur,
                "rgb": c_rgb,
            })

    def ajouter_objet(self, pos=None, attributs=None):
        """Ajoute un objet avec des attributs choisis ou aléatoires."""
        palette = list(PALETTE_OBJETS)
        if pos is None:
            while True:
                pos = np.array([
                    random.uniform(12.0, WORLD_SIZE - 12.0),
                    random.uniform(12.0, WORLD_SIZE - 12.0),
                ], dtype=np.float32)
                if _distance_sq(pos, HOME_POS) > 22.0 ** 2:
                    if random.random() < 0.25 + 0.75 * self.zone_at(pos).fertilite:
                        break
        else:
            pos = np.clip(np.asarray(pos, dtype=np.float32), 8.0, WORLD_SIZE - 8.0)

        attributs = attributs or {}
        formes = list(FORMES_BASE)
        mouvements = list(MOUVEMENTS_BASE)
        deplacements = list(DEPLACEMENTS_BASE)
        f_nom = attributs.get("forme") or random.choice(formes)
        couleurs_disponibles = {nom: rgb for nom, rgb in palette}
        c_nom = attributs.get("couleur")
        if c_nom not in couleurs_disponibles:
            c_nom, c_rgb = random.choice(palette)
        else:
            c_rgb = couleurs_disponibles[c_nom]
        t_nom = attributs.get("taille") or random.choice(list(TAILLES_OBJETS))
        if t_nom not in TAILLES_OBJETS:
            raise ValueError(f"Taille d'objet inconnue : {t_nom}")
        t_val = TAILLES_OBJETS[t_nom]
        m_nom = attributs.get("mouvement") or random.choice(mouvements)
        d_nom = attributs.get("deplacement") or random.choice(deplacements)
        vitesse = 0.0 if d_nom == "immobile" else (1.8 if d_nom == "lent" else 5.2)
        angle = random.uniform(0, 2 * math.pi)
        vel = np.array([math.cos(angle), math.sin(angle)], dtype=np.float32) * vitesse
        capteur = (
            forme_sensorielle(f_nom) + c_rgb + [t_val]
            + [MOUVEMENTS_BASE[m_nom]] + [DEPLACEMENTS_BASE[d_nom]]
        )
        prochains_ids = [
            int(obj["id"].split("_")[1])
            for obj in self.objets
            if obj["id"].startswith("OBJ_") and obj["id"].split("_")[1].isdigit()
        ]
        obj_id = f"OBJ_{max(prochains_ids, default=0) + 1}"
        nouvel_objet = {
            "id": obj_id,
            "pos": pos.copy(),
            "pos_base": pos.copy(),
            "vel": vel,
            "phase": random.uniform(0, 2 * math.pi),
            "attributs": (f_nom, c_nom, t_nom, m_nom, d_nom),
            "capteur": capteur,
            "rgb": c_rgb,
        }
        self.objets.append(nouvel_objet)
        return obj_id

    def supprimer_objet(self, obj_id):
        """Supprime un objet et les connaissances qui lui sont associées."""
        objet_present = any(obj["id"] == obj_id for obj in self.objets)
        if not objet_present:
            return False
        self.objets = [obj for obj in self.objets if obj["id"] != obj_id]
        for tribu in self.tribus:
            tribu.dictionnaire_objets.pop(obj_id, None)
        self.rumeurs = [r for r in self.rumeurs if r["obj_id"] != obj_id]
        for agent in self.agents:
            if agent.cible_rumeur and agent.cible_rumeur.get("obj_id") == obj_id:
                agent.cible_rumeur = None
                agent.trajet_planifie = []
                agent.mode = "RETOUR"
            if agent.decouverte and agent.decouverte[0] == obj_id:
                agent.decouverte = None
        return True

    def mettre_a_jour_objets(self):
        for obj in self.objets:
            _, _, _, m_nom, d_nom = obj["attributs"]
            if d_nom != "immobile":
                nouvelle_pos = obj["pos"] + obj["vel"]
                for axis in range(2):
                    if nouvelle_pos[axis] < 8.0 or nouvelle_pos[axis] > WORLD_SIZE - 8.0:
                        obj["vel"][axis] *= -1.0
                if _distance_sq(nouvelle_pos, HOME_POS) < 16.0 ** 2:
                    obj["vel"] *= -1.0
                if not self.position_libre(nouvelle_pos):
                    # Obstacle infranchissable : demi-tour.
                    obj["vel"] *= -1.0
                    nouvelle_pos = obj["pos"] + obj["vel"]
                obj["pos"] = np.clip(obj["pos"] + obj["vel"], 8.0, WORLD_SIZE - 8.0)
            elif m_nom != "statique":
                amp = 0.8 if m_nom == "oscille" else 1.8
                freq = 0.5 if m_nom == "oscille" else 1.4
                obj["phase"] += freq
                obj["pos"] = obj["pos_base"] + np.array([math.cos(obj["phase"]), math.sin(obj["phase"])]) * amp

    def mettre_a_jour_flore(self):
        """Fait pousser la flore en fonction du climat et de la lumière."""
        lumiere = self.luminosite()
        for plante in self.plantes:
            zone = self.zones_par_id.get(plante.zone_id)
            if zone is None:
                zone = self.zone_at(plante.pos)
                plante.zone_id = zone.id
            plante.mettre_a_jour(zone, lumiere)

    def recolter_plante(self, agent, plante):
        """Transfère une récolte entière, sans petits prélèvements opportunistes."""
        gagnant = self._priorite_recolte.get(plante.id)
        if gagnant is not None and gagnant != agent.id:
            return 0.0
        if agent.genome.get("regime_alimentaire") >= SEUIL_REGIME_CARNIVORE:
            return 0.0
        if not plante.actualiser_disponibilite():
            return 0.0

        capacite = max(0.0, ENERGIE_MAX - agent.energie)
        disponible = max(0.0, plante.energie - ENERGIE_MIN_PLANTE)
        quantite = min(capacite, disponible)
        # À 50 d'énergie, 40 sont disponibles. Si le Kiklos ne peut pas
        # absorber au moins 40, il laisse la plante intacte.
        if quantite < RECOLTE_MIN_KIKLOS:
            return 0.0

        gain = plante.recolter(quantite)
        if gain <= 0.0:
            return 0.0
        agent.energie = float(np.clip(agent.energie + gain, 0.0, ENERGIE_MAX))
        self.logs.append(
            f"[T{self.tour}] Kiklos {agent.id + 1} récolte {gain:.1f} énergie ({plante.id})"
        )
        return gain

    def seuils_adaptatifs(self, tribu=None):
        prototypes = tribu.prototypes_sensoriels if tribu is not None else ()
        if len(prototypes) < 2:
            return {"forme": 0.25, "couleur": 0.32, "taille": 0.25, "mouv": 0.22, "depl": 0.22}
        mat = np.array(prototypes, dtype=np.float32)
        std_f = float(np.std(mat[:, :2]))
        std_c = float(np.mean(np.std(mat[:, 2:5], axis=0)))
        std_t = float(np.std(mat[:, 5]))
        std_m = float(np.std(mat[:, 6]))
        std_d = float(np.std(mat[:, 7]))
        return {
            "forme": float(np.clip(0.55 * std_f, 0.08, 0.30)),
            "couleur": float(np.clip(0.55 * std_c, 0.12, 0.42)),
            "taille":  float(np.clip(0.55 * std_t, 0.12, 0.30)),
            "mouv":    float(np.clip(0.55 * std_m, 0.12, 0.28)),
            "depl":    float(np.clip(0.55 * std_d, 0.12, 0.28)),
        }

    def tous_mots_valides(self, tribu=None):
        mots = set()
        registres = (
            [tribu.dictionnaire_objets] if tribu is not None
            else [item.dictionnaire_objets for item in self.tribus]
        )
        for registre in registres:
            for entree in registre.values():
                mots.update(entree.get("mots", ()))
        return mots

    def nouveau_mot_2_lettres(self, tribu=None):
        utilises = {mot.lower() for mot in self.tous_mots_valides(tribu)}
        if tribu is not None:
            for entrees in tribu.lexique.values():
                for valeur in entrees.values():
                    utilises.update(mot.lower() for mot in str(valeur).split())
        membres = tribu.membres if tribu is not None else set()
        for rumeur in self.rumeurs:
            connus = rumeur.get("connue_par", {rumeur.get("auteur")})
            if tribu is None or connus.intersection(membres):
                utilises.update(mot.lower() for mot in rumeur["mots"])
        while True:
            mot = random.choice(TWO_LETTERS_LOW)
            if mot not in utilises:
                return mot

    def composer_phrase_5_mots(self, capteur_vec, references=None, tribu=None):
        if tribu is not None:
            tribu.prototypes_sensoriels.append(capteur_vec)
            cles = tribu.categoriser_perception(capteur_vec, observer=True)
            mots = []
            for categorie, cle in zip(
                ("forme", "couleur", "taille", "mouvement", "deplacement"), cles
            ):
                mot = tribu.lexique.get(categorie, {}).get(cle)
                if mot is None:
                    mot = self.nouveau_mot_2_lettres(tribu)
                    tribu.apprendre(categorie, cle, mot)
                mots.append(mot)
            return mots

        seuils = self.seuils_adaptatifs(None)
        v = np.array(capteur_vec, dtype=np.float32)
        mots = [None, None, None, None, None]
        for ref in references or ():
            r = np.array(ref["capteur"], dtype=np.float32)
            m_ref = ref["mots"]
            if mots[0] is None and _distance_generale(v[:2], r[:2]) <= seuils["forme"]:
                mots[0] = m_ref[0]
            if mots[1] is None and _distance_generale(v[2:5], r[2:5]) <= seuils["couleur"]:
                mots[1] = m_ref[1]
            if mots[2] is None and abs(v[5] - r[5]) <= seuils["taille"]:
                mots[2] = m_ref[2]
            if mots[3] is None and abs(v[6] - r[6]) <= seuils["mouv"]:
                mots[3] = m_ref[3]
            if mots[4] is None and abs(v[7] - r[7]) <= seuils["depl"]:
                mots[4] = m_ref[4]
        for idx in range(5):
            if mots[idx] is None:
                mots[idx] = self.nouveau_mot_2_lettres()
        return mots

    def enregistrer_apprentissage(self, mots_maj, capteur_vec, chemin_aller, agent=None,
                                  attributs=None, origine="appris"):
        retour = [INVERSE_DIR[d] for d in reversed(chemin_aller)]
        phrase_nav = ["ALLER"] + mots_maj + ["HOME"] + chemin_aller + ["VOIR"] + mots_maj + ["RETOUR"] + retour + ["HOME", "EOS"]
        if agent is None:
            return
        tribu = self._tribu_par_id(agent.tribu_id)
        if tribu is not None and attributs:
            cles = tribu.categoriser_perception(capteur_vec, observer=False)
            for categorie, cle, mot in zip(
                ("forme", "couleur", "taille", "mouvement", "deplacement"),
                cles, mots_maj,
            ):
                mot_local = tribu.lexique.get(categorie, {}).get(cle, str(mot))
                entrees = agent.lexique_personnel.setdefault(categorie, {})
                entree = entrees.get(cle)
                if entree is None:
                    mode_acquisition = (
                        "transmission" if origine == "transmis"
                        else "observation_individu_etranger"
                        if origine == "rencontre intertribale"
                        else "observation_directe"
                        if origine == "observation directe"
                        else "apprentissage"
                    )
                    entrees[cle] = {
                        "mot": mot_local,
                        "origine": str(origine),
                        "mode_acquisition": mode_acquisition,
                        "source_information": (
                            "tribu_etrangere" if origine == "transmis"
                            else "individu_etranger"
                            if origine == "rencontre intertribale"
                            else "environnement"
                        ),
                        "observateur_id": agent.id,
                        "rencontres": 1,
                        "maitrise": 0.25,
                    }
                else:
                    entree["mot"] = mot_local
                    entree["origine"] = str(origine)
                    entree["mode_acquisition"] = (
                        "transmission" if origine == "transmis"
                        else "observation_individu_etranger"
                        if origine == "rencontre intertribale"
                        else "observation_directe"
                        if origine == "observation directe"
                        else "apprentissage"
                    )
                    entree["rencontres"] = int(entree.get("rencontres", 1)) + 1
                    entree["maitrise"] = min(
                        1.0, float(entree.get("maitrise", 0.25)) + 0.25
                    )
        if tribu is not None:
            tribu.enregistrer_memoire(
                capteur_vec, mots_maj, phrase_nav if chemin_aller else []
            )

    def _echanger_une_connaissance_visuelle(self, source, destination):
        """Transmet un seul objet connu lors d'un contact ; le cerveau reste propre à chaque tribu."""
        for obj_id, entree in sorted(source.dictionnaire_objets.items()):
            if obj_id in destination.dictionnaire_objets:
                continue
            capteur = list(entree.get("capteur", ()))
            cles = destination.categoriser_perception(capteur, observer=True)
            mots_locaux = []
            for categorie, cle in zip(
                ("forme", "couleur", "taille", "mouvement", "deplacement"), cles
            ):
                mot = destination.lexique.get(categorie, {}).get(cle)
                if mot is None:
                    mot = self.nouveau_mot_2_lettres(destination)
                    destination.apprendre(categorie, cle, mot)
                mots_locaux.append(mot)
            copie = {
                "mots": mots_locaux,
                "capteur": capteur,
                "humain": entree.get("humain", ""),
            }
            destination.dictionnaire_objets[obj_id] = copie
            destination.enregistrer_memoire(copie["capteur"], copie["mots"], [])
            self.logs.append(
                f"[T{self.tour}] Échange visuel : {source.nom} transmet {obj_id} à {destination.nom}"
            )
            return True
        return False

    def _echanger_lexiques(self):
        self._assurer_grilles_a_jour()
        """Les rencontres diffusent lexiques et rumeurs, et favorisent les liens inter-tribaux."""
        for index, premier in enumerate(self.agents):
            if not premier.est_vivant():
                continue
            seconds = sorted(
                (second for second in self.grille_agents.proches(
                    premier.pos, DISTANCE_RENCONTRE_INTERTRIBALE
                ) if second.id > premier.id and second.est_vivant()),
                key=lambda second: second.id,
            )
            for second in seconds:
                if _distance_sq(premier.pos, second.pos) > DISTANCE_RENCONTRE_INTERTRIBALE ** 2:
                    continue
                intertribale = premier.tribu_id != second.tribu_id
                if intertribale:
                    self._nommer_kiklos_etranger(premier, second)
                    self._nommer_kiklos_etranger(second, premier)
                    tribu_a = self._tribu_par_id(premier.tribu_id)
                    tribu_b = self._tribu_par_id(second.tribu_id)
                    if tribu_a and tribu_b:
                        avant_a = sum(len(v) for v in tribu_a.lexique.values())
                        avant_b = sum(len(v) for v in tribu_b.lexique.values())
                        tribu_a.partager_avec(tribu_b)
                        tribu_b.partager_avec(tribu_a)
                        # Évite de vider les registres en quelques tours si les mêmes
                        # individus restent côte à côte : un échange par paire/20 tours.
                        paire_tribus = tuple(sorted((tribu_a.id, tribu_b.id)))
                        dernier_echange = self._dernier_echange_visuel.get(
                            paire_tribus, -DELAI_ECHANGE_VISUEL
                        )
                        if self.tour - dernier_echange >= DELAI_ECHANGE_VISUEL:
                            echange_a = self._echanger_une_connaissance_visuelle(tribu_a, tribu_b)
                            echange_b = self._echanger_une_connaissance_visuelle(tribu_b, tribu_a)
                            if echange_a or echange_b:
                                self._dernier_echange_visuel[paire_tribus] = self.tour
                        apres_a = sum(len(v) for v in tribu_a.lexique.values())
                        apres_b = sum(len(v) for v in tribu_b.lexique.values())
                        if apres_a > avant_a or apres_b > avant_b:
                            self.logs.append(
                                f"[T{self.tour}] Rencontre culturelle : {tribu_a.nom} ↔ {tribu_b.nom}"
                            )
                for rumeur in self.rumeurs:
                    connus = rumeur.setdefault("connue_par", {rumeur.get("auteur")})
                    if premier.id in connus and second.id not in connus:
                        connus.add(second.id)
                        second.rumeurs_connues.add(rumeur["obj_id"])
                        self.logs.append(
                            f"[T{self.tour}] Rumeur {rumeur['obj_id']} transmise de Ag.{premier.id + 1} à Ag.{second.id + 1}"
                        )
                    elif second.id in connus and premier.id not in connus:
                        connus.add(premier.id)
                        premier.rumeurs_connues.add(rumeur["obj_id"])
                        self.logs.append(
                            f"[T{self.tour}] Rumeur {rumeur['obj_id']} transmise de Ag.{second.id + 1} à Ag.{premier.id + 1}"
                        )
                premier.emotions.sociabilite = min(1.0, premier.emotions.sociabilite + 0.002)
                second.emotions.sociabilite = min(1.0, second.emotions.sociabilite + 0.002)
                if intertribale:
                    self._tenter_metissage_intertribal(premier, second)

    def _tenter_metissage_intertribal(self, parent_a, parent_b):
        """Une rencontre fertile peut produire une descendance issue de deux tribus."""
        paire = tuple(sorted((parent_a.id, parent_b.id)))
        if paire in self._metissages_tour or (POPULATION_MAX is not None and len(self.agents) >= POPULATION_MAX):
            return None
        if parent_a.tribu_id == parent_b.tribu_id:
            return None
        if any(
            not agent.est_vivant()
            or agent.age < AGE_REPRODUCTION_MIN
            or agent.energie < ENERGIE_REPRODUCTION_MIN
            or agent.cooldown_reproduction > 0
            for agent in (parent_a, parent_b)
        ):
            return None
        sociabilite = (
            parent_a.genome.get("sociabilite") + parent_b.genome.get("sociabilite")
        ) / 2.0
        if sociabilite < SEUIL_SOCIABILITE_METISSAGE:
            return None
        genome = muter(crossover(parent_a.genome, parent_b.genome),
                       taux=TAUX_MUTATION, amplitude=AMPLITUDE_MUTATION)
        for parent in (parent_a, parent_b):
            parent.energie = max(0.0, parent.energie - COUT_REPRODUCTION_PARENT)
            parent.cooldown_reproduction = DELAI_REPRODUCTION
        parent_social = max(
            (parent_a, parent_b),
            key=lambda parent: parent.genome.get("cohesion_tribu"),
        )
        tribu = self._tribu_par_id(parent_social.tribu_id)
        # L'enfant rejoint directement le Home de la tribu qu'il hérite.
        position = tribu.home.copy() if tribu is not None else parent_social.home_pos.copy()
        enfant = Agent(
            self.prochain_agent_id,
            genome=genome,
            pos=position,
            generation=max(parent_a.generation, parent_b.generation) + 1,
            parents=(parent_a.id, parent_b.id),
        )
        self.prochain_agent_id += 1
        self.agents.append(enfant)
        self.registre_agents[enfant.id] = enfant
        for parent_id in enfant.parents:
            self.enfants_par_parent.setdefault(parent_id, set()).add(enfant.id)
        if tribu is not None:
            tribu.accueillir(enfant)
        self._metissages_tour.add(paire)
        self.logs.append(
            f"[T{self.tour}] Métissage inter-tribal : naissance Ag.{enfant.id + 1} "
            f"(parents {parent_a.id + 1} × {parent_b.id + 1})"
        )
        return enfant

    def _resoudre_competitions_ressources(self):
        self._assurer_grilles_a_jour()
        """Désigne un dominant par plante disputée et rend le conflit coûteux."""
        self._priorite_recolte = {}
        for plante in self.plantes:
            # Seuls les Kiklos capables de consommer des plantes participent
            # à la compétition. Un carnivore ne doit jamais réserver une plante
            # puis empêcher un végétarien de la récolter.
            if not plante.actualiser_disponibilite():
                continue
            candidats = [
                agent for agent in self.grille_agents.proches(plante.pos, DISTANCE_RECOLTE + 2.0)
                if agent.est_vivant()
                and agent.genome.get("regime_alimentaire") < SEUIL_REGIME_CARNIVORE
                and ENERGIE_MAX - agent.energie >= RECOLTE_MIN_KIKLOS
                and _distance_sq(agent.pos, plante.pos) <= (DISTANCE_RECOLTE + 2.0) ** 2
            ]
            if len(candidats) < 2:
                continue
            candidats.sort(key=lambda agent: (
                agent.energie - 8.0 * agent.genome.get("agressivite"),
                -agent.genome.get("force"),
                agent.id,
            ))
            gagnant = candidats[0]
            self._priorite_recolte[plante.id] = gagnant.id
            for perdant in candidats[1:]:
                perdant.energie = max(0.0, perdant.energie - COUT_CONFLIT_RESSOURCE)
                perdant.emotions.calme = max(0.0, perdant.emotions.calme - 0.01)
            self.logs.append(
                f"[T{self.tour}] Compétition pour {plante.id} : Ag.{gagnant.id + 1} prend l'avantage"
            )

    def _fonder_nouveaux_homes(self):
        """Essaime lorsqu'une tribu dépasse le seuil de densité de son Home."""
        if (self.compter_tribus_vivantes() >= 20
                or self.tour - self._dernier_essaimage_tour < DELAI_ESSAIMAGE):
            return
        for tribu_origine in self.tribus:
            vivants = [agent for agent in self.agents
                       if agent.tribu_id == tribu_origine.id and agent.est_vivant()]
            if not vivants or tribu_origine.densite() < SEUIL_DENSITE_TRIBU:
                continue
            candidats = [
                agent for agent in vivants
                if agent.mode in ("EXPLORE", "RETOUR")
                and _distance_sq(agent.pos, tribu_origine.home) >=
                    max(DISTANCE_FONDATION_HOME, tribu_origine.home_radius * 2.0) ** 2
            ]
            if len(candidats) < 2:
                continue
            agent = max(candidats, key=lambda a: (a.genome.get("cohesion_tribu"), -a.id))
            groupe = [
                membre for membre in candidats
                if _distance_sq(membre.pos, agent.pos) <= DISTANCE_ALLIES_ESSAIMAGE ** 2
                and membre.genome.get("cohesion_tribu") >= 0.20
            ]
            if len(groupe) < 2:
                continue
            position = np.mean([membre.pos for membre in groupe], axis=0)
            zone = self.zone_at(position)
            homes_proches = any(
                _distance_sq(position, tribu.home) <
                    max(DISTANCE_MIN_HOMES_TRIBUS, tribu.home_radius + 22.0) ** 2
                for tribu in self.tribus
            )
            if (zone.fertilite < FERTILITE_MIN_HOME or homes_proches
                    or not self.position_libre(position, marge=12.0)):
                continue
            nouvelle = Tribu(
                self.prochaine_tribu_id, couleur=agent.couleur_lignee,
                signature=agent.signature_sociale(), home=position,
                home_radius=random.uniform(14.0, 22.0),
                home_mere=tribu_origine.home_mere,
                tribu_mere_id=tribu_origine.id,
                generation=tribu_origine.generation + 1,
            )
            self.prochaine_tribu_id += 1
            nouvelle.heriter_lexique(tribu_origine)
            self.tribus.append(nouvelle)
            self.tribus_par_id[nouvelle.id] = nouvelle
            for membre in groupe:
                tribu_origine.retirer(membre.id)
                nouvelle.accueillir(membre)
            self._dernier_essaimage_tour = self.tour
            self.logs.append(
                f"[T{self.tour}] Essaimage : {nouvelle.nom} (G{nouvelle.generation}) "
                f"se sépare de {tribu_origine.nom} avec {len(groupe)} membre(s)"
            )
            break

    def _mettre_a_jour_reconnaissance_tribale(self):
        self._assurer_grilles_a_jour()
        """Les agents apprennent à identifier les signatures des groupes proches."""
        for agent in self.agents:
            agent.tribus_reconnues.add(agent.tribu_id)
            signature = agent.signature_sociale()
            for tribu in self.tribus:
                if tribu.id in agent.tribus_reconnues or not tribu.reconnait(signature, seuil=0.65):
                    continue
                if any(
                    autre.id != agent.id
                    and autre.tribu_id == tribu.id
                    and _distance_sq(autre.pos, agent.pos) <= 22.0 ** 2
                    for autre in self.grille_agents.proches(agent.pos, 22.0)
                ):
                    agent.tribus_reconnues.add(tribu.id)

    def _capteur_kiklos(self, cible):
        """Construit une signature sensorielle 8D comparable à celle du décor."""
        genome = cible.genome
        trajectoire = getattr(cible, "trajectoire_visuelle", ())
        mouvement = 0.0
        deplacement = 0.0
        if len(trajectoire) >= 2:
            delta = np.asarray(trajectoire[-1], dtype=np.float32) - np.asarray(
                trajectoire[-2], dtype=np.float32
            )
            distance = float(np.linalg.norm(delta))
            mouvement = float(np.clip(distance / max(1.0, AGENT_STEP_SIZE * 2.0), 0.0, 1.0))
            if distance > 1e-6:
                angle = math.atan2(float(delta[1]), float(delta[0]))
                deplacement = (angle + math.pi) / (2.0 * math.pi)
        forme = (
            (genome.nombre_sommets - 3) / 13.0,
            (genome.courbure_signee + 1.0) / 2.0,
        )
        couleur = [canal / 255.0 for canal in cible.couleur_lignee]
        return self._capteur_element(
            couleur, genome.get("taille"), mouv=mouvement,
            depl=deplacement, forme=forme,
        )

    def _nommer_kiklos_etranger(self, observateur, cible):
        """Décrit un Kiklos étranger avec les cinq mêmes attributs sensoriels que le décor."""
        if (observateur.tribu_id is None or cible.tribu_id is None
                or observateur.tribu_id == cible.tribu_id):
            return None
        description = observateur.noms_kiklos_connus.get(cible.id)
        tribu = self._tribu_par_id(observateur.tribu_id)
        if description is None and tribu is not None:
            capteur = self._capteur_kiklos(cible)
            description = tribu.noms_individus.get(cible.id)
            if description is None:
                references = [
                    {"capteur": connu, "mots": mots}
                    for connu, mots in tribu.memoire_visuelle
                ]
                mots = self.composer_phrase_5_mots(capteur, references=references, tribu=tribu)
                description = " ".join(mots)
                tribu.noms_individus[cible.id] = description
                self.logs.append(
                    f"[T{self.tour}] {tribu.nom} décrit le Kiklos K{cible.id + 1} : {description}"
                )
            else:
                mots = description.split()
            categories = ("forme", "couleur", "taille", "mouvement", "deplacement")
            attributs = (
                f"{cible.genome.nombre_sommets}sommets/{cible.genome.courbure_signee:+.2f}",
                "/".join(str(c) for c in cible.couleur_lignee),
                f"{cible.genome.get('taille'):.2f}",
                f"{capteur[6]:.2f}",
                f"{capteur[7]:.2f}",
            )
            cles = tribu.categoriser_perception(capteur, observer=False)
            for categorie, cle, mot in zip(categories, cles, mots):
                if cle not in tribu.lexique.get(categorie, {}):
                    tribu.apprendre(categorie, cle, mot)
            self.enregistrer_apprentissage(
                mots, capteur, [], agent=observateur, attributs=attributs,
                origine="rencontre intertribale",
            )
            observateur.noms_kiklos_connus[cible.id] = description
        return description

    def _resoudre_rencontres_agressives(self):
        self._assurer_grilles_a_jour()
        """Les agressions sociales restent indépendantes de la chasse alimentaire."""
        for attaquant in self.agents:
            if not attaquant.est_vivant():
                continue
            if attaquant.cooldown_combat > 0:
                attaquant.cooldown_combat -= 1
                continue
            agressivite = attaquant.genome.get("agressivite")
            if agressivite < 0.60 or random.random() > agressivite:
                continue
            cibles = []
            for cible in self.grille_agents.proches(attaquant.pos, 5.0):
                if (cible is attaquant or not cible.est_vivant()
                        or cible.tribu_id == attaquant.tribu_id):
                    continue
                if _distance_sq(cible.pos, attaquant.pos) <= 25.0:
                    cibles.append((cible, "kiklos"))
            for animal in self.grille_faune.proches(attaquant.pos, 5.0):
                if animal.sante > 0.0 and _distance_sq(animal.pos, attaquant.pos) <= 25.0:
                    cibles.append((animal, "animal"))
            if not cibles:
                continue
            cible, type_cible = min(
                cibles, key=lambda item: _distance_sq(item[0].pos, attaquant.pos)
            )
            puissance = attaquant.genome.get("force") * (0.5 + attaquant.genome.get("taille"))
            if type_cible == "kiklos":
                defense = cible.genome.get("defense") + cible.genome.get("vitesse_max") * BONUS_DEFENSE_COMBAT
                degats = 5.0 + 7.0 * agressivite
                if puissance >= defense:
                    cible.sante = max(0.0, cible.sante - degats * (1.0 - 0.45 * cible.genome.get("defense")))
                    cible.derniere_cause_sante = "combat inter-Kiklos"
                    cible.derniere_cause_sante_tour = self.tour
                    cible.energie = max(0.0, cible.energie - 2.0)
                    cible.emotions.calme = max(0.0, cible.emotions.calme - 0.10)
            else:
                cible.sante = max(0.0, cible.sante - (4.0 + 8.0 * agressivite))
                cible.derniere_cause_sante = "attaque de faune"
                cible.derniere_cause_sante_tour = self.tour
                cible.energie = max(0.0, cible.energie - 1.5)
            self.logs.append(f"[T{self.tour}] Kiklos K{attaquant.id + 1} attaque {('K' + str(cible.id + 1)) if type_cible == 'kiklos' else cible.espece}")
            attaquant.cooldown_combat = 12

    def _tenter_predation_kiklos(self):
        """Chasse alimentaire différenciée, avec poursuite et délai indépendant du combat."""
        self._assurer_grilles_a_jour()
        for chasseur in self.agents:
            if not chasseur.est_vivant():
                continue
            if chasseur.cooldown_chasse > 0:
                chasseur.cooldown_chasse -= 1

            regime = chasseur.genome.get("regime_alimentaire")
            carnivore = regime >= SEUIL_REGIME_CARNIVORE
            omnivore = 0.25 <= regime < SEUIL_REGIME_CARNIVORE
            if not (carnivore or omnivore):
                chasseur.cible_chasse = None
                if chasseur.mode == "CHASSE":
                    chasseur.mode = "EXPLORE"
                continue

            # Les carnivores déclenchent une chasse opportuniste dès la faim forte.
            # Les omnivores attendent une famine plus avancée et restent sélectifs.
            seuil_faim = SEUIL_FAMINE_PREDATION if carnivore else 28.0
            if chasseur.energie > seuil_faim or chasseur.cooldown_chasse > 0:
                if chasseur.mode == "CHASSE" and chasseur.energie > seuil_faim:
                    chasseur.cible_chasse = None
                    chasseur.mode = "EXPLORE"
                continue

            puissance = chasseur.genome.get("force") * chasseur.genome.get("taille")
            rayon = min(90.0, WORLD_SIZE * 0.25)
            candidats = []

            # Carnivore : tout animal et tout Kiklos étranger sont des proies.
            # Omnivore : priorité aux herbivores ; Kiklos seulement en famine critique
            # et s'ils sont déjà affaiblis.
            for animal in self.grille_faune.proches(chasseur.pos, rayon):
                if animal.sante <= 0.0 or animal.energie <= 0.0:
                    continue
                if omnivore and animal.carnivore:
                    continue
                defense = animal.fuite + animal.vitesse * BONUS_DEFENSE_COMBAT
                if puissance > defense:
                    candidats.append(("animal", animal, _distance_sq(animal.pos, chasseur.pos)))
            for cible in self.grille_agents.proches(chasseur.pos, rayon):
                if (cible is chasseur or not cible.est_vivant()
                        or cible.tribu_id == chasseur.tribu_id):
                    continue
                if omnivore and (chasseur.energie > 15.0 or cible.sante > 35.0):
                    continue
                defense = cible.genome.get("defense") + cible.genome.get("vitesse_max") * BONUS_DEFENSE_COMBAT
                if puissance > defense:
                    candidats.append(("kiklos", cible, _distance_sq(cible.pos, chasseur.pos)))

            # Écarte les cibles inaccessibles en privilégiant la proie la plus proche.
            cible_actuelle = chasseur.cible_chasse
            cible = None
            if cible_actuelle:
                type_cible, identifiant = cible_actuelle
                if type_cible == "animal":
                    cible = next((a for a in self.faune.animaux if a.id == identifiant and a.sante > 0.0), None)
                else:
                    cible = next((a for a in self.agents if a.id == identifiant and a.est_vivant()
                                  and a.tribu_id != chasseur.tribu_id), None)
                if cible is None:
                    chasseur.cible_chasse = None

            if cible is None and candidats:
                type_cible, cible, _ = min(candidats, key=lambda item: item[2])
                chasseur.cible_chasse = (type_cible, cible.id)

            if cible is None:
                if chasseur.mode == "CHASSE":
                    chasseur.mode = "EXPLORE"
                chasseur.cible_chasse = None
                continue

            distance_sq = _distance_sq(cible.pos, chasseur.pos)
            if distance_sq > 25.0:
                chasseur.mode = "CHASSE"
                continue

            type_cible = chasseur.cible_chasse[0]
            if type_cible == "animal":
                self.faune.retirer(cible)
                self.grille_faune.supprimer(cible)
                gain = min(45.0, cible.valeur_nutritive * cible.taille * GAIN_ENERGIE_PREDATION * (1.8 if carnivore else 1.0))
                chasseur.energie = min(ENERGIE_MAX, chasseur.energie + gain)
                self.logs.append(f"[T{self.tour}] Kiklos {chasseur.id + 1} chasse {cible.espece} (+{gain:.1f})")
            else:
                transfert = min(cible.energie, 30.0 * cible.genome.get("taille"))
                cible.energie = max(0.0, cible.energie - transfert)
                degats = 12.0 * cible.genome.get("taille") * (1.0 - 0.45 * cible.genome.get("defense"))
                cible.sante = max(0.0, cible.sante - degats)
                cible.derniere_cause_sante = "prédation par un Kiklos"
                cible.derniere_cause_sante_tour = self.tour
                gain = transfert * (0.65 if carnivore else 0.40)
                chasseur.energie = min(ENERGIE_MAX, chasseur.energie + gain)
                cible.emotions.calme = max(0.0, cible.emotions.calme - 0.12)
                self.logs.append(f"[T{self.tour}] Kiklos {chasseur.id + 1} chasse le Kiklos {cible.id + 1} (+{gain:.1f})")

            chasseur.cible_chasse = None
            chasseur.mode = "EXPLORE"
            chasseur.cooldown_chasse = 18 if carnivore else 32

    def _capteur_element(self, couleur_rgb, taille_norm, mouv=0.0, depl=0.0, forme=(0.5, 0.5)):
        """Capteur synthétique 8D pour un élément du décor (même code sensoriel que les objets)."""
        rgb = [max(0.0, min(1.0, float(c))) for c in couleur_rgb]
        return list(forme) + rgb + [float(np.clip(taille_norm, 0.0, 1.0)), float(mouv), float(depl)]

    def _nom_decor_tribal(self, tribu, type_decor, capteur):
        """Compose une description à partir des catégories sensorielles de la tribu.

        Le type d'objet ne sert jamais de clé lexicale : deux plantes distinctes
        sont deux objets, mais elles peuvent réutiliser les mêmes mots de couleur,
        forme, taille, mouvement et déplacement.
        """
        references = [
            {"capteur": capteur_connu, "mots": mots_connus}
            for capteur_connu, mots_connus in tribu.memoire_visuelle
        ]
        return self.composer_phrase_5_mots(
            capteur, references=references, tribu=tribu
        )

    def _enregistrer_lexique_individuel_decor(self, agent, tribu, cle_objet,
                                               categorie_objet, capteur, mots):
        """Enregistre les mots perçus dans le lexique individuel et trace leur acquisition."""
        cles = tribu.categoriser_perception(capteur, observer=False)
        noms_categories = ("forme", "couleur", "taille", "mouvement", "deplacement")
        description = []
        for categorie, cle, mot in zip(noms_categories, cles, mots):
            mot_local = tribu.lexique.get(categorie, {}).get(cle, str(mot))
            entrees = agent.lexique_personnel.setdefault(categorie, {})
            entree = entrees.get(cle)
            if entree is None:
                entrees[cle] = {
                    "mot": mot_local,
                    "origine": "observation directe du décor",
                    "mode_acquisition": "observation_directe",
                    "source_information": "environnement",
                    "observateur_id": agent.id,
                    "objets_observes": [cle_objet],
                    "rencontres": 1,
                    "maitrise": 0.25,
                }
                self.logs.append(
                    f"[T{self.tour}] Kiklos {agent.id + 1} apprend le mot "
                    f"'{mot_local}' ({categorie}) en observant {categorie_objet}"
                )
            else:
                objets = entree.setdefault("objets_observes", [])
                if cle_objet not in objets:
                    objets.append(cle_objet)
                entree["rencontres"] = int(entree.get("rencontres", 0)) + 1
                entree["maitrise"] = min(1.0, float(entree.get("maitrise", 0.25)) + 0.05)
            description.append(mot_local)

        agent.lexique_personnel.setdefault("decor", {})[cle_objet] = {
            "categorie": categorie_objet,
            "mots": list(description),
            "mode_acquisition": "observation_directe",
            "tour": int(self.tour),
        }
        self.logs.append(
            f"[T{self.tour}] Kiklos {agent.id + 1} mémorise {cle_objet} : "
            f"{' '.join(description)}"
        )

    def _nommer_elements_decor(self, agent):
        """Les kiklos nomment aussi le décor : plantes, faune, obstacles et zones climatiques."""
        self._assurer_grilles_a_jour()
        if agent.mode != "EXPLORE" or agent.decouverte is not None:
            return
        tribu_locale = self._tribu_par_id(agent.tribu_id)
        if tribu_locale is None:
            return
        connaissances_decor = tribu_locale.dictionnaire_elements
        # Le dictionnaire tribal partage l'identité des éléments, mais chaque
        # Kiklos doit pouvoir observer et nommer personnellement chaque élément.
        decor_personnel = agent.lexique_personnel.setdefault("decor", {})
        portee = agent.genome.rayon_perception_effectif(self.luminosite(), PERCEPTION_RADIUS)

        def visible(pos):
            return _distance_sq(pos, agent.pos) <= portee ** 2

        candidats = []
        for plante in self.grille_plantes.proches(agent.pos, portee):
            cle = f"DECOR_{plante.id}"
            if cle not in decor_personnel and visible(plante.pos):
                candidats.append((
                    plante.pos, cle, f"plante ({plante.id})",
                    [c / 255.0 for c in plante.couleur],
                    min(1.0, plante.taille / 4.5), 0.0, 0.0, (1.0, 0.5),
                ))
        for animal in self.grille_faune.proches(agent.pos, portee + 3.0):
            cle = f"DECOR_ANIMAL_{animal.id}"
            if cle not in decor_personnel and visible(animal.pos):
                couleur = (0.65, 0.32, 0.22) if animal.carnivore else (0.30, 0.57, 0.33)
                candidats.append((
                    animal.pos, cle, f"faune {animal.espece}", couleur,
                    min(1.0, animal.taille / 1.5),
                    0.90 if animal.carnivore else 0.45, 0.85, (1.0, 0.5),
                ))
        for ob in self.grille_obstacles.proches(agent.pos, portee):
            cle = f"DECOR_OBSTACLE_{ob.id}"
            if cle not in decor_personnel and visible(ob.pos):
                couleur = (0.49, 0.50, 0.53) if ob.type == "rocher" else (0.19, 0.42, 0.74)
                candidats.append((
                    ob.pos, cle, f"obstacle {ob.type}", couleur,
                    min(1.0, ob.rayon / 9.0), 0.0, 0.0, (1.0, 0.5),
                ))
        for zone in self.zones:
            cle = f"DECOR_ZONE_{zone.id}"
            if cle in decor_personnel:
                continue
            dist_zone = _distance(agent.pos, zone.centre)
            if dist_zone <= max(portee, zone.rayon * 0.45):
                candidats.append((
                    zone.centre, cle, f"zone {zone.nom}",
                    [c / 255.0 for c in zone.couleur], 1.0, 0.0, 0.0,
                    (1.0, 0.10),
                ))
        if not candidats:
            return
        pos_cible, cle, categorie, couleur, taille_norm, mouv, depl, forme = min(
            candidats,
            key=lambda item: _distance_sq(item[0], agent.pos),
        )
        capteur = self._capteur_element(couleur, taille_norm, mouv=mouv, depl=depl, forme=forme)
        mots = self._nom_decor_tribal(tribu_locale, categorie, capteur)
        if cle not in connaissances_decor:
            connaissances_decor[cle] = {
                "id": cle,
                "mots": list(mots),
                "capteur": list(capteur),
                "categorie": categorie,
                "pos": (float(pos_cible[0]), float(pos_cible[1])),
                "observateur_id": agent.id,
                "tour_observation": int(self.tour),
            }
        tribu_locale.enregistrer_memoire(capteur, mots, [])
        self._enregistrer_lexique_individuel_decor(
            agent, tribu_locale, cle, categorie, capteur, mots
        )
        self.logs.append(
            f"[T{self.tour}] Kiklos {agent.id + 1} nomme le décor : "
            f"'{ ' '.join(mots) }' ({cle})"
        )

    def step(self):
        debut_step = time.perf_counter() if self._profilage.actif else None
        self._dans_step = True
        self.tour += 1
        self._metissages_tour = set()
        self._profilage.mesurer("mise_a_jour_objets", self.mettre_a_jour_objets)
        self._profilage.mesurer("mise_a_jour_flore", self.mettre_a_jour_flore)
        if len(self.grille_plantes) != len(self.plantes):
            self.grille_plantes.reconstruire(self.plantes)
        if len(self.grille_obstacles) != len(self.obstacles):
            self.grille_obstacles.reconstruire(self.obstacles)
        self.grille_agents.reconstruire(self.agents)
        self.grille_faune.reconstruire(self.faune.animaux)
        self._profilage.mesurer("mise_a_jour_faune", self.faune.mettre_a_jour, self)
        self.grille_faune.reconstruire(self.faune.animaux)
        self._profilage.mesurer("competitions_ressources", self._resoudre_competitions_ressources)
        self._profilage.mesurer("echanges_lexicaux", self._echanger_lexiques)
        for tribu in self.tribus:
            tribu.mettre_a_jour_pression()
        for agent in self.agents:
            tribu_agent = self._tribu_par_id(agent.tribu_id)
            agent.pression_surpopulation = tribu_agent.pression_surpopulation if tribu_agent else 0.0
        # La reconnaissance collective évolue plus lentement que les déplacements.
        if self.tour % 5 == 0:
            self._profilage.mesurer("reconnaissance_tribale", self._mettre_a_jour_reconnaissance_tribale)
        self._profilage.mesurer("combats_sociaux", self._resoudre_rencontres_agressives)
        self._profilage.mesurer("predation_kiklos", self._tenter_predation_kiklos)
        agents_morts = []
        for ag in self.agents:
            if ag.cooldown_reproduction > 0:
                ag.cooldown_reproduction -= 1
            ag.age += 1
            if not ag.est_vivant():
                self._constater_deces(ag, agents_morts)
                continue
            dist_home = _distance(ag.pos, ag.home_pos)
            if dist_home <= ag.home_radius:
                if ag.mode == "RETOUR":
                    if ag.decouverte is None and len(ag.trajectoire_visuelle) > 1:
                        tribu_retour = self._tribu_par_id(ag.tribu_id)
                        if tribu_retour is not None:
                            tribu_retour.enregistrer_memoire(
                                None, [], ["ALLER", "EXPLORATION", "HOME", "RETOUR", "EOS"]
                            )
                    ag.emotions.sur_retour_home(succes_decouverte=ag.decouverte is not None)
                    if ag.decouverte:
                        obj_id, mots_dec, chemin, capteur_vec, type_dec = ag.decouverte
                        obj_info = next(o for o in self.objets if o["id"] == obj_id)
                        f_n, c_n, t_n, m_n, d_n = obj_info["attributs"]
                        tribu_locale = self._tribu_par_id(ag.tribu_id)
                        if tribu_locale is not None:
                            connaissances = tribu_locale.dictionnaire_objets
                            if type_dec == "ZERO_SHOT":
                                if obj_id not in connaissances:
                                    connaissances[obj_id] = {
                                        "mots": list(mots_dec),
                                        "capteur": list(capteur_vec),
                                        "humain": f"{f_n[:3]}+{c_n}+{t_n[:3]}+{m_n[:4]}+{d_n[:4]}",
                                    }
                                    tribu_locale.nb_zero_shot += 1
                                    cles = tribu_locale.categoriser_perception(capteur_vec, observer=False)
                                    for categorie, cle, mot in zip(
                                        ("forme", "couleur", "taille", "mouvement", "deplacement"),
                                        cles, mots_dec,
                                    ):
                                        if cle not in tribu_locale.lexique.get(categorie, {}):
                                            tribu_locale.apprendre(categorie, cle, mot)
                                    self.enregistrer_apprentissage(
                                        mots_dec, capteur_vec, chemin, agent=ag,
                                        attributs=obj_info["attributs"], origine="découvert",
                                    )
                                    self.logs.append(f"[T{self.tour}] ZERO-SHOT IA : '{' '.join(mots_dec)}'")
                            else:
                                rumeur_trouvee = next((r for r in self.rumeurs if r["obj_id"] == obj_id), None)
                                if (rumeur_trouvee and rumeur_trouvee["auteur"] != ag.id
                                        and obj_id not in connaissances):
                                    mots_valides = [m.upper() for m in rumeur_trouvee["mots"]]
                                    connaissances[obj_id] = {
                                        "mots": mots_valides,
                                        "capteur": list(capteur_vec),
                                        "humain": f"{f_n[:3]}+{c_n}+{t_n[:3]}+{m_n[:4]}+{d_n[:4]}",
                                    }
                                    cles = tribu_locale.categoriser_perception(capteur_vec, observer=False)
                                    for categorie, cle, mot in zip(
                                        ("forme", "couleur", "taille", "mouvement", "deplacement"),
                                        cles, mots_valides,
                                    ):
                                        if cle not in tribu_locale.lexique.get(categorie, {}):
                                            tribu_locale.apprendre(categorie, cle, mot)
                                    self.enregistrer_apprentissage(
                                        mots_valides, capteur_vec, chemin, agent=ag,
                                        attributs=(f_n, c_n, t_n, m_n, d_n), origine="transmis",
                                    )
                                    self.logs.append(f"[T{self.tour}] VALIDÉ : '{' '.join(mots_valides)}' ({c_n}, {d_n})")
                                    self.rumeurs.remove(rumeur_trouvee)
                                elif not rumeur_trouvee and obj_id not in connaissances:
                                    self.rumeurs.append({
                                        "mots": list(mots_dec),
                                        "obj_id": obj_id,
                                        "capteur": list(capteur_vec),
                                        "chemin": list(chemin),
                                        "auteur": ag.id,
                                        "verifie_par": {ag.id},
                                        "connue_par": {ag.id},
                                    })
                                    ag.rumeurs_connues.add(obj_id)
                                    self.logs.append(f"[T{self.tour}] RUMEUR (Ag.{ag.id}) : '{' '.join(mots_dec)}'")
                    ag.reset_a_home()
                    ag.trajectoire_visuelle = [ag.pos.copy()]
                if ag.mode == "REPOS":
                    if self.predateur_percu(ag):
                        ag.emotions.calme = max(0.0, ag.emotions.calme - STRESS_REVEIL)
                        ag.tours_repos = 0
                        ag.mode = "EXPLORE"
                        self.logs.append(f"[T{self.tour}] Agent {ag.id + 1} réveillé en stress")
                    else:
                        ag.emotions.sur_repos_home()
                        ag.tours_repos += 1
                        ag.recuperer()
                        repos_minimum = max(6, int(ag.duree_repos * 0.35))
                        repos_suffisant = ag.energie >= 70.0 or ag.tours_repos >= ag.duree_repos
                        if (ag.tours_repos >= repos_minimum and repos_suffisant
                                and ag.peut_se_reveiller(self.luminosite())):
                            ag.tours_repos = 0
                            rumeurs_dispo = [
                                r for r in self.rumeurs
                                if ag.id in r.setdefault("connue_par", {r.get("auteur")})
                                and ag.id not in r["verifie_par"]
                            ]
                            proba_verif = 0.80 * ag.emotions.calme
                            if rumeurs_dispo and random.random() < proba_verif:
                                cible = random.choice(rumeurs_dispo)
                                ag.mode = "VERIFIE"
                                ag.cible_rumeur = cible
                                ag.trajet_planifie = list(cible["chemin"])
                            else:
                                ag.mode = "EXPLORE"
                        else:
                            continue
            if ag.mode == "CHASSE":
                cible_chasse = None
                if ag.cible_chasse:
                    type_cible, identifiant = ag.cible_chasse
                    if type_cible == "animal":
                        cible_chasse = next((a for a in self.faune.animaux
                                             if a.id == identifiant and a.sante > 0.0), None)
                    else:
                        cible_chasse = next((a for a in self.agents
                                             if a.id == identifiant and a.est_vivant()
                                             and a.tribu_id != ag.tribu_id), None)
                if cible_chasse is None:
                    ag.cible_chasse = None
                    ag.mode = "EXPLORE"
                else:
                    vecteur = np.asarray(cible_chasse.pos, dtype=np.float32) - ag.pos
                    distance = math.hypot(float(vecteur[0]), float(vecteur[1]))
                    if distance > 1e-6:
                        pas = min(AGENT_STEP_SIZE, distance)
                        nouvelle_pos = np.clip(ag.pos + vecteur / distance * pas, 4.0, WORLD_SIZE - 4.0)
                        if self.position_libre(nouvelle_pos):
                            ag.pos = nouvelle_pos
                        else:
                            # Contourne un obstacle en choisissant le pas libre
                            # qui rapproche le plus de la proie.
                            alternatives = [
                                ag.pos + direction * AGENT_STEP_SIZE
                                for direction in DIRECTIONS.values()
                            ]
                            alternatives = [
                                pos for pos in alternatives
                                if (4.0 <= pos[0] <= WORLD_SIZE - 4.0
                                    and 4.0 <= pos[1] <= WORLD_SIZE - 4.0
                                    and self.position_libre(pos)
                                    and _distance_sq(pos, cible_chasse.pos) < distance ** 2)
                            ]
                            if alternatives:
                                ag.pos = min(
                                    alternatives,
                                    key=lambda pos: _distance_sq(pos, cible_chasse.pos),
                                )
                            else:
                                ag.cible_chasse = None
                                ag.mode = "EXPLORE"
            elif ag.mode == "RETOUR":
                if ag.chemin_aller:
                    derniere_dir = ag.chemin_aller.pop()
                    pas = DIRECTIONS[INVERSE_DIR[derniere_dir]] * AGENT_STEP_SIZE
                    nouvelle_pos = np.clip(ag.pos + pas, 4.0, WORLD_SIZE - 4.0)
                    if self.position_libre(nouvelle_pos):
                        ag.pos = nouvelle_pos
                else:
                    vect_home = ag.home_pos - ag.pos
                    norm = math.hypot(float(vect_home[0]), float(vect_home[1]))
                    if norm > 0.1:
                        ag.pos += (vect_home / norm) * min(AGENT_STEP_SIZE, norm)
            elif ag.mode == "VERIFIE":
                if ag.trajet_planifie:
                    d = ag.trajet_planifie.pop(0)
                    nouvelle_pos = ag.pos + DIRECTIONS[d] * AGENT_STEP_SIZE
                    if (4.0 <= nouvelle_pos[0] <= WORLD_SIZE - 4.0
                            and 4.0 <= nouvelle_pos[1] <= WORLD_SIZE - 4.0
                            and self.position_libre(nouvelle_pos)):
                        ag.pos = nouvelle_pos
                        ag.chemin_aller.append(d)
                    else:
                        ag.emotions.sur_echec_ou_conflit()
                        ag.mode = "RETOUR"
                else:
                    cible_obj = next((o for o in self.objets if o["id"] == ag.cible_rumeur["obj_id"]), None)
                    if cible_obj and _distance_sq(ag.pos, cible_obj["pos"]) <= (ag.genome.rayon_perception_effectif(self.luminosite(), PERCEPTION_RADIUS) * 1.3) ** 2:
                        ag.decouverte = (
                            cible_obj["id"], ag.cible_rumeur["mots"],
                            list(ag.chemin_aller), cible_obj["capteur"], "VERIF"
                        )
                    else:
                        ag.emotions.sur_echec_ou_conflit()
                    ag.mode = "RETOUR"
            elif ag.mode == "EXPLORE":
                objet_rapide_proche = any(
                    o["attributs"][4] == "rapide" and _distance_sq(ag.pos, o["pos"]) <= (PERCEPTION_RADIUS * 1.4) ** 2
                    for o in self.objets
                )
                ag.emotions.mettre_a_jour_pas(dist_home, objet_rapide_proche=objet_rapide_proche)
                self._nommer_elements_decor(ag)
                if ag.emotions.confiance < 0.25:
                    ag.mode = "RETOUR"
                else:
                    dirs_valides = []
                    for d, vec in DIRECTIONS.items():
                        np_pos = ag.pos + vec * AGENT_STEP_SIZE
                        if (5.0 <= np_pos[0] <= WORLD_SIZE - 5.0
                                and 5.0 <= np_pos[1] <= WORLD_SIZE - 5.0
                                and self.position_libre(np_pos)):
                            if not ag.chemin_aller or d != INVERSE_DIR[ag.chemin_aller[-1]]:
                                dirs_valides.append(d)
                    if dirs_valides and len(ag.chemin_aller) < ag.budget_pas_dynamique(self.tour):
                        if ag.energie < 45.0 and self.plantes:
                            # Un agent en manque d'énergie privilégie une plante proche.
                            def distance_plante(direction):
                                position_candidate = ag.pos + DIRECTIONS[direction] * AGENT_STEP_SIZE
                                plantes_candidates = self.plantes_les_plus_proches(position_candidate)
                                return min(
                                    (
                                        _distance_sq(position_candidate, plante.pos)
                                        for plante in plantes_candidates
                                    ),
                                    default=float("inf"),
                                )

                            d = min(dirs_valides, key=distance_plante)
                        else:
                            d = random.choice(dirs_valides)
                        ag.pos = ag.pos + DIRECTIONS[d] * AGENT_STEP_SIZE
                        ag.chemin_aller.append(d)
                        objets_vus = [
                            o for o in self.objets
                            if _distance_sq(ag.pos, o["pos"]) <= ag.genome.rayon_perception_effectif(self.luminosite(), PERCEPTION_RADIUS) ** 2
                        ]
                        if objets_vus:
                            obj = objets_vus[0]
                            obj_id = obj["id"]
                            capteur = obj["capteur"]
                            tribu_locale = self._tribu_par_id(ag.tribu_id)
                            connaissances = tribu_locale.dictionnaire_objets if tribu_locale else {}
                            cerveau = self._assurer_cerveau_tribu(tribu_locale) if tribu_locale else None
                            mots_ia, conf = (
                                cerveau.decrire_perception(capteur, connaissances)
                                if cerveau is not None else (None, 0.0)
                            )
                            if mots_ia and obj_id not in connaissances:
                                ag.decouverte = (obj_id, mots_ia, list(ag.chemin_aller), capteur, "ZERO_SHOT")
                                ag.mode = "RETOUR"
                            elif obj_id not in connaissances:
                                mots_5 = self.composer_phrase_5_mots(capteur, tribu=tribu_locale)
                                ag.decouverte = (obj_id, mots_5, list(ag.chemin_aller), capteur, "NOUVEAU")
                                if ag.emotions.sociabilite >= 0.40:
                                    ag.mode = "RETOUR"
                    else:
                        ag.mode = "RETOUR"
            # Récolte automatique au contact : la flore constitue la réserve d'énergie.
            if ag.energie < ENERGIE_MAX:
                plantes_proches = sorted(
                    self.grille_plantes.proches(ag.pos, DISTANCE_RECOLTE),
                    key=lambda plante: _distance_sq(ag.pos, plante.pos),
                )
                for plante in plantes_proches:
                    if _distance_sq(ag.pos, plante.pos) <= DISTANCE_RECOLTE ** 2:
                        if self.recolter_plante(ag, plante) > 0.0:
                            break
            # Effets de zone : coût de déplacement climatique.
            zone = self.zone_at(ag.pos)
            extreme = max(0.0, abs(zone.temperature - 0.5), abs(zone.humidite - 0.5))
            cout = COUT_DEPLACEMENT_PAR_PAS * (1.0 + COUT_CLIMAT_EXTRA * extreme / SEUIL_CLIMAT_EXTREME)
            cout *= 0.85 + ag.genome.get("metabolisme") * 0.3
            # La fertilité du sol favorise la croissance des plantes, pas
            # l'apparition d'énergie chez les Kiklos. L'énergie doit venir
            # d'une ressource consommée (plante ou prédation).
            ag.energie = float(np.clip(
                ag.energie - cout - COUT_FAIM_PAR_TOUR, 0.0, ENERGIE_MAX
            ))
            # Les Kiklos très carnivores subissent aussi les effets d'une famine prolongée.
            if ag.genome.get("regime_alimentaire") >= 0.75 and ag.energie < 15.0:
                ag.sante = max(0.0, ag.sante - 0.08)
                ag.derniere_cause_sante = "famine prolongée"
                ag.derniere_cause_sante_tour = self.tour
            tolerance_temp, tolerance_hum = ag.genome.tolerances_climatiques()
            depassement = max(0.0, abs(zone.temperature - 0.5) - tolerance_temp,
                              abs(zone.humidite - 0.5) - tolerance_hum)
            if dist_home > ag.home_radius and depassement > 0.0:
                ag.sante = max(0.0, ag.sante - DEGATS_CLIMAT_PAR_PAS * (1.0 + 4.0 * depassement))
                ag.derniere_cause_sante = "exposition climatique"
                ag.derniere_cause_sante_tour = self.tour
            if not ag.est_vivant():
                self._constater_deces(ag, agents_morts)
            ag.trajectoire_visuelle.append(ag.pos.copy())
            if len(ag.trajectoire_visuelle) > 8:
                ag.trajectoire_visuelle.pop(0)
        if agents_morts:
            morts_uniques = {id(agent) for agent in agents_morts}
            for agent in agents_morts:
                tribu = self._tribu_par_id(agent.tribu_id)
                if tribu:
                    tribu.retirer(agent.id)
            self.agents = [agent for agent in self.agents if id(agent) not in morts_uniques]
        for tribu in self.tribus:
            if tribu.apprentissage_modifie:
                cerveau = self._assurer_cerveau_tribu(tribu)
                self._profilage.mesurer(
                    f"entrainement_vlm_tribu_{tribu.id}",
                    entrainer_vlm,
                    cerveau,
                    tribu.optimizer,
                    list(tribu.memoire_visuelle),
                    _selectionner_memoires_navigation(tribu.memoire_nav),
                    epochs=8,
                )
                tribu.apprentissage_modifie = False
        if self.tour % 10 == 0:
            self._fonder_nouveaux_homes()
        self.tenter_reproduction()
        self._dans_step = False
        if debut_step is not None:
            duree_totale = (time.perf_counter() - debut_step) * 1000.0
            self._profilage.terminer_tour(duree_totale, self.tour)
