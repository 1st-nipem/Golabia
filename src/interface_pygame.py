"""Interface Pygame pour la simulation Golabia.

Le moteur MondeDynamique2D reste celui du module de simulation existant.
"""
from __future__ import annotations

import math
import random
import re
import sys
from collections import OrderedDict
import pygame

from src.monde import (
    HOME_POS,
    HOME_RADIUS,
    MODE_COULEURS_MONDE,
    MondeDynamique2D,
    WORLD_SIZE,
)
from src.constantes import RAYON_TERRITOIRE_TRIBU, ZONE_NOMS
from src.genetique import GENES_DEFAUT, encoder_choix_gene

WINDOW_WIDTH = 1260
WINDOW_HEIGHT = 850
PANEL_WIDTH = 340
INFO_PANEL_WIDTH = 320
BOTTOM_HEIGHT = 86
FPS = 60
STEP_INTERVAL_MS = 130

BACKGROUND = (21, 25, 34)
PANEL_BG = (29, 35, 46)
MAP_BG = (245, 247, 250)
GRID = (225, 229, 235)
TEXT = (235, 239, 245)
MUTED = (157, 168, 184)
GREEN = (67, 181, 129)
BLUE = (72, 132, 220)
ORANGE = (230, 160, 65)
RED = (213, 82, 82)
AGENT_COLORS = [(230, 55, 91), (55, 175, 112), (65, 112, 220),
                (235, 137, 54), (145, 82, 190)]
SHAPE_NAMES = {"rond": "circle", "carre": "square", "triangle": "triangle"}


def randomiser_valeurs_creation(kind, values, rng=None):
    """Randomise les paramètres d'un nouvel élément, sans modifier son effectif."""
    rng = rng or random
    choix = {
        "objet": {
            "forme": ["carre", "rond", "triangle", "rectangle_fin", "hexagone", "etoile"],
            "couleur": ["rouge_cerise", "rouge_framboise", "bordeaux", "orange", "jaune", "vert_pomme", "vert_emeraude", "turquoise", "cyan", "bleu_ciel", "bleu_cobalt", "bleu_marine", "violet", "magenta", "rose", "marron", "noir", "blanc"],
            "taille": ["tres_petit", "petit", "moyen", "grand", "tres_grand"],
            "mouvement": ["statique", "oscille", "vibre"],
            "deplacement": ["immobile", "lent", "rapide"],
        },
        "obstacle": {"type": ["rocher", "eau"]},
        "tribu": {
            "couleur_tribu": ["ambre", "bleu", "vert", "violet", "rouge", "gris"],
            "gene_chronotype": ["diurne", "crépusculaire", "nocturne"],
            "gene_regime_alimentaire": ["herbivore", "omnivore", "carnivore"],
        },
    }
    plages = {
        "plante": {
            "energie": (30.0, 200.0, 1),
            "croissance": (0.10, 1.00, 2),
            "taille": (1.0, 8.0, 2),
        },
        "herbivore": {
            "energie": (20.0, 100.0, 1), "sante": (40.0, 100.0, 1),
            "rayon": (1.0, 5.0, 2), "taille": (0.4, 1.8, 2),
            "vitesse": (0.4, 1.8, 2), "fuite": (0.0, 1.0, 2),
            "nutrition": (5.0, 40.0, 1),
        },
        "predateur": {
            "energie": (20.0, 100.0, 1), "sante": (40.0, 100.0, 1),
            "rayon": (1.0, 5.0, 2), "taille": (0.4, 1.8, 2),
            "vitesse": (0.4, 1.8, 2), "fuite": (0.0, 1.0, 2),
            "nutrition": (5.0, 40.0, 1),
        },
        "obstacle": {"rayon": (4.0, 40.0, 1)},
        "tribu": {"rayon_home": (4.0, 40.0, 1)},
    }
    for key in tuple(values):
        if key == "fondateurs":
            continue
        if key in choix.get(kind, {}):
            values[key] = rng.choice(choix[kind][key])
        elif key in plages.get(kind, {}):
            minimum, maximum, decimals = plages[kind][key]
            values[key] = round(rng.uniform(minimum, maximum), decimals)
        elif key.startswith("gene_"):
            values[key] = round(rng.uniform(0.0, 1.0), 2)
    return values


def _snapshot_observatoire(monde):
    """Capture les indicateurs globaux et les séries propres à chaque tribu."""
    agents = list(monde.agents)
    details_tribus = {}
    for index, tribu in enumerate(monde.tribus):
        tribu_id = getattr(tribu, "id", index)
        membres_vivants = [
            agent for agent in agents
            if getattr(agent, "tribu_id", None) == tribu_id
            and getattr(agent, "est_vivant", lambda: True)()
        ]
        lexique = getattr(tribu, "lexique", {})
        nombre_mots = sum(len(entrees) for entrees in lexique.values())
        details_tribus[str(tribu_id)] = {
            "nom": getattr(tribu, "nom", f"Tribu {tribu_id}"),
            "couleur": tuple(getattr(tribu, "couleur", (130, 150, 180))),
            "population": len(membres_vivants),
            "vocabulaire": nombre_mots,
            "memoire": len(getattr(tribu, "memoire_visuelle", ())),
        }
    return {
        "tour": int(monde.tour),
        "agents": sum(
            1 for agent in agents
            if getattr(agent, "est_vivant", lambda: True)()
        ),
        "tribus": len(monde.tribus),
        "plantes": len(monde.plantes),
        "faune": len(monde.faune.animaux),
        "objets_appris": len(monde.dictionnaire_objets),
        "elements_nommes": len(getattr(monde, "dictionnaire_elements", {})),
        "rumeurs": len(monde.rumeurs),
        "zero_shot": int(monde.nb_zero_shot),
        "energie_moyenne": (
            sum(float(agent.energie) for agent in agents) / len(agents)
            if agents else 0.0
        ),
        "generation_max": max((int(agent.generation) for agent in agents), default=0),
        "tribus_detail": details_tribus,
    }


def _tribus_triees_par_population(monde):
    """Trie les tribus par nombre de Kiklos vivants, de la plus peuplée à la moins peuplée."""
    populations = {
        tribu.id: sum(
            1 for agent in monde.agents
            if agent.tribu_id == tribu.id and agent.est_vivant()
        )
        for tribu in monde.tribus
    }
    return sorted(monde.tribus, key=lambda tribu: populations[tribu.id], reverse=True)


def _doit_actualiser_observatoire(tour):
    """L'observatoire échantillonne le monde au premier tour puis tous les 300 tours."""
    return int(tour) >= 1 and (int(tour) - 1) % 300 == 0


def run_pygame():
    pygame.init()
    pygame.display.set_caption("Golabia — Simulation")
    screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT), pygame.RESIZABLE)
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("segoeui", 18)
    small = pygame.font.SysFont("segoeui", 14)
    tiny = pygame.font.SysFont("segoeui", 12)
    title_font = pygame.font.SysFont("segoeui", 23, bold=True)
    button_font = pygame.font.SysFont("segoeui", 16, bold=True)

    monde = None  # Créé depuis l'écran de démarrage.
    ecran_demarrage = {
        "taille_monde": 600,
        "nb_tribus": 8,
        "kiklos_par_tribu": 16,
        "plantes": 100,
        "herbivores": 0,
        "carnivores": 0,
        "obstacles": 10,
        "capacite_tribu": 12,
        "nom_tribu": "Kavelo",
        "nom_edit": False,
        "zones_actives": {nom: True for nom in ZONE_NOMS},
        "hitboxes": {},
        "champs": (
            ("taille_monde", "Dimensions du monde", 200, 2000, 50),
            ("nb_tribus", "Nombre de tribus", 1, 8, 1),
            ("kiklos_par_tribu", "Kiklos par tribu", 1, 40, 1),
            ("plantes", "Végétaux (plantes)", 0, 400, 10),
            ("herbivores", "Herbivores", 0, 80, 1),
            ("carnivores", "Carnivores", 0, 8, 1),
            ("obstacles", "Obstacles", 0, 100, 1),
            ("capacite_tribu", "Capacité par tribu", 1, 30, 1),
        ),
    }
    running = True
    paused = False
    speed = 1.0
    map_zoom = 1.0
    map_pan = {"x": 0.0, "y": 0.0}  # Défilement de la carte zoomée, en pixels.
    accumulator = 0
    selected_id = None
    context_menu = None
    context_world_pos = None
    creation_dialog = None
    creation_field_rects = []
    creation_buttons = {}
    creation_choices = {"forme": "rond", "couleur": "bleu_cobalt", "taille": "petit", "mouvement": "statique", "deplacement": "immobile"}
    status_message = "Simulation en cours"
    vue_panneau = "monde"
    selection = None
    tribus_repliees = set()
    tribu_hitboxes = []
    kiklos_hitboxes = []
    monde_resume_replie = True
    monde_resume_hitbox = {"rect": None}
    vocab_sections_repliees = {"individuel"}
    vocab_sections_initialisees = set()
    vocab_section_hitboxes = []
    graph_hitboxes = []
    graph_popup = None
    graph_popup_filter = None
    graph_popup_close_rect = None
    graph_popup_filter_rects = []
    genealogie_hitboxes = []
    infos_sections_repliees = set()
    infos_hitboxes = {}
    infos_tab_hitboxes = {}
    infos_onglet = "information"
    infos_scroll_buttons = {}
    infos_scroll = 0
    infos_content_height = 0
    scroll_panneau = {"monde": 0, "observatoire": 0, "infos": 0, "vocabulaire": 0}
    contenu_hauteur = {"monde": 0, "observatoire": 0, "infos": 0, "vocabulaire": 0}
    scrollbar_rects = {}
    drag_scrollbar = False
    infos_cache = {"key": None, "rows": []}
    fond_statique = None
    fond_statique_key = None
    historique_observatoire = []
    parametres_edites = {}
    parametres_hitboxes = {}
    parametres_apply_hitbox = {"rect": None}
    nom_tribu_en_edition = False
    text_surface_cache = OrderedDict()
    veil_surface = pygame.Surface(screen.get_size(), pygame.SRCALPHA)
    veil_surface_size = screen.get_size()

    def cached_render(selected_font, text, antialias_or_color, color=None):
        if color is None:
            antialias = True
            color = antialias_or_color
        else:
            antialias = bool(antialias_or_color)
        cle = (id(selected_font), str(text), antialias, tuple(color))
        image = text_surface_cache.get(cle)
        if image is not None:
            text_surface_cache.move_to_end(cle)
            return image
        image = selected_font.render(str(text), antialias, color)
        text_surface_cache[cle] = image
        if len(text_surface_cache) > 4096:
            text_surface_cache.popitem(last=False)
        return image

    def draw_text(surface, text, x, y, color=TEXT, selected_font=font):
        surface.blit(cached_render(selected_font, text, color), (x, y))

    def button_rects(width, height):
        y = height - BOTTOM_HEIGHT + 20
        return {
            "play_pause": pygame.Rect(24, y, 112, 44),
            "reset": pygame.Rect(148, y, 112, 44),
            "slower": pygame.Rect(292, y, 44, 44),
            "faster": pygame.Rect(344, y, 44, 44),
        }

    def defiler(delta):
        """Fait défiler le panneau de droite, borné à la hauteur du contenu."""
        max_scroll = scrollbar_rects.get("max_scroll", 0)
        scroll_panneau[vue_panneau] = max(0, min(scroll_panneau.get(vue_panneau, 0) + delta, max_scroll))

    def map_rect_for(width, height):
        # La zone cartographique reste carrée, quelle que soit la taille de la fenêtre.
        cote = max(120, min(width - PANEL_WIDTH - INFO_PANEL_WIDTH - 70, height - BOTTOM_HEIGHT - 40))
        return pygame.Rect(20, 20, cote, cote)

    def world_to_screen(pos, rect):
        scale = min(rect.width, rect.height) / WORLD_SIZE * map_zoom
        ox = rect.centerx - WORLD_SIZE * scale / 2 + map_pan["x"]
        oy = rect.centery - WORLD_SIZE * scale / 2 + map_pan["y"]
        return int(ox + float(pos[0]) * scale), int(oy + (WORLD_SIZE - float(pos[1])) * scale)

    def screen_to_world(point, rect):
        scale = min(rect.width, rect.height) / WORLD_SIZE * map_zoom
        ox = rect.centerx - WORLD_SIZE * scale / 2 + map_pan["x"]
        oy = rect.centery - WORLD_SIZE * scale / 2 + map_pan["y"]
        x = (point[0] - ox) / scale
        y = WORLD_SIZE - (point[1] - oy) / scale
        return (max(0.0, min(WORLD_SIZE, x)), max(0.0, min(WORLD_SIZE, y)))

    def _limiter_pan(rect):
        """Bornage du défilement : la carte zoomée reste dans la fenêtre."""
        scale = min(rect.width, rect.height) / WORLD_SIZE * map_zoom
        limite_x = max(0.0, (WORLD_SIZE * scale - rect.width) / 2)
        limite_y = max(0.0, (WORLD_SIZE * scale - rect.height) / 2)
        map_pan["x"] = max(-limite_x, min(limite_x, map_pan["x"]))
        map_pan["y"] = max(-limite_y, min(limite_y, map_pan["y"]))

    def demarrer_simulation():
        nonlocal monde, paused, selection, selected_id, status_message
        zones = [nom for nom in ZONE_NOMS if ecran_demarrage["zones_actives"].get(nom)]
        if not zones:
            zones = [ZONE_NOMS[0]]
        parametres = {
            "taille_monde": ecran_demarrage["taille_monde"],
            "zones_actives": zones,
            "nb_tribus": ecran_demarrage["nb_tribus"],
            "kiklos_par_tribu": ecran_demarrage["kiklos_par_tribu"],
            "plantes": ecran_demarrage["plantes"],
            "herbivores": ecran_demarrage["herbivores"],
            "carnivores": ecran_demarrage["carnivores"],
            "obstacles": ecran_demarrage["obstacles"],
            "capacite_tribu": ecran_demarrage["capacite_tribu"],
            "nom_tribu": ecran_demarrage["nom_tribu"],
        }
        monde = MondeDynamique2D(mode_couleurs=MODE_COULEURS_MONDE, parametres=parametres)
        tribus_repliees.clear()
        tribus_repliees.update(tribu.id for tribu in monde.tribus)
        parametres_edites.clear()
        parametres_edites.update(monde.parametres_initiaux)
        historique_observatoire.clear()
        historique_observatoire.append(_snapshot_observatoire(monde))
        paused = True
        selection = None
        selected_id = None
        status_message = "Monde créé — simulation en pause (Espace ou Play)"

    def gerer_evenement_demarrage(event):
        if event.type == pygame.KEYDOWN:
            if ecran_demarrage["nom_edit"]:
                if event.key == pygame.K_RETURN:
                    ecran_demarrage["nom_edit"] = False
                elif event.key == pygame.K_BACKSPACE:
                    ecran_demarrage["nom_tribu"] = ecran_demarrage["nom_tribu"][:-1]
                elif event.unicode and event.unicode.isprintable() and len(ecran_demarrage["nom_tribu"]) < 18:
                    ecran_demarrage["nom_tribu"] += event.unicode
            return
        if event.type != pygame.MOUSEBUTTONDOWN or event.button != 1:
            return
        hitboxes = ecran_demarrage["hitboxes"]
        for cle, (moins, plus, minimum, maximum, pas) in hitboxes.get("champs", {}).items():
            if moins.collidepoint(event.pos):
                ecran_demarrage[cle] = max(minimum, int(ecran_demarrage[cle]) - pas)
                if cle == "nb_tribus":
                    ecran_demarrage["carnivores"] = min(
                        ecran_demarrage["carnivores"], ecran_demarrage["nb_tribus"]
                    )
                return
            if plus.collidepoint(event.pos):
                limite = min(maximum, ecran_demarrage["nb_tribus"]) if cle == "carnivores" else maximum
                ecran_demarrage[cle] = min(limite, int(ecran_demarrage[cle]) + pas)
                return
        for nom, case in hitboxes.get("zones", {}).items():
            if case.collidepoint(event.pos):
                ecran_demarrage["zones_actives"][nom] = not ecran_demarrage["zones_actives"].get(nom, True)
                return
        champ_nom = hitboxes.get("nom")
        if champ_nom and champ_nom.collidepoint(event.pos):
            ecran_demarrage["nom_edit"] = True
            return
        bouton = hitboxes.get("demarrer")
        if bouton and bouton.collidepoint(event.pos):
            demarrer_simulation()

    def dessiner_ecran_demarrage():
        width, height = screen.get_size()
        screen.fill(BACKGROUND)
        hitboxes = ecran_demarrage["hitboxes"]
        hitboxes.clear()
        draw_text(screen, "GOLABIA — CONFIGURATION DU MONDE", 60, 44, TEXT, title_font)
        draw_text(screen, "Ajustez les paramètres puis cliquez sur DÉMARRER.", 60, 76, MUTED, small)
        py = 120
        draw_text(screen, "Nom de la première tribu (cliquez puis tapez)", 60, py, MUTED, tiny)
        py += 16
        nom_rect = pygame.Rect(60, py, 320, 24)
        pygame.draw.rect(screen, (39, 47, 60), nom_rect, border_radius=3)
        draw_text(screen, ecran_demarrage["nom_tribu"], nom_rect.x + 6, nom_rect.y + 5,
                  TEXT if ecran_demarrage["nom_edit"] else MUTED, small)
        hitboxes["nom"] = nom_rect
        py += 44
        for cle, libelle, minimum, maximum, pas in ecran_demarrage["champs"]:
            draw_text(screen, libelle, 60, py + 5, TEXT, small)
            moins = pygame.Rect(400, py, 24, 24)
            plus = pygame.Rect(500, py, 24, 24)
            pygame.draw.rect(screen, (54, 66, 83), moins, border_radius=3)
            pygame.draw.rect(screen, (54, 66, 83), plus, border_radius=3)
            draw_text(screen, "−", moins.x + 9, moins.y + 5, TEXT, small)
            draw_text(screen, "+", plus.x + 9, plus.y + 4, TEXT, small)
            valeur = ecran_demarrage[cle]
            valeur_img = cached_render(small, str(valeur), True, (160, 205, 255))
            screen.blit(valeur_img, (470 - valeur_img.get_width() // 2, py + 5))
            hitboxes.setdefault("champs", {})[cle] = (moins, plus, minimum, maximum, pas)
            py += 36
        draw_text(screen, "ZONES GÉOGRAPHIQUES PRÉSENTES", 60, py + 8, MUTED, small)
        py += 34
        colonnes = 3
        for index, nom in enumerate(ZONE_NOMS):
            colonne = index % colonnes
            case = pygame.Rect(60 + colonne * 170, py + (index // colonnes) * 30, 18, 18)
            pygame.draw.rect(screen, (54, 66, 83), case, border_radius=3)
            if ecran_demarrage["zones_actives"].get(nom, True):
                pygame.draw.rect(screen, GREEN, case.inflate(-6, -6), border_radius=2)
            draw_text(screen, nom, case.right + 8, case.y + 1, TEXT, small)
            hitboxes.setdefault("zones", {})[nom] = case
        py += 34 * ((len(ZONE_NOMS) + colonnes - 1) // colonnes) + 24
        bouton = pygame.Rect(60, py, 220, 44)
        pygame.draw.rect(screen, GREEN, bouton, border_radius=7)
        texte = cached_render(button_font, "DÉMARRER", True, (255, 255, 255))
        screen.blit(texte, (bouton.centerx - texte.get_width() // 2,
                            bouton.centery - texte.get_height() // 2))
        hitboxes["demarrer"] = bouton

    def draw_agent(surface, agent, rect):
        color = agent.couleur_lignee
        points = [world_to_screen(p, rect) for p in agent.trajectoire_visuelle]
        if len(points) > 1:
            pygame.draw.lines(surface, (*color, 120), False, points, 2)
        center = world_to_screen(agent.pos, rect)
        radius = max(5, int(7 * (0.7 + agent.genome.get("taille") * 0.6)))
        shape_points = [(center[0] + int(x * radius), center[1] + int(y * radius))
                        for x, y in agent._forme_locale]
        pygame.draw.polygon(surface, color, shape_points)
        pygame.draw.polygon(surface, (25, 30, 40), shape_points, 1)
        tribu = next((t for t in monde.tribus if t.id == agent.tribu_id), None)
        if tribu:
            pygame.draw.circle(surface, tribu.couleur, center, radius + 4, 2)

    def draw_object(surface, obj, rect):
        x, y = world_to_screen(obj["pos"], rect)
        shape, _, size_name, _, _ = obj["attributs"]
        radius = {"tres_petit": 5, "petit": 7, "moyen": 10,
                  "grand": 13, "tres_grand": 16}.get(size_name, 10)
        color = tuple(max(0, min(255, int(c * 255))) for c in obj["rgb"])
        known = obj["id"] in monde.dictionnaire_objets
        selected = obj["id"] == selected_id
        border = (20, 25, 34) if known else (115, 122, 132)
        width = 3 if selected else (2 if known else 1)
        if shape == "rectangle_fin":
            rect = pygame.Rect(x - radius, y - max(3, radius // 3), radius * 2, max(6, radius * 2 // 3))
            pygame.draw.rect(surface, color, rect)
            pygame.draw.rect(surface, border, rect, width)
        elif shape == "rond":
            pygame.draw.circle(surface, color, (x, y), radius)
            pygame.draw.circle(surface, border, (x, y), radius, width)
        elif shape == "carre":
            rect = pygame.Rect(x - radius, y - radius, radius * 2, radius * 2)
            pygame.draw.rect(surface, color, rect)
            pygame.draw.rect(surface, border, rect, width)
        else:
            nb_sommets = {"triangle": 3, "hexagone": 6, "etoile": 10}.get(shape, 4)
            points = []
            for index in range(nb_sommets):
                angle = -math.pi / 2 + index * 2 * math.pi / nb_sommets
                rayon_point = radius if shape != "etoile" or index % 2 == 0 else radius * 0.42
                points.append((x + math.cos(angle) * rayon_point, y + math.sin(angle) * rayon_point))
            pygame.draw.polygon(surface, color, points)
            pygame.draw.polygon(surface, border, points, width)
        # Les noms appris restent dans la mémoire des tribus, mais ne sont
        # plus affichés au-dessus des éléments du monde.

    def draw_panel(surface, x, y, width, height):
        tribu_hitboxes.clear()
        kiklos_hitboxes.clear()
        vocab_section_hitboxes.clear()
        graph_hitboxes.clear()
        monde_resume_hitbox["rect"] = None
        parametres_hitboxes.clear()
        parametres_apply_hitbox["rect"] = None
        pygame.draw.rect(surface, PANEL_BG, (x, y, width, height))
        px = x + 18
        draw_text(surface, "GOLABIA", px, y + 18, TEXT, title_font)

        # Navigation : informations instantanées, observatoire et fiche INFOS.
        tab_y = y + 58
        tab_width = (width - 36) // 3
        for index, (key, label) in enumerate((("monde", "MONDE"), ("observatoire", "OBSERVATOIRE"), ("vocabulaire", "VOCABULAIRE"))):
            tab = pygame.Rect(px + index * tab_width, tab_y, tab_width - 4, 30)
            active = vue_panneau == key
            pygame.draw.rect(surface, BLUE if active else (43, 51, 65), tab, border_radius=5)
            label_img = cached_render(small, label, True, TEXT if active else MUTED)
            surface.blit(label_img, (tab.centerx - label_img.get_width() // 2,
                                     tab.centery - label_img.get_height() // 2))

        content_top = tab_y + 44
        ch = max(0, height - content_top)
        scroll_precedent = min(
            scroll_panneau.get(vue_panneau, 0),
            max(0, contenu_hauteur.get(vue_panneau, 0) - ch),
        )
        cst = pygame.Surface((width, max(1, ch)), pygame.SRCALPHA)
        px = 18  # coordonnées horizontales relatives au panneau
        # Dessiner directement dans la fenêtre visible : pas de grande surface de contenu.
        py = -scroll_precedent
        tribu_rows = []
        kiklos_rows = []
        vocab_section_rows = []
        graph_rows = []
        monde_resume_row = None

        def stat_cell(cell_x, cell_y, cell_w, label, value):
            pygame.draw.rect(cst, (39, 47, 60), (cell_x, cell_y, cell_w, 36), border_radius=4)
            draw_text(cst, label, cell_x + 7, cell_y + 4, MUTED, tiny)
            value_img = cached_render(small, str(value), True, TEXT)
            cst.blit(value_img, (cell_x + 7, cell_y + 18))

        if vue_panneau == "observatoire":
            draw_text(cst, "TENDANCES — CLIQUEZ SUR UN GRAPHIQUE", px, py, MUTED, small)
            py += 25

            def draw_series_chart(chart_rect, key, label, color):
                pygame.draw.rect(cst, (35, 42, 54), chart_rect, border_radius=5)
                pygame.draw.rect(cst, (75, 85, 101), chart_rect, 1, border_radius=5)
                pygame.draw.line(cst, (75, 85, 101),
                                 (chart_rect.left + 8, chart_rect.bottom - 17),
                                 (chart_rect.right - 8, chart_rect.bottom - 17), 1)
                values = []
                for snapshot in historique_observatoire:
                    details = snapshot.get("tribus_detail", {})
                    values.append(sum(float(item.get(key, 0)) for item in details.values()))
                if len(values) >= 2:
                    maximum = max(1.0, float(max(values)))
                    points = []
                    for index, value in enumerate(values):
                        cx_graph = chart_rect.left + 8 + index * (chart_rect.width - 16) / (len(values) - 1)
                        cy_graph = chart_rect.bottom - 17 - (float(value) / maximum) * (chart_rect.height - 30)
                        points.append((int(cx_graph), int(cy_graph)))
                    pygame.draw.lines(cst, color, False, points, 2)
                draw_text(cst, f"{label} : {values[-1] if values else 0}",
                          chart_rect.left + 8, chart_rect.top + 5, TEXT, tiny)
                draw_text(cst, "Ouvrir en grand ↗", chart_rect.right - 104,
                          chart_rect.bottom - 17, MUTED, tiny)

            chart_configs = (
                ("population", "Kiklos vivants par tribu", GREEN),
                ("vocabulaire", "Mots du lexique tribal", ORANGE),
                ("memoire", "Observations en mémoire", BLUE),
            )
            chart_height = 78
            for index, (key, label, color) in enumerate(chart_configs):
                rect = pygame.Rect(px, py + index * 88, width - 36, chart_height)
                draw_series_chart(rect, key, label, color)
                graph_rows.append((rect, key))
            events_y = py + 278
            pygame.draw.line(cst, (65, 74, 88), (px, events_y), (width - 18, events_y), 1)
            draw_text(cst, "ÉVÉNEMENTS RÉCENTS", px, events_y + 10, MUTED, small)
            for index, log in enumerate(reversed(monde.logs[-16:])):
                event_text = str(log)
                if len(event_text) > 43:
                    event_text = event_text[:40] + "..."
                draw_text(cst, event_text, px, events_y + 34 + index * 19, TEXT, tiny)
                py = events_y + 34 + index * 19
            py += 40
        elif vue_panneau == "infos":
            draw_text(cst, "FICHE DE L'ÉLÉMENT SÉLECTIONNÉ", px, py, MUTED, small)
            py += 26
            rows = infos_du_element_selectionne()
            if not rows:
                draw_text(cst, "Cliquez un élément sur la carte :", px, py, MUTED, tiny)
                py += 18
                draw_text(cst, "kiklos, objet, plante, animal,", px, py, MUTED, tiny)
                py += 16
                draw_text(cst, "obstacle ou zone climatique.", px, py, MUTED, tiny)
                py += 16
            else:
                for label, value in rows:
                    draw_text(cst, label, px, py, MUTED, tiny)
                    value_img = cached_render(small, str(value), True, TEXT)
                    cst.blit(value_img, (px + 130, py))
                    py += 20
                py += 8
                pygame.draw.line(cst, (65, 74, 88), (px, py), (width - 18, py), 1)
                py += 9
                draw_text(cst, "NOMS DONNÉS", px, py, MUTED, small)
                py += 22
                appellations = noms_donnes_element_selectionne()
                if appellations:
                    for nom, origine in appellations:
                        draw_text(cst, f"« {nom} »", px + 7, py, TEXT, tiny)
                        py += 15
                        draw_text(cst, f"Connu par : {origine}", px + 15, py, MUTED, tiny)
                        py += 16
                else:
                    draw_text(cst, "Aucune appellation mémorisée.", px + 7, py, MUTED, tiny)
                    py += 18
                if selection and selection[0] == "kiklos":
                    registre = getattr(monde, "registre_agents", {agent.id: agent for agent in monde.agents})
                    agent_cible = registre.get(selection[1])
                    if agent_cible:
                        py += 10
                        pygame.draw.line(cst, (65, 74, 88), (px, py), (width - 18, py), 1)
                        py += 9
                        draw_text(cst, "GÉNÉALOGIE", px, py, MUTED, small)
                        py += 22
                        parents = [registre[pid] for pid in agent_cible.parents if pid in registre]
                        grands_parents = []
                        for parent in parents:
                            for grand_id in parent.parents:
                                grand = registre.get(grand_id)
                                if grand and grand.id not in {a.id for a in grands_parents}:
                                    grands_parents.append(grand)
                        enfants = sorted(
                            (registre[child_id] for child_id in
                             getattr(monde, "enfants_par_parent", {}).get(agent_cible.id, ())
                             if child_id in registre),
                            key=lambda a: a.id,
                        )
                        niveaux = [
                            ("Aïeux", sorted(grands_parents, key=lambda a: a.id)[:4]),
                            ("Parents", sorted(parents, key=lambda a: a.id)[:4]),
                            ("Kiklos", [agent_cible]),
                            ("Enfants", enfants[:4]),
                        ]
                        graph_left = px + 54
                        graph_right = width - 22
                        graph_width = max(1, graph_right - graph_left)
                        positions = {}
                        for niveau, (titre, personnes) in enumerate(niveaux):
                            cy = py + niveau * 43 + 12
                            draw_text(cst, titre, px, cy - 5, MUTED, tiny)
                            if not personnes:
                                draw_text(cst, "—", graph_left + 4, cy - 5, MUTED, tiny)
                                continue
                            for index, personne in enumerate(personnes):
                                cx = graph_left + (index + 0.5) * graph_width / len(personnes)
                                rect = pygame.Rect(int(cx - 25), int(cy - 12), 50, 24)
                                positions[personne.id] = (int(cx), cy, rect)
                        # Liens parent-enfant tracés derrière les nœuds.
                        for _, personnes in niveaux[1:]:
                            for personne in personnes:
                                if personne.id not in positions:
                                    continue
                                child_x, child_y, _ = positions[personne.id]
                                for parent_id in personne.parents:
                                    if parent_id in positions:
                                        parent_x, parent_y, _ = positions[parent_id]
                                        pygame.draw.line(cst, (105, 119, 139),
                                                         (parent_x, parent_y + 12),
                                                         (child_x, child_y - 12), 1)
                        for _, personnes in niveaux:
                            for personne in personnes:
                                if personne.id not in positions:
                                    continue
                                cx, cy, rect = positions[personne.id]
                                est_cible = personne.id == agent_cible.id
                                couleur = BLUE if est_cible else (48, 58, 72)
                                pygame.draw.rect(cst, couleur, rect, border_radius=5)
                                pygame.draw.rect(cst, (105, 119, 139), rect, 1, border_radius=5)
                                libelle = f"K{personne.id + 1} G{personne.generation}"
                                image_noeud = cached_render(tiny, libelle, True, TEXT)
                                cst.blit(image_noeud, (rect.centerx - image_noeud.get_width() // 2,
                                                       rect.centery - image_noeud.get_height() // 2))
                        py += 4 * 43 + 12
        elif vue_panneau == "vocabulaire":
            draw_text(cst, "VOCABULAIRE ÉMERGENT", px, py, MUTED, small)
            py += 24
            registre = getattr(monde, "registre_agents", {agent.id: agent for agent in monde.agents})
            agent_vocabulaire = None
            if selection and selection[0] == "kiklos":
                agent_vocabulaire = registre.get(selection[1])
            if agent_vocabulaire is None:
                agent_vocabulaire = next((agent for agent in monde.agents if agent.est_vivant()), None)

            def dessiner_entete_vocabulaire(cle, libelle):
                nonlocal py
                rect = pygame.Rect(px, py, width - 42, 22)
                pygame.draw.rect(cst, (39, 47, 60), rect, border_radius=4)
                symbole = "▸" if cle in vocab_sections_repliees else "▾"
                draw_text(cst, symbole, px + 6, py + 3, TEXT, tiny)
                draw_text(cst, libelle, px + 23, py + 3, TEXT, tiny)
                vocab_section_rows.append((rect, cle))
                py += 27
                return cle not in vocab_sections_repliees

            if dessiner_entete_vocabulaire("individuel", "LEXIQUE INDIVIDUEL"):
                if agent_vocabulaire is None:
                    draw_text(cst, "Aucun Kiklos disponible.", px + 8, py, MUTED, tiny)
                    py += 17
                else:
                    tribu_individu = next((t for t in monde.tribus if t.id == agent_vocabulaire.tribu_id), None)
                    nom_tribu = tribu_individu.nom if tribu_individu else "Sans tribu"
                    draw_text(cst, f"Kiklos {agent_vocabulaire.id + 1} · {nom_tribu}", px + 8, py, TEXT, tiny)
                    py += 16
                    mots_personnels = [
                        (categorie, attribut, entree)
                        for categorie, entrees in agent_vocabulaire.lexique_personnel.items()
                        for attribut, entree in entrees.items()
                    ]
                    if mots_personnels:
                        for categorie, attribut, entree in sorted(mots_personnels, key=lambda item: (item[0], item[1])):
                            mot = entree.get("mot", "?")
                            origine = entree.get("origine", "appris")
                            maitrise = float(entree.get("maitrise", 1.0))
                            draw_text(cst, f"{categorie} · {attribut} = {mot}", px + 8, py, TEXT, tiny)
                            py += 15
                            draw_text(cst, f"Origine : {origine} · maîtrise : {maitrise:.0%}", px + 16, py, MUTED, tiny)
                            py += 15
                    else:
                        draw_text(cst, "Aucun mot appris personnellement.", px + 8, py, MUTED, tiny)
                        py += 17
                    descriptions = getattr(agent_vocabulaire, "noms_kiklos_connus", {})
                    draw_text(cst, f"Kiklos étrangers décrits : {len(descriptions)}", px + 8, py, MUTED, tiny)
                    py += 17
                    for identifiant, description in sorted(descriptions.items()):
                        draw_text(cst, f"K{identifiant + 1} : {description}", px + 16, py, MUTED, tiny)
                        py += 15
                py += 7

            for tribu in monde.tribus:
                cle_section = f"tribu:{tribu.id}"
                if cle_section not in vocab_sections_initialisees:
                    vocab_sections_repliees.add(cle_section)
                    vocab_sections_initialisees.add(cle_section)
                libelle = f"{tribu.nom} · génération {tribu.generation}"
                if dessiner_entete_vocabulaire(cle_section, libelle):
                    draw_text(cst, f"Mémoire : {len(tribu.memoire_visuelle)} observations · {len(tribu.memoire_nav)} trajets",
                              px + 8, py, MUTED, tiny)
                    py += 17
                    mots_tribu = [
                        (str(category), str(attribute), str(word))
                        for category, entries in tribu.lexique_partage.items()
                        for attribute, word in entries.items()
                    ]
                    if mots_tribu:
                        for category, attribute, word in sorted(mots_tribu):
                            draw_text(cst, f"{category} · {attribute} = {word}", px + 8, py, MUTED, tiny)
                            py += 16
                    else:
                        draw_text(cst, "Lexique vide.", px + 8, py, MUTED, tiny)
                        py += 16
                    py += 6
        else:
            monde_resume_row = pygame.Rect(px, py, width - 42, 22)
            pygame.draw.rect(cst, (39, 47, 60), monde_resume_row, border_radius=4)
            draw_text(cst, "▸" if monde_resume_replie else "▾", px + 6, py + 3, TEXT, tiny)
            draw_text(cst, "MONDE", px + 24, py + 3, TEXT, small)
            py += 27
            if not monde_resume_replie:
                stats = [
                    ("Tour", monde.tour),
                    ("Carte", f"{WORLD_SIZE:g} × {WORLD_SIZE:g}"),
                    ("Kiklos vivants", monde.compter_kiklos_vivants()),
                    ("Kiklos créés", monde.compter_kiklos_total()),
                    ("Morts naturels", getattr(monde, "morts_naturels", 0)),
                    ("Morts de faim", getattr(monde, "morts_famine", 0)),
                    ("Morts (santé = 0)", getattr(monde, "morts_sante", 0)),
                    ("Générations", max((agent.generation for agent in monde.agents), default=0)),
                    ("Objets", len(monde.objets)),
                    ("Plantes", len(monde.plantes)),
                    ("Faune", len(monde.faune.animaux)),
                    ("Tribus", len(monde.tribus)),
                    ("Objets appris", len(monde.dictionnaire_objets)),
                    ("Éléments nommés", len(getattr(monde, "dictionnaire_elements", {}))),
                    ("Rumeurs", len(monde.rumeurs)),
                    ("Découvertes Zero-Shot", monde.nb_zero_shot),
                    ("Luminosité", f"{monde.luminosite():.2f}"),
                ]
                for label, value in stats:
                    draw_text(cst, label, px, py, MUTED, small)
                    value_img = cached_render(small, str(value), True, TEXT)
                    cst.blit(value_img, (width - 22 - value_img.get_width(), py))
                    py += 24
                py += 8
                pygame.draw.line(cst, (65, 74, 88), (px, py), (width - 18, py), 1)
                py += 10
            draw_text(cst, "KIKLOS PAR TRIBU", px, py, MUTED, small)
            py += 22
            registre = getattr(monde, "registre_agents", {agent.id: agent for agent in monde.agents})
            for tribu in _tribus_triees_par_population(monde):
                membres_historiques = getattr(tribu, "membres_historiques", tribu.membres)
                membres = sorted(
                    (registre[agent_id] for agent_id in membres_historiques
                     if agent_id in registre and registre[agent_id].est_vivant()),
                    key=lambda agent: agent.id,
                )
                vivants = membres
                repli = tribu.id in tribus_repliees
                row_rect = pygame.Rect(px, py, width - 42, 22)
                tribu_visible = py + 22 >= 0 and py <= ch
                if tribu_visible:
                    tribu_rows.append((row_rect, tribu.id))
                    pygame.draw.rect(cst, (39, 47, 60), row_rect, border_radius=4)
                    draw_text(cst, "▸" if repli else "▾", px + 4, py + 3, TEXT, tiny)
                    pygame.draw.circle(cst, tribu.couleur, (px + 24, py + 11), 5)
                    draw_text(cst, tribu.nom, px + 34, py + 3, TEXT, tiny)
                    morts_famine_tribu = getattr(tribu, "morts_famine", 0)
                    morts_naturels_tribu = getattr(tribu, "morts_naturels", 0)
                    morts_sante_tribu = getattr(tribu, "morts_sante", 0)
                    total_morts = max(0, len(membres_historiques) - len(vivants))
                    compte = (
                        f"{len(vivants)} / {len(membres_historiques)} / {total_morts} "
                        f"(nat:{morts_naturels_tribu}, faim:{morts_famine_tribu}, "
                        f"santé:{morts_sante_tribu})"
                    )
                    compte_img = cached_render(tiny, compte, True, MUTED)
                    cst.blit(compte_img, (width - 22 - compte_img.get_width(), py + 4))
                py += 27
                if repli:
                    continue
                for agent in membres:
                    ligne_debut = py
                    kiklos_visible = ligne_debut + 49 >= 0 and ligne_debut <= ch
                    if kiklos_visible:
                        pygame.draw.circle(cst, agent.couleur_lignee, (px + 7, py + 6), 4)
                        ligne_kiklos = pygame.Rect(px, py - 2, width - 42, 17)
                        kiklos_rows.append((ligne_kiklos, agent.id))
                        draw_text(cst, f"Kiklos {agent.id + 1} · G{agent.generation} · {agent.mode}",
                                  px + 17, py, TEXT, tiny)
                        emo = agent.emotions
                        emotional_line = f"Conf. {emo.confiance:.2f} Cur. {emo.curiosite:.2f} Calme {emo.calme:.2f} Soc. {emo.sociabilite:.2f}"
                        draw_text(cst, emotional_line, px + 17, py + 15, MUTED, tiny)
                        parents = "+".join(str(parent_id + 1) for parent_id in agent.parents) or "fondateur"
                        draw_text(cst, f"Energie {agent.energie:.0f} Santé {agent.sante:.0f} Âge {agent.age}/{agent.longevite} P:{parents}",
                                  px + 17, py + 30, MUTED, tiny)
                    py += 49
                py += 5

        # Barre de défilement verticale du panneau.
        contenu_hauteur[vue_panneau] = py + scroll_precedent + 24
        max_scroll = max(0, contenu_hauteur[vue_panneau] - ch)
        scroll_panneau[vue_panneau] = max(0, min(scroll_panneau.get(vue_panneau, 0), max_scroll))
        scroll = scroll_panneau[vue_panneau]
        zone_visible = pygame.Rect(x, content_top, width, ch)
        for cle, (moins, plus, minimum, maximum) in list(parametres_hitboxes.items()):
            parametres_hitboxes[cle] = (
                pygame.Rect(x + moins.x, content_top + moins.y + scroll_precedent - scroll, moins.width, moins.height),
                pygame.Rect(x + plus.x, content_top + plus.y + scroll_precedent - scroll, plus.width, plus.height),
                minimum, maximum,
            )
        nom_local = parametres_apply_hitbox.pop("nom_local", None)
        if nom_local is not None:
            parametres_apply_hitbox["nom_rect"] = pygame.Rect(
                x + nom_local.x, content_top + nom_local.y + scroll_precedent - scroll,
                nom_local.width, nom_local.height,
            )
        appliquer_local = parametres_apply_hitbox.pop("local", None)
        if appliquer_local is not None:
            parametres_apply_hitbox["rect"] = pygame.Rect(
                x + appliquer_local.x, content_top + appliquer_local.y + scroll_precedent - scroll,
                appliquer_local.width, appliquer_local.height,
            )
        for row_rect, tribu_id in tribu_rows:
            rect_ecran = pygame.Rect(
                x + row_rect.x, content_top + row_rect.y + scroll_precedent - scroll,
                row_rect.width, row_rect.height,
            ).clip(zone_visible)
            if rect_ecran.width > 0 and rect_ecran.height > 0:
                tribu_hitboxes.append((rect_ecran, tribu_id))
        for row_rect, cle_section in vocab_section_rows:
            rect_ecran = pygame.Rect(
                x + row_rect.x, content_top + row_rect.y + scroll_precedent - scroll,
                row_rect.width, row_rect.height,
            ).clip(zone_visible)
            if rect_ecran.width > 0 and rect_ecran.height > 0:
                vocab_section_hitboxes.append((rect_ecran, cle_section))
        for row_rect, graph_key in graph_rows:
            rect_ecran = pygame.Rect(
                x + row_rect.x, content_top + row_rect.y + scroll_precedent - scroll,
                row_rect.width, row_rect.height,
            ).clip(zone_visible)
            if rect_ecran.width > 0 and rect_ecran.height > 0:
                graph_hitboxes.append((rect_ecran, graph_key))
        if monde_resume_row is not None:
            monde_resume_hitbox["rect"] = pygame.Rect(
                x + monde_resume_row.x,
                content_top + monde_resume_row.y + scroll_precedent - scroll,
                monde_resume_row.width, monde_resume_row.height,
            ).clip(zone_visible)
        for row_rect, agent_id in kiklos_rows:
            rect_ecran = pygame.Rect(
                x + row_rect.x, content_top + row_rect.y + scroll_precedent - scroll,
                row_rect.width, row_rect.height,
            ).clip(zone_visible)
            if rect_ecran.width > 0 and rect_ecran.height > 0:
                kiklos_hitboxes.append((rect_ecran, agent_id))
        old_clip = surface.get_clip()
        surface.set_clip(pygame.Rect(x, content_top, width, ch))
        if ch > 0:
            surface.blit(cst, (x, content_top))
        dessiner_scrollbar(surface, x, width, content_top, ch, max_scroll)
        surface.set_clip(old_clip)

    def draw_graph_popup(surface):
        """Affiche en grand la tendance sélectionnée et son filtre par tribu."""
        nonlocal graph_popup_close_rect, graph_popup_filter_rects
        graph_popup_close_rect = None
        graph_popup_filter_rects = []
        if graph_popup is None:
            return

        largeur, hauteur = surface.get_size()
        voile = pygame.Surface((largeur, hauteur), pygame.SRCALPHA)
        voile.fill((5, 8, 14, 205))
        surface.blit(voile, (0, 0))
        popup_w = min(900, largeur - 48)
        popup_h = min(620, hauteur - 80)
        popup = pygame.Rect(0, 0, popup_w, popup_h)
        popup.center = (largeur // 2, hauteur // 2)
        pygame.draw.rect(surface, (29, 35, 46), popup, border_radius=10)
        pygame.draw.rect(surface, (105, 121, 145), popup, 2, border_radius=10)

        labels = {
            "population": "Évolution de la population par tribu",
            "vocabulaire": "Évolution du vocabulaire tribal",
            "memoire": "Évolution de la mémoire visuelle tribale",
        }
        draw_text(surface, labels.get(graph_popup, "Tendance"), popup.x + 22,
                  popup.y + 18, TEXT, title_font)
        graph_popup_close_rect = pygame.Rect(popup.right - 42, popup.y + 12, 28, 28)
        pygame.draw.rect(surface, (72, 82, 98), graph_popup_close_rect, border_radius=5)
        close_img = cached_render(small, "×", True, TEXT)
        surface.blit(close_img, (graph_popup_close_rect.centerx - close_img.get_width() // 2,
                                 graph_popup_close_rect.centery - close_img.get_height() // 2))

        filter_y = popup.y + 62
        filtres = [(None, "Toutes")]
        filtres.extend((tribu.id, tribu.nom) for tribu in monde.tribus)
        fx = popup.x + 22
        for identifiant, libelle in filtres:
            image = cached_render(tiny, libelle, True, TEXT)
            rect = pygame.Rect(fx, filter_y, max(64, image.get_width() + 18), 27)
            active = graph_popup_filter == identifiant
            pygame.draw.rect(surface, BLUE if active else (48, 58, 73), rect, border_radius=5)
            surface.blit(image, (rect.centerx - image.get_width() // 2,
                                 rect.centery - image.get_height() // 2))
            graph_popup_filter_rects.append((rect, identifiant))
            fx = rect.right + 7
            if fx > popup.right - 90:
                filter_y += 33
                fx = popup.x + 22

        graph_rect = pygame.Rect(
            popup.x + 55, filter_y + 48, popup.width - 90,
            popup.bottom - (filter_y + 48) - 70,
        )
        pygame.draw.rect(surface, (35, 42, 54), graph_rect, border_radius=5)
        for index in range(5):
            gy = graph_rect.bottom - 24 - index * (graph_rect.height - 44) / 4
            pygame.draw.line(surface, (63, 73, 89),
                             (graph_rect.left + 8, int(gy)),
                             (graph_rect.right - 8, int(gy)), 1)

        historique = list(historique_observatoire)
        tribus_a_tracer = [
            tribu for tribu in monde.tribus
            if graph_popup_filter is None or tribu.id == graph_popup_filter
        ]
        valeurs = []
        for tribu in tribus_a_tracer:
            serie = []
            for snapshot in historique:
                detail = snapshot.get("tribus_detail", {}).get(str(tribu.id), {})
                serie.append(float(detail.get(graph_popup, 0)))
            valeurs.append((tribu, serie))
        maximum = max((max(serie, default=0.0) for _, serie in valeurs), default=0.0)
        maximum = max(1.0, maximum)
        for tribu, serie in valeurs:
            if len(serie) < 2:
                continue
            points = []
            for index, valeur in enumerate(serie):
                cx = graph_rect.left + 12 + index * (graph_rect.width - 24) / (len(serie) - 1)
                cy = graph_rect.bottom - 24 - (valeur / maximum) * (graph_rect.height - 44)
                points.append((int(cx), int(cy)))
            pygame.draw.lines(surface, tribu.couleur, False, points, 3)
            for point in points[::max(1, len(points) // 20)]:
                pygame.draw.circle(surface, tribu.couleur, point, 3)

        if not historique:
            draw_text(surface, "Pas encore de données historiques.", graph_rect.x + 12,
                      graph_rect.centery, MUTED, small)
        else:
            draw_text(surface, f"Tour {historique[0]['tour']}", graph_rect.left,
                      graph_rect.bottom + 12, MUTED, tiny)
            draw_text(surface, f"Tour {historique[-1]['tour']}", graph_rect.right - 70,
                      graph_rect.bottom + 12, MUTED, tiny)
        draw_text(surface, f"Maximum observé : {maximum:.0f}", graph_rect.left,
                  graph_rect.top - 19, MUTED, tiny)
        if graph_popup_filter is None:
            legende = " · ".join(tribu.nom for tribu in tribus_a_tracer)
            if legende:
                draw_text(surface, legende[:110], popup.x + 22, popup.bottom - 27, MUTED, tiny)
        elif not valeurs or not valeurs[0][1]:
            draw_text(surface, "Aucune donnée pour cette tribu.", graph_rect.x + 12,
                      graph_rect.centery, MUTED, small)

    def nom_decor(cle):
        entree = monde.dictionnaire_elements.get(cle)
        return " ".join(entree["mots"]) if entree else None

    def trouver_selection(world_pos):
        """Retourne (type, id) pour l'élément le plus proche du clic sur la carte."""
        candidats = []
        for obj in monde.objets:
            candidats.append((math.dist(obj["pos"], world_pos), "objet", obj["id"], 8.0))
        for agent in monde.agents:
            if agent.est_vivant():
                candidats.append((math.dist(agent.pos, world_pos), "kiklos", agent.id, 9.0))
        for plante in monde.plantes:
            candidats.append((math.dist(plante.pos, world_pos), "plante", plante.id, 7.0))
        for animal in monde.faune.animaux:
            candidats.append((math.dist(animal.pos, world_pos), "animal", animal.id, 8.0))
        for ob in monde.obstacles:
            candidats.append((max(0.0, math.dist(ob.pos, world_pos) - ob.rayon), "obstacle", ob.id, 4.0))
        meilleure = None
        for dist, type_e, ident, portee in candidats:
            if dist <= portee and (meilleure is None or dist < meilleure[0]):
                meilleure = (dist, type_e, ident)
        if meilleure:
            return (meilleure[1], meilleure[2])
        return ("zone", monde.zone_at(world_pos).id)

    def _calculer_infos_du_element_selectionne():
        if not selection:
            return []
        type_e, ident = selection
        if type_e == "objet":
            obj = next((o for o in monde.objets if o["id"] == ident), None)
            if not obj:
                return []
            f_n, c_n, t_n, m_n, d_n = obj["attributs"]
            rows = [
                ("Type", "objet"), ("Identifiant", ident),
                ("Forme", f_n), ("Couleur", c_n), ("Taille", t_n),
                ("Mouvement", m_n), ("Déplacement", d_n),
                ("Position", f"({float(obj['pos'][0]):.0f}, {float(obj['pos'][1]):.0f})"),
            ]
            return rows
        if type_e == "kiklos":
            registre = getattr(monde, "registre_agents", {a.id: a for a in monde.agents})
            agent = registre.get(ident)
            if not agent:
                return []
            nom_tribu = next((t.nom for t in monde.tribus if t.id == agent.tribu_id), "sans tribu")
            emo = agent.emotions
            parents = "+".join(str(p + 1) for p in agent.parents) or "fondateur"
            grands_parents = sorted({
                grand_id
                for parent_id in agent.parents
                for parent in [registre.get(parent_id)]
                if parent is not None
                for grand_id in parent.parents
            })
            enfants_par_parent = getattr(monde, "enfants_par_parent", {})
            fratrie = sorted({
                frere_id
                for parent_id in agent.parents
                for frere_id in enfants_par_parent.get(parent_id, ())
                if frere_id != agent.id
            })
            enfants = sorted(enfants_par_parent.get(agent.id, ()))
            petits_enfants = sorted({
                petit_id
                for enfant_id in enfants
                for petit_id in enfants_par_parent.get(enfant_id, ())
            })
            def famille(ids):
                return ", ".join(f"K{identifiant + 1}" for identifiant in ids) if ids else "—"
            return [
                ("Type", "kiklos"), ("Identifiant", f"Kiklos {agent.id + 1}"),
                ("Génération", agent.generation), ("Tribu", nom_tribu),
                ("Mode", agent.mode), ("Énergie", f"{agent.energie:.0f}"),
                ("Santé", f"{agent.sante:.0f}"), ("Âge", f"{agent.age}/{agent.longevite}"),
                ("Parents", parents),
                ("Enfants", famille(enfants)),
                ("Confiance", f"{emo.confiance:.2f}"), ("Curiosité", f"{emo.curiosite:.2f}"),
                ("Calme", f"{emo.calme:.2f}"), ("Sociabilité", f"{emo.sociabilite:.2f}"),
                ("", ""),
                ("CARACTÉRISTIQUES (GÉNOME)", ""),
                ("Taille", f"{agent.genome.get('taille'):.2f}"),
                ("Forme", f"{agent.genome.nombre_sommets} sommets, courbure {agent.genome.courbure_signee:+.2f}"),
                ("Couleur de peau", f"teinte {agent.genome.get('couleur_peau'):.2f}"),
                ("Force", f"{agent.genome.get('force'):.2f}"),
                ("Défense", f"{agent.genome.get('defense'):.2f}"),
                ("Vitesse max", f"{agent.genome.get('vitesse_max'):.2f}"),
                ("Métabolisme", f"{agent.genome.get('metabolisme'):.2f}"),
                ("Longévité", f"{agent.genome.get('longevite'):.2f}"),
                ("Vision jour", f"{agent.genome.get('vision_jour'):.2f}"),
                ("Vision nuit", f"{agent.genome.get('vision_nuit'):.2f}"),
                ("Perception", f"{agent.genome.get('perception_radius'):.2f}"),
                ("Tolérance température", f"{agent.genome.get('tolerance_temperature'):.2f}"),
                ("Tolérance humidité", f"{agent.genome.get('tolerance_humidite'):.2f}"),
                ("Chronotype", agent.genome.chronotype),
                ("Régime alimentaire", f"{agent.genome.get('regime_alimentaire'):.2f} (végétarien → carnivore)"),
                ("Curiosité (gène)", f"{agent.genome.get('curiosite'):.2f}"),
                ("Sociabilité (gène)", f"{agent.genome.get('sociabilite'):.2f}"),
                ("Agressivité", f"{agent.genome.get('agressivite'):.2f}"),
                ("Tempérament", "agressif" if agent.genome.get("agressivite") >= 0.60 else "pacifique"),
                ("Descriptions étrangères", ", ".join(sorted(agent.noms_kiklos_connus.values())) or "aucune"),
                ("Altruisme", f"{agent.genome.get('altruisme'):.2f}"),
                ("Cohésion tribale", f"{agent.genome.get('cohesion_tribu'):.2f}"),
                ("Mémoire", f"{agent.genome.get('memoire'):.2f}"),
                ("Apprentissage", f"{agent.genome.get('taux_apprentissage'):.2f}"),
            ]
        if type_e == "plante":
            plante = next((p for p in monde.plantes if p.id == ident), None)
            if not plante:
                return []
            zone = next((z for z in monde.zones if z.id == plante.zone_id), None)
            return [
                ("Type", "plante"), ("Identifiant", plante.id),
                ("Énergie", f"{plante.energie:.0f}/{plante.energie_max:.0f}"),
                ("Taille", f"{plante.taille:.2f}"),
                ("Zone", zone.nom if zone else plante.zone_id),
            ]
        if type_e == "animal":
            animal = next((a for a in monde.faune.animaux if a.id == ident), None)
            if not animal:
                return []
            return [
                ("Type", "faune"), ("Identifiant", animal.id),
                ("Espèce", animal.espece),
                ("Régime", "carnivore" if animal.carnivore else "herbivore"),
                ("Énergie", f"{animal.energie:.0f}"), ("Santé", f"{animal.sante:.0f}"),
                ("Vitesse", f"{animal.vitesse:.2f}"),
            ]
        if type_e == "obstacle":
            ob = next((o for o in monde.obstacles if o.id == ident), None)
            if not ob:
                return []
            return [
                ("Type", "obstacle"), ("Identifiant", ob.id), ("Nature", ob.type),
                ("Rayon", f"{ob.rayon:.1f}"),
                ("Position", f"({float(ob.pos[0]):.0f}, {float(ob.pos[1]):.0f})"),
            ]
        if type_e == "zone":
            zone = next((z for z in monde.zones if z.id == ident), None)
            if not zone:
                return []
            return [
                ("Type", "zone climatique"), ("Identifiant", zone.id), ("Nom", zone.nom),
                ("Température", f"{zone.temperature:.2f}"), ("Humidité", f"{zone.humidite:.2f}"),
                ("Fertilité", f"{zone.fertilite:.2f}"), ("Rayon", f"{zone.rayon:.0f}"),
            ]
        return []

    def infos_du_element_selectionne():
        cle = (id(monde), selection, monde.tour)
        if infos_cache["key"] != cle:
            infos_cache["rows"] = _calculer_infos_du_element_selectionne()
            infos_cache["key"] = cle
        return infos_cache["rows"]

    def noms_donnes_element_selectionne():
        """Rassemble les appellations connues de l'élément et leur provenance."""
        if not selection:
            return []
        type_e, ident = selection
        noms = []
        if type_e == "kiklos":
            registre = getattr(monde, "registre_agents", {a.id: a for a in monde.agents})
            for observateur in registre.values():
                if observateur.id == ident:
                    continue
                nom = getattr(observateur, "noms_kiklos_connus", {}).get(ident)
                if nom:
                    noms.append((str(nom), f"Kiklos {observateur.id + 1}"))
            for tribu in monde.tribus:
                nom = getattr(tribu, "noms_individus", {}).get(ident)
                if nom:
                    noms.append((str(nom), f"Tribu {tribu.nom}"))
        else:
            cle_decor = {
                "plante": f"DECOR_{ident}",
                "animal": f"DECOR_ANIMAL_{ident}",
                "obstacle": f"DECOR_OBSTACLE_{ident}",
                "zone": f"DECOR_ZONE_{ident}",
            }.get(type_e)
            if cle_decor:
                for tribu in monde.tribus:
                    entree = getattr(tribu, "dictionnaire_elements", {}).get(cle_decor)
                    if entree:
                        phrase = " ".join(str(mot) for mot in entree.get("mots", ())).strip()
                        if phrase:
                            noms.append((phrase, f"Tribu {tribu.nom}"))
                registre = getattr(monde, "registre_agents", {a.id: a for a in monde.agents})
                for observateur in registre.values():
                    decor = getattr(observateur, "lexique_personnel", {}).get("decor", {})
                    entree = decor.get(cle_decor)
                    if entree:
                        phrase = " ".join(str(mot) for mot in entree.get("mots", ())).strip()
                        if phrase:
                            noms.append((phrase, f"Kiklos {observateur.id + 1}"))
            elif type_e == "objet":
                # Ne pas utiliser monde.dictionnaire_objets ici : cette propriété
                # agrège les registres et ne conserve que la première entrée trouvée.
                # Chaque tribu peut avoir appris une appellation différente du même objet.
                for tribu in monde.tribus:
                    entree = getattr(tribu, "dictionnaire_objets", {}).get(ident)
                    if not entree:
                        continue
                    mots = entree.get("mots", ())
                    if mots:
                        phrase = " ".join(str(mot) for mot in mots).strip()
                        if phrase:
                            noms.append((phrase, f"Tribu {tribu.nom}"))
        uniques = []
        vus = set()
        for nom, origine in noms:
            nom = " ".join(nom.split())
            cle_nom = (nom.casefold(), origine)
            if nom and cle_nom not in vus:
                vus.add(cle_nom)
                uniques.append((nom, origine))
        return uniques

    def dessiner_arbre_genealogique(surface, px, x, width, py, agent_id):
        """Affiche tous les ascendants et descendants connus du Kiklos sélectionné."""
        genealogie_hitboxes.clear()
        registre = getattr(monde, "registre_agents", {})
        agent = registre.get(agent_id)
        if agent is None:
            return py
        enfants_par_parent = getattr(monde, "enfants_par_parent", {})
        zone_visible = surface.get_clip()

        vus = {agent.id}
        niveaux_ascendants = []
        niveau = {agent.id}
        while niveau:
            parents = sorted({
                parent_id
                for identifiant in niveau
                for parent_id in getattr(registre.get(identifiant), "parents", ())
                if parent_id in registre and parent_id not in vus
            })
            if not parents:
                break
            niveaux_ascendants.append(parents)
            vus.update(parents)
            niveau = set(parents)

        vus_descendants = {agent.id}
        niveaux_descendants = []
        niveau = {agent.id}
        while niveau:
            enfants = sorted({
                enfant_id
                for identifiant in niveau
                for enfant_id in enfants_par_parent.get(identifiant, ())
                if enfant_id in registre and enfant_id not in vus_descendants
            })
            if not enfants:
                break
            niveaux_descendants.append(enfants)
            vus_descendants.update(enfants)
            niveau = set(enfants)

        niveaux = list(reversed(niveaux_ascendants)) + [[agent.id]] + niveaux_descendants
        draw_text(surface, "GÉNÉALOGIE COMPLÈTE", px, py, MUTED, tiny)
        py += 22
        centre_x = x + width / 2
        positions = []
        for index, ids in enumerate(niveaux):
            if index < len(niveaux_ascendants):
                generation = f"Aïeux · génération {index + 1}"
            elif index == len(niveaux_ascendants):
                generation = "Kiklos sélectionné"
            else:
                generation = f"Descendance · génération {index - len(niveaux_ascendants)}"
            draw_text(surface, f"{generation} ({len(ids)})", px, py, MUTED, tiny)
            py += 15
            espacement = (width - 34) / max(1, len(ids))
            debut = centre_x - espacement * (len(ids) - 1) / 2
            y_noeud = py + 7
            couche_positions = {}
            for i, identifiant in enumerate(ids):
                noeud = registre.get(identifiant)
                cx = debut + i * espacement
                vivant = noeud is not None and noeud.est_vivant()
                couleur = noeud.couleur_lignee if noeud is not None else (120, 126, 138)
                rayon = max(2, min(6, int(espacement / 3)))
                pygame.draw.circle(surface, couleur, (int(cx), int(y_noeud)), rayon)
                if not vivant:
                    pygame.draw.circle(surface, (90, 96, 108), (int(cx), int(y_noeud)), rayon, 1)
                if identifiant == agent.id:
                    pygame.draw.circle(surface, (30, 34, 44), (int(cx), int(y_noeud)), rayon + 3, 2)
                if zone_visible.collidepoint(int(cx), int(y_noeud)):
                    genealogie_hitboxes.append(
                        (pygame.Rect(int(cx) - 8, int(y_noeud) - 8, 16, 16), identifiant)
                    )
                couche_positions[identifiant] = (cx, y_noeud)
                if espacement >= 24:
                    etiquette = cached_render(tiny, f"K{identifiant + 1}", True, TEXT)
                    surface.blit(etiquette, (cx - etiquette.get_width() / 2, y_noeud + 8))
            positions.append((ids, couche_positions))
            py += 27
            if espacement < 24:
                identifiants = ", ".join(f"K{i + 1}" for i in ids)
                for ligne in envelopper_texte(identifiants, tiny, width - 34):
                    draw_text(surface, ligne, px + 2, py, TEXT, tiny)
                    py += 14

        for index in range(1, len(positions)):
            ids_bas, positions_bas = positions[index]
            _, positions_haut = positions[index - 1]
            for enfant_id in ids_bas:
                enfant = registre.get(enfant_id)
                if enfant is None:
                    continue
                for parent_id in getattr(enfant, "parents", ()):
                    if parent_id in positions_haut and enfant_id in positions_bas:
                        pygame.draw.line(
                            surface, (95, 108, 128),
                            positions_haut[parent_id], positions_bas[enfant_id], 1
                        )
        return py + 5

    def logs_du_kiklos(agent_id):
        """Retrouve les événements du Kiklos dans le journal global conservé."""
        numero = int(agent_id) + 1
        motifs = (
            re.compile(rf"\bKiklos\s+K?{numero}\b", re.IGNORECASE),
            re.compile(rf"\bK{numero}\b"),
            re.compile(rf"\bAg\.{numero}\b"),
            re.compile(rf"\bAgent\s+{numero}\b", re.IGNORECASE),
        )
        resultats = []
        for entree in monde.logs:
            message = str(entree)
            implique = any(motif.search(message) for motif in motifs)
            # Les événements de naissance mentionnent les parents sans toujours
            # répéter leur identifiant sous la forme K<n>.
            if not implique:
                correspondance = re.search(r"parents\s+([\d\s+×]+)", message, re.IGNORECASE)
                if correspondance:
                    implique = numero in [int(v) for v in re.findall(r"\d+", correspondance.group(1))]
            # Ancien format du log de rumeur : Ag.<id> utilisait un id à base zéro.
            if not implique and re.search(rf"\bAg\.{int(agent_id)}\)", message):
                implique = True
            if implique:
                resultats.append(message)
        return resultats

    def envelopper_texte(texte, police, largeur):
        """Découpe un événement en lignes adaptées à la largeur du panneau."""
        mots = str(texte).split()
        lignes = []
        ligne = ""
        for mot in mots:
            candidate = mot if not ligne else f"{ligne} {mot}"
            if ligne and police.size(candidate)[0] > largeur:
                lignes.append(ligne)
                ligne = mot
            else:
                ligne = candidate
        if ligne:
            lignes.append(ligne)
        return lignes or [""]

    def draw_info_panel(surface, x, y, width, height):
        """Panneau latéral Information avec trois onglets et défilement dédié."""
        nonlocal infos_scroll, infos_content_height
        pygame.draw.rect(surface, PANEL_BG, (x, y, width, height))
        px = x + 14
        draw_text(surface, "INFORMATION", px, y + 18, TEXT, title_font)

        onglets = (
            ("information", ("Information", "et caractéristiques")),
            ("genealogie", ("Généalogie",)),
            ("journal", ("Journal",)),
        )
        tab_y = y + 54
        tab_width = (width - 28) // 3
        infos_tab_hitboxes.clear()
        for index, (cle, lignes) in enumerate(onglets):
            rect = pygame.Rect(px + index * tab_width, tab_y, tab_width - 3, 38)
            infos_tab_hitboxes[cle] = rect
            active = infos_onglet == cle
            pygame.draw.rect(surface, BLUE if active else (43, 51, 65), rect, border_radius=5)
            if len(lignes) == 1:
                image = cached_render(tiny, lignes[0], True, TEXT if active else MUTED)
                surface.blit(image, (rect.centerx - image.get_width() // 2,
                                     rect.centery - image.get_height() // 2))
            else:
                for ligne_index, ligne in enumerate(lignes):
                    image = cached_render(tiny, ligne, True, TEXT if active else MUTED)
                    surface.blit(image, (rect.centerx - image.get_width() // 2,
                                         rect.y + 5 + ligne_index * 14))

        zone = pygame.Rect(x + 7, y + 98, width - 20, max(0, height - 106))
        old_clip = surface.get_clip()
        surface.set_clip(zone)
        py = zone.y - infos_scroll
        infos_hitboxes.clear()
        rows = infos_du_element_selectionne()

        if infos_onglet == "information":
            if not rows:
                draw_text(surface, "Aucun élément sélectionné.", px, py, MUTED, small)
                py += 22
                draw_text(surface, "Sélectionnez un Kiklos ou un", px, py, MUTED, tiny)
                py += 16
                draw_text(surface, "élément directement sur la carte.", px, py, MUTED, tiny)
                py += 20
            else:
                label_width = 106
                for label, value in rows:
                    if not label and not value:
                        py += 5
                        continue
                    if label:
                        draw_text(surface, label, px, py, MUTED, tiny)
                    valeur = str(value)
                    max_width = max(45, width - label_width - 26)
                    lignes = envelopper_texte(valeur, tiny, max_width)
                    for index, ligne in enumerate(lignes):
                        draw_text(surface, ligne, px + label_width, py + index * 15, TEXT, tiny)
                    py += max(17, len(lignes) * 15)

                # Les appellations sont affichées dans le véritable panneau
                # latéral Information (et non dans l'ancien panneau secondaire).
                py += 8
                pygame.draw.line(surface, (65, 74, 88), (px, py), (x + width - 18, py), 1)
                py += 9
                draw_text(surface, "NOMS DONNÉS", px, py, MUTED, small)
                py += 22
                appellations = noms_donnes_element_selectionne()
                if appellations:
                    for nom, origine in appellations:
                        for ligne in envelopper_texte(f"« {nom} »", tiny, width - 42):
                            draw_text(surface, ligne, px + 7, py, TEXT, tiny)
                            py += 15
                        for ligne in envelopper_texte(f"Connu par : {origine}", tiny, width - 50):
                            draw_text(surface, ligne, px + 15, py, MUTED, tiny)
                            py += 15
                        py += 3
                else:
                    draw_text(surface, "Aucune appellation mémorisée.", px + 7, py, MUTED, tiny)
                    py += 18

        elif infos_onglet == "genealogie":
            if selection and selection[0] == "kiklos":
                py = dessiner_arbre_genealogique(surface, px, x, width, py, selection[1])
            else:
                draw_text(surface, "La généalogie est disponible", px, py, MUTED, tiny)
                py += 16
                draw_text(surface, "pour un Kiklos sélectionné.", px, py, MUTED, tiny)
                py += 20

        elif infos_onglet == "journal":
            if selection and selection[0] == "kiklos":
                registre = getattr(monde, "registre_agents", {})
                agent_cible = registre.get(selection[1])
                evenements = logs_du_kiklos(agent_cible.id) if agent_cible else []
                draw_text(surface, f"JOURNAL DU KIKLOS ({len(evenements)})", px, py, MUTED, tiny)
                py += 22
                if not evenements:
                    draw_text(surface, "Aucun événement conservé.", px, py, MUTED, tiny)
                    py += 18
                else:
                    limite = 60
                    affiches = evenements[-limite:]
                    if len(evenements) > limite:
                        draw_text(surface, f"Derniers {limite} événements :", px, py, MUTED, tiny)
                        py += 16
                    for evenement in reversed(affiches):
                        for ligne in envelopper_texte("• " + evenement, tiny, width - 42):
                            draw_text(surface, ligne, px + 2, py, TEXT, tiny)
                            py += 15
                        py += 3
            else:
                draw_text(surface, "Le journal est disponible", px, py, MUTED, tiny)
                py += 16
                draw_text(surface, "pour un Kiklos sélectionné.", px, py, MUTED, tiny)
                py += 20

        infos_content_height = max(0, py - zone.y + infos_scroll)
        surface.set_clip(old_clip)
        up = pygame.Rect(x + width - 29, y + 18, 14, 14)
        down = pygame.Rect(x + width - 29, y + height - 25, 14, 14)
        infos_scroll_buttons["up"] = up
        infos_scroll_buttons["down"] = down
        pygame.draw.rect(surface, (65, 78, 96), up, border_radius=3)
        pygame.draw.rect(surface, (65, 78, 96), down, border_radius=3)
        surface.blit(cached_render(tiny, "▲", True, TEXT), (up.x + 1, up.y))
        surface.blit(cached_render(tiny, "▼", True, TEXT), (down.x + 1, down.y))
        max_scroll = max(0, infos_content_height - zone.height)
        infos_scroll = max(0, min(infos_scroll, max_scroll))

    def dessiner_scrollbar(surface, x_panel, width_panel, content_top, ch, max_scroll):
        """Barre de scroll up/down avec pouce draggable."""
        if ch <= 10:
            return
        track = pygame.Rect(x_panel + width_panel - 14, content_top + 2, 10, max(24, ch - 4))
        pygame.draw.rect(surface, (43, 51, 65), track, border_radius=4)
        contenu = max(ch, contenu_hauteur.get(vue_panneau, 0))
        thumb_h = max(24, int(track.height * min(1.0, ch / contenu)))
        pos = 0 if max_scroll <= 0 else int((scroll_panneau[vue_panneau] / max_scroll) * (track.height - thumb_h))
        thumb = pygame.Rect(track.x, track.y + pos, 10, thumb_h)
        up = pygame.Rect(track.x, track.y - 15, 10, 13)
        down = pygame.Rect(track.x, track.bottom + 2, 10, 13)
        scrollbar_rects["track"] = track
        scrollbar_rects["thumb"] = thumb
        scrollbar_rects["up"] = up
        scrollbar_rects["down"] = down
        scrollbar_rects["max_scroll"] = max_scroll
        for rect in (thumb, up, down):
            pygame.draw.rect(surface, (110, 124, 145), rect, border_radius=3)
        fleche_haut = cached_render(tiny, "▲", True, (30, 35, 44))
        fleche_bas = cached_render(tiny, "▼", True, (30, 35, 44))
        surface.blit(fleche_haut, (up.x + 1, up.y))
        surface.blit(fleche_bas, (down.x + 1, down.y))

    def draw():
        nonlocal creation_field_rects, creation_buttons, veil_surface, veil_surface_size
        width, height = screen.get_size()
        screen.fill(BACKGROUND)
        if monde is None:
            dessiner_ecran_demarrage()
            pygame.display.flip()
            return
        map_rect = map_rect_for(width, height)
        pygame.draw.rect(screen, MAP_BG, map_rect, border_radius=8)
        inner = map_rect.inflate(-26, -26)
        scale = min(inner.width, inner.height) / WORLD_SIZE * map_zoom
        prev_clip = screen.get_clip()
        screen.set_clip(map_rect)
        nonlocal fond_statique, fond_statique_key
        signature_obstacles = tuple(
            (ob.id, float(ob.pos[0]), float(ob.pos[1]), float(ob.rayon), ob.type)
            for ob in monde.obstacles
        )
        cle_fond = (screen.get_size(), tuple(map_rect), map_zoom,
                    map_pan["x"], map_pan["y"], signature_obstacles)
        if fond_statique is None or cle_fond != fond_statique_key:
            fond_statique = pygame.Surface(screen.get_size(), pygame.SRCALPHA)
            ancien_clip_fond = fond_statique.get_clip()
            fond_statique.set_clip(map_rect)
            for zone in monde.zones:
                sommets = [world_to_screen(point, inner) for point in zone.points]
                if len(sommets) >= 3:
                    pygame.draw.polygon(fond_statique, zone.couleur, sommets)
                else:
                    cz = world_to_screen(zone.centre, inner)
                    pygame.draw.circle(fond_statique, zone.couleur, cz, max(2, int(zone.rayon * scale)), 0)
            for ob in monde.obstacles:
                oc = world_to_screen(ob.pos, inner)
                couleur_ob = (124, 128, 136) if ob.type == "rocher" else (48, 108, 188)
                pygame.draw.circle(fond_statique, couleur_ob, oc, max(2, int(ob.rayon * scale)), 0)
                pygame.draw.circle(fond_statique, (25, 30, 40), oc, max(2, int(ob.rayon * scale)), 1)
            fond_statique.set_clip(ancien_clip_fond)
            fond_statique_key = cle_fond
        screen.blit(fond_statique, (0, 0))
        for plante in monde.plantes:
            px, py = world_to_screen(plante.pos, inner)
            rayon_plante = max(2, int(plante.taille * scale))
            pygame.draw.circle(screen, plante.couleur, (px, py), rayon_plante)
            pygame.draw.circle(screen, (35, 95, 48), (px, py), rayon_plante, 1)
        for animal in monde.faune.animaux:
            ax, ay = world_to_screen(animal.pos, inner)
            animal_color = (165, 82, 55) if animal.carnivore else (76, 145, 83)
            animal_radius = max(3, int(animal.rayon * scale))
            pygame.draw.circle(screen, animal_color, (ax, ay), animal_radius)
            pygame.draw.circle(screen, (35, 40, 48), (ax, ay), animal_radius, 1)
        for tribu in monde.tribus:
            home = world_to_screen(tribu.home, inner)
            rayon_territoire = max(8, int(RAYON_TERRITOIRE_TRIBU * scale))
            pygame.draw.circle(screen, tribu.couleur, home, rayon_territoire, 1)
            rayon_home = max(5, int(tribu.home_radius * scale))
            pygame.draw.circle(screen, tribu.couleur, home, rayon_home, 0)
            pygame.draw.circle(screen, (35, 40, 48), home, rayon_home, 2)
            nom_home = cached_render(tiny, f"{tribu.nom} · G{tribu.generation}", True, (25, 30, 40))
            screen.blit(nom_home, (home[0] - nom_home.get_width() // 2, home[1] - rayon_home - 14))
        # Les noms appris des éléments du monde ne sont volontairement pas rendus.
        for obj in monde.objets:
            draw_object(screen, obj, inner)
        for agent in monde.agents:
            draw_agent(screen, agent, inner)

        if selection:
            type_sel, id_sel = selection
            pos_sel = None
            if type_sel == "objet":
                pos_sel = next((o["pos"] for o in monde.objets if o["id"] == id_sel), None)
            elif type_sel == "kiklos":
                pos_sel = next((a.pos for a in monde.agents if a.id == id_sel and a.est_vivant()), None)
            elif type_sel == "plante":
                pos_sel = next((p.pos for p in monde.plantes if p.id == id_sel), None)
            elif type_sel == "animal":
                pos_sel = next((a.pos for a in monde.faune.animaux if a.id == id_sel), None)
            elif type_sel == "obstacle":
                pos_sel = next((o.pos for o in monde.obstacles if o.id == id_sel), None)
            elif type_sel == "zone":
                pos_sel = next((z.centre for z in monde.zones if z.id == id_sel), None)
            if pos_sel is not None:
                pygame.draw.circle(screen, (30, 34, 44), world_to_screen(pos_sel, inner), 12, 2)

        luminosite = monde.luminosite()
        if luminosite < 0.999:
            if veil_surface_size != screen.get_size():
                veil_surface = pygame.Surface(screen.get_size(), pygame.SRCALPHA)
                veil_surface_size = screen.get_size()
            veil_surface.fill((8, 10, 24, int((1.0 - luminosite) * 150)))
            screen.blit(veil_surface, (0, 0))
        screen.set_clip(prev_clip)

        panel_x = width - PANEL_WIDTH - INFO_PANEL_WIDTH
        draw_panel(screen, panel_x, 0, PANEL_WIDTH, height - BOTTOM_HEIGHT)
        draw_info_panel(screen, width - INFO_PANEL_WIDTH, 0, INFO_PANEL_WIDTH, height - BOTTOM_HEIGHT)
        pygame.draw.rect(screen, (17, 21, 29), (0, height - BOTTOM_HEIGHT, width, BOTTOM_HEIGHT))
        rects = button_rects(width, height)
        controls = [
            ("play_pause", "Play" if paused else "Pause", GREEN if paused else ORANGE),
            ("reset", "Reset", RED if paused else (75, 81, 91)),
        ]
        for key, label, color in controls:
            r = rects[key]
            pygame.draw.rect(screen, color, r, border_radius=7)
            text_color = (255, 255, 255) if key != "reset" or paused else (155, 160, 168)
            screen.blit(cached_render(button_font, label, True, text_color),
                        (r.centerx - button_font.size(label)[0] // 2, r.centery - 10))
        for key, label in (("slower", "−"), ("faster", "+")):
            r = rects[key]
            pygame.draw.rect(screen, BLUE, r, border_radius=7)
            screen.blit(cached_render(title_font, label, True, (255, 255, 255)),
                        (r.centerx - 7, r.centery - 14))
        draw_text(screen, f"Vitesse : {speed:g}x", 402, height - BOTTOM_HEIGHT + 31, TEXT, small)
        draw_text(screen, status_message, 545, height - BOTTOM_HEIGHT + 31, MUTED, small)

        if context_menu:
            mx, my = context_menu.topleft
            pygame.draw.rect(screen, (35, 42, 55), context_menu, border_radius=6)
            pygame.draw.rect(screen, (95, 108, 128), context_menu, 1, border_radius=6)
            draw_text(screen, "AJOUTER UN ELEMENT", mx + 10, my + 8, TEXT, tiny)
            actions = (
                ("Ajouter une plante", GREEN),
                ("Ajouter un herbivore", GREEN),
                ("Ajouter un prédateur", ORANGE),
                ("Ajouter un obstacle", ORANGE),
                ("Créer un objet", BLUE),
                ("Ajouter une nouvelle tribu", (190, 145, 235)),
            )
            for idx, (label, color) in enumerate(actions):
                row = pygame.Rect(mx + 7, my + 27 + idx * 27, context_menu.width - 14, 24)
                pygame.draw.rect(screen, (48, 58, 73), row, border_radius=4)
                draw_text(screen, label, mx + 14, my + 31 + idx * 27, color, tiny)
            pygame.draw.line(screen, (95, 108, 128), (mx + 8, my + 193), (mx + context_menu.width - 8, my + 193), 1)
            draw_text(screen, "Supprimer l'objet sélectionné", mx + 10, my + 201,
                      TEXT if selected_id else MUTED, tiny)
        if creation_dialog:
            overlay = pygame.Surface(screen.get_size(), pygame.SRCALPHA)
            overlay.fill((5, 8, 14, 175))
            screen.blit(overlay, (0, 0))
            dialog = pygame.Rect(0, 0, 430, 640)
            dialog.center = (width // 2, height // 2)
            pygame.draw.rect(screen, (35, 42, 55), dialog, border_radius=10)
            pygame.draw.rect(screen, (115, 130, 152), dialog, 2, border_radius=10)
            titre = cached_render(title_font, "CONFIGURATION — " + creation_dialog["label"], True, TEXT)
            screen.blit(titre, (dialog.x + 18, dialog.y + 14))
            creation_field_rects = []
            viewport = pygame.Rect(dialog.x + 10, dialog.y + 54, dialog.width - 20, dialog.height - 116)
            old_clip = screen.get_clip()
            screen.set_clip(viewport)
            creation_scroll = int(creation_dialog.get("scroll", 0))
            for index, (key, value) in enumerate(creation_dialog["values"].items()):
                y = dialog.y + 58 + index * 42 - creation_scroll
                row = pygame.Rect(dialog.x + 16, y, dialog.width - 32, 34)
                if not viewport.colliderect(row):
                    continue
                pygame.draw.rect(screen, (48, 58, 73), row, border_radius=5)
                label = cached_render(tiny, key.replace("_", " ").capitalize(), True, TEXT)
                screen.blit(label, (row.x + 10, row.y + 9))
                libelles_objet = {
                    "carre": "carré", "rond": "rond", "triangle": "triangle",
                    "rectangle_fin": "rectangle fin", "hexagone": "hexagone",
                    "etoile": "étoile", "rouge_cerise": "rouge cerise",
                    "rouge_framboise": "rouge framboise", "vert_pomme": "vert pomme",
                    "vert_emeraude": "vert émeraude", "bleu_ciel": "bleu ciel",
                    "bleu_cobalt": "bleu cobalt", "bleu_marine": "bleu marine",
                    "tres_petit": "très petit", "petit": "petit", "moyen": "moyen",
                    "grand": "grand", "tres_grand": "très grand",
                }
                shown = libelles_objet.get(str(value), str(value).replace("_", " "))
                value_surface = cached_render(small, shown, True, (160, 205, 255))
                screen.blit(value_surface, (row.right - value_surface.get_width() - 34, row.y + 7))
                creation_field_rects.append((row, key))
            screen.set_clip(old_clip)
            by = dialog.bottom - 48
            creation_buttons = {
                "cancel": pygame.Rect(dialog.x + 18, by, 105, 34),
                "random": pygame.Rect(dialog.centerx - 52, by, 104, 34),
                "create": pygame.Rect(dialog.right - 140, by, 122, 34),
            }
            pygame.draw.rect(screen, RED, creation_buttons["cancel"], border_radius=5)
            pygame.draw.rect(screen, BLUE, creation_buttons["random"], border_radius=5)
            pygame.draw.rect(screen, GREEN, creation_buttons["create"], border_radius=5)
            draw_text(screen, "Cancel", creation_buttons["cancel"].x + 27, by + 8, TEXT, tiny)
            draw_text(screen, "Random", creation_buttons["random"].x + 27, by + 8, TEXT, tiny)
            draw_text(screen, "Create", creation_buttons["create"].x + 36, by + 8, TEXT, tiny)
        draw_graph_popup(screen)
        pygame.display.flip()

    while running:
        dt = clock.tick(FPS)
        width, height = screen.get_size()
        map_rect = map_rect_for(width, height)
        inner = map_rect.inflate(-26, -26)
        rects = button_rects(width, height)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
                continue
            if monde is None:
                gerer_evenement_demarrage(event)
                continue
            elif event.type == pygame.VIDEORESIZE:
                screen = pygame.display.set_mode(event.size, pygame.RESIZABLE)
            elif event.type == pygame.KEYDOWN:
                if nom_tribu_en_edition and vue_panneau == "monde":
                    if event.key == pygame.K_RETURN:
                        nom_tribu_en_edition = False
                    elif event.key == pygame.K_BACKSPACE:
                        parametres_edites["nom_tribu"] = parametres_edites["nom_tribu"][:-1]
                    elif event.unicode and event.unicode.isprintable() and len(parametres_edites["nom_tribu"]) < 18:
                        parametres_edites["nom_tribu"] += event.unicode
                elif creation_dialog and event.key in (pygame.K_PAGEUP, pygame.K_PAGEDOWN):
                    max_scroll = max(0, len(creation_dialog["values"]) * 42 - (640 - 116))
                    direction = -1 if event.key == pygame.K_PAGEUP else 1
                    creation_dialog["scroll"] = max(0, min(max_scroll, creation_dialog.get("scroll", 0) + direction * 420))
                elif event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key == pygame.K_ESCAPE:
                    context_menu = None
                    creation_dialog = None
                    graph_popup = None
                    graph_popup_filter = None
                elif event.key in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
                    speed = min(8.0, speed * 2)
                elif event.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                    speed = max(0.25, speed / 2)
            elif event.type == pygame.MOUSEBUTTONDOWN:
                if event.button == 1:
                    if graph_popup is not None:
                        if graph_popup_close_rect and graph_popup_close_rect.collidepoint(event.pos):
                            graph_popup = None
                            graph_popup_filter = None
                        else:
                            filtre = next(
                                (identifiant for rect, identifiant in graph_popup_filter_rects
                                 if rect.collidepoint(event.pos)),
                                "__aucun__",
                            )
                            if filtre != "__aucun__":
                                graph_popup_filter = filtre
                        continue
                    if creation_dialog:
                        if creation_buttons.get("cancel") and creation_buttons["cancel"].collidepoint(event.pos):
                            creation_dialog = None
                            continue
                        if creation_buttons.get("random") and creation_buttons["random"].collidepoint(event.pos):
                            randomiser_valeurs_creation(
                                creation_dialog["kind"], creation_dialog["values"]
                            )
                            status_message = "Paramètres aléatoires générés"
                            continue
                        if creation_buttons.get("create") and creation_buttons["create"].collidepoint(event.pos):
                            kind = creation_dialog["kind"]
                            values = creation_dialog["values"]
                            pos = creation_dialog["pos"]
                            nouvel_element = None
                            type_selection = kind
                            libelle = creation_dialog["label"]
                            if kind == "plante":
                                nouvel_element = monde.ajouter_plante(pos)
                                if nouvel_element:
                                    nouvel_element.energie = float(values["energie"])
                                    nouvel_element.taux_croissance = float(values["croissance"])
                                    nouvel_element.taille = float(values["taille"])
                            elif kind in ("herbivore", "predateur"):
                                nouvel_element = (monde.faune.ajouter_herbivore(monde, pos)
                                                  if kind == "herbivore"
                                                  else monde.faune.ajouter_predateur(monde, pos))
                                if nouvel_element:
                                    nouvel_element.energie = float(values["energie"])
                                    nouvel_element.sante = float(values["sante"])
                                    nouvel_element.rayon = float(values["rayon"])
                                    nouvel_element.taille = float(values["taille"])
                                    nouvel_element.vitesse = float(values["vitesse"])
                                    nouvel_element.fuite = float(values["fuite"])
                                    nouvel_element.valeur_nutritive = float(values["nutrition"])
                            elif kind == "obstacle":
                                nouvel_element = monde.ajouter_obstacle(pos)
                                if nouvel_element:
                                    nouvel_element.rayon = float(values["rayon"])
                                    nouvel_element.type = values["type"]
                            elif kind == "objet":
                                nouvel_element = monde.ajouter_objet(pos=pos, attributs=values.copy())
                            elif kind == "tribu":
                                genes = {}
                                for key, value in values.items():
                                    if not key.startswith("gene_"):
                                        continue
                                    gene = key[5:]
                                    if isinstance(value, str):
                                        value = encoder_choix_gene(gene, value)
                                    genes[gene] = value
                                palette_tribus = {
                                    "ambre": (218, 164, 75), "bleu": (70, 130, 210),
                                    "vert": (70, 165, 105), "violet": (155, 105, 195),
                                    "rouge": (205, 85, 90), "gris": (145, 150, 160),
                                }
                                nouvel_element = monde.ajouter_nouvelle_tribu(
                                    pos, nombre_fondateurs=int(values["fondateurs"]),
                                    home_radius=float(values["rayon_home"]),
                                    genes_fondateurs=genes,
                                    couleur=palette_tribus[values["couleur_tribu"]],
                                )
                            if nouvel_element is None:
                                status_message = "Création impossible à cet emplacement"
                            elif kind == "tribu":
                                selection = None
                                selected_id = None
                                status_message = f"Tribu {nouvel_element.nom} créée"
                            else:
                                identifiant = nouvel_element if kind == "objet" else nouvel_element.id
                                selection = (("animal" if kind in ("herbivore", "predateur") else kind), identifiant)
                                selected_id = identifiant if kind == "objet" else None
                                status_message = f"{libelle} créé et sélectionné"
                            creation_dialog = None
                            continue
                        for field_rect, field_key in creation_field_rects:
                            if field_rect.collidepoint(event.pos):
                                values = creation_dialog["values"]
                                if field_key in ("forme", "couleur", "mouvement", "deplacement", "type", "gene_chronotype", "gene_regime_alimentaire", "couleur_tribu") or (field_key == "taille" and creation_dialog["kind"] == "objet"):
                                    choices = {
                                        "forme": ["carre", "rond", "triangle", "rectangle_fin", "hexagone", "etoile"],
                                        "couleur": ["rouge_cerise", "rouge_framboise", "bordeaux", "orange", "jaune", "vert_pomme", "vert_emeraude", "turquoise", "cyan", "bleu_ciel", "bleu_cobalt", "bleu_marine", "violet", "magenta", "rose", "marron", "noir", "blanc"],
                                        "taille": ["tres_petit", "petit", "moyen", "grand", "tres_grand"],
                                        "mouvement": ["statique", "oscille", "vibre"],
                                        "deplacement": ["immobile", "lent", "rapide"],
                                        "type": ["rocher", "eau"],
                                        "gene_chronotype": ["diurne", "crépusculaire", "nocturne"],
                                        "gene_regime_alimentaire": ["herbivore", "omnivore", "carnivore"],
                                        "couleur_tribu": ["ambre", "bleu", "vert", "violet", "rouge", "gris"],
                                    }[field_key]
                                    values[field_key] = choices[(choices.index(values[field_key]) + (-1 if event.pos[0] < field_rect.centerx else 1)) % len(choices)]
                                else:
                                    if field_key.startswith("gene_"):
                                        step, minimum, maximum = 0.05, 0.0, 1.0
                                    else:
                                        step = 1.0 if field_key in ("fondateurs", "rayon_home", "rayon") else 0.1
                                        maximum = 20 if field_key == "fondateurs" else (40 if field_key in ("rayon_home", "rayon") else 150)
                                        minimum = 2 if field_key == "fondateurs" else (4 if field_key in ("rayon_home", "rayon") else 0)
                                    direction = -1 if event.pos[0] < field_rect.centerx else 1
                                    values[field_key] = max(minimum, min(maximum, float(values[field_key]) + direction * step))
                                break
                        continue
                    if context_menu and context_menu.collidepoint(event.pos):
                        choice = event.pos[1] - context_menu.y
                        if context_world_pos is not None and 27 <= choice < 189:
                            wx, wy = context_world_pos
                            action = min(5, (choice - 27) // 27)
                            configurations = [
                                ("Plante", "plante", {"energie": 100.0, "croissance": 0.45, "taille": 3.0}),
                                ("Herbivore", "herbivore", {"energie": 55.0, "sante": 100.0, "rayon": 2.4, "taille": 0.75, "vitesse": 0.75, "fuite": 0.85, "nutrition": 18.0}),
                                ("Prédateur", "predateur", {"energie": 75.0, "sante": 100.0, "rayon": 3.2, "taille": 1.15, "vitesse": 1.15, "fuite": 0.35, "nutrition": 28.0}),
                                ("Obstacle", "obstacle", {"rayon": 6.0, "type": "rocher"}),
                                ("Objet", "objet", creation_choices.copy()),
                                ("Tribu", "tribu", {
                                    "fondateurs": 3, "rayon_home": 18.0,
                                    "couleur_tribu": "ambre",
                                    **{
                                        f"gene_{gene}": (
                                            "diurne" if gene == "chronotype" else
                                            "herbivore" if gene == "regime_alimentaire" else
                                            value
                                        )
                                        for gene, value in GENES_DEFAUT.items()
                                    },
                                }),
                            ]
                            label_dialog, kind_dialog, values_dialog = configurations[action]
                            creation_dialog = {
                                "label": label_dialog, "kind": kind_dialog,
                                "pos": (wx, wy), "values": values_dialog, "scroll": 0,
                            }
                            context_menu = None
                            continue
                        elif choice >= 193 and selected_id:
                            monde.supprimer_objet(selected_id)
                            selected_id = None
                            selection = None
                            status_message = "Objet supprimé"
                            context_menu = None
                        continue
                    context_menu = None
                    onglet_infos_clique = next(
                        (cle for cle, rect in infos_tab_hitboxes.items() if rect.collidepoint(event.pos)),
                        None,
                    )
                    if onglet_infos_clique:
                        infos_onglet = onglet_infos_clique
                        infos_scroll = 0
                        continue
                    if vue_panneau == "observatoire":
                        graph_clique = next(
                            (cle for rect, cle in graph_hitboxes if rect.collidepoint(event.pos)),
                            None,
                        )
                        if graph_clique:
                            graph_popup = graph_clique
                            graph_popup_filter = None
                            continue
                    if vue_panneau == "monde" and monde_resume_hitbox.get("rect") \
                            and monde_resume_hitbox["rect"].collidepoint(event.pos):
                        monde_resume_replie = not monde_resume_replie
                        scroll_panneau["monde"] = 0
                        continue
                    if vue_panneau == "vocabulaire":
                        section_cliquee = next(
                            (cle for rect, cle in vocab_section_hitboxes if rect.collidepoint(event.pos)),
                            None,
                        )
                        if section_cliquee:
                            if section_cliquee in vocab_sections_repliees:
                                vocab_sections_repliees.remove(section_cliquee)
                            else:
                                vocab_sections_repliees.add(section_cliquee)
                            scroll_panneau["vocabulaire"] = 0
                            continue
                    if infos_scroll_buttons.get("up") and infos_scroll_buttons["up"].collidepoint(event.pos):
                        infos_scroll = max(0, infos_scroll - 90)
                        continue
                    if infos_scroll_buttons.get("down") and infos_scroll_buttons["down"].collidepoint(event.pos):
                        infos_scroll = min(max(0, infos_content_height - (height - BOTTOM_HEIGHT - 106)), infos_scroll + 90)
                        continue
                    noeud_genealogique = next(
                        (ident for rect, ident in genealogie_hitboxes if rect.collidepoint(event.pos)),
                        None,
                    )
                    if noeud_genealogique is not None:
                        selection = ("kiklos", noeud_genealogique)
                        selected_id = None
                        status_message = f"Kiklos {noeud_genealogique + 1} sélectionné — fiche actualisée"
                        continue
                    panel_left = width - PANEL_WIDTH - INFO_PANEL_WIDTH
                    if (panel_left + 18 <= event.pos[0] < panel_left + PANEL_WIDTH - 18
                            and 58 <= event.pos[1] < 88):
                        onglets = ("monde", "observatoire", "vocabulaire")
                        largeur_onglet = (PANEL_WIDTH - 36) // 3
                        index_onglet = min(2, (event.pos[0] - (panel_left + 18)) // largeur_onglet)
                        vue_panneau = onglets[index_onglet]
                    elif (vue_panneau == "monde" and parametres_apply_hitbox.get("nom_rect")
                          and parametres_apply_hitbox["nom_rect"].collidepoint(event.pos)):
                        nom_tribu_en_edition = True
                    elif vue_panneau == "monde" and any(
                        moins.collidepoint(event.pos) or plus.collidepoint(event.pos)
                        for moins, plus, _, _ in parametres_hitboxes.values()
                    ):
                        for cle, (moins, plus, minimum, maximum) in parametres_hitboxes.items():
                            if moins.collidepoint(event.pos):
                                parametres_edites[cle] = max(minimum, int(parametres_edites[cle]) - 1)
                            elif plus.collidepoint(event.pos):
                                parametres_edites[cle] = min(maximum, int(parametres_edites[cle]) + 1)
                        scroll_panneau["monde"] = 0
                    elif (vue_panneau == "monde" and parametres_apply_hitbox["rect"]
                          and parametres_apply_hitbox["rect"].collidepoint(event.pos)):
                        monde = MondeDynamique2D(
                            mode_couleurs=MODE_COULEURS_MONDE,
                            parametres=parametres_edites,
                        )
                        parametres_edites = dict(monde.parametres_initiaux)
                        historique_observatoire = [_snapshot_observatoire(monde)]
                        accumulator = 0
                        paused = True
                        selection = None
                        selected_id = None
                        tribus_repliees.clear()
                        vocab_sections_repliees = {"individuel"}
                        vocab_sections_initialisees.clear()
                        monde_resume_replie = True
                        graph_popup = None
                        graph_popup_filter = None
                        status_message = "Paramètres appliqués — nouveau monde initialisé"
                    elif scrollbar_rects.get("up") and scrollbar_rects["up"].collidepoint(event.pos):
                        defiler(-45)
                    elif scrollbar_rects.get("down") and scrollbar_rects["down"].collidepoint(event.pos):
                        defiler(45)
                    elif scrollbar_rects.get("thumb") and scrollbar_rects["thumb"].collidepoint(event.pos):
                        drag_scrollbar = True
                    elif any(rect.collidepoint(event.pos) for rect, _ in tribu_hitboxes):
                        tribu_id = next(tid for rect, tid in tribu_hitboxes if rect.collidepoint(event.pos))
                        if tribu_id in tribus_repliees:
                            tribus_repliees.remove(tribu_id)
                        else:
                            tribus_repliees.add(tribu_id)
                    elif any(rect.collidepoint(event.pos) for rect, _ in kiklos_hitboxes):
                        agent_id = next(
                            ident for rect, ident in kiklos_hitboxes
                            if rect.collidepoint(event.pos)
                        )
                        selection = ("kiklos", agent_id)
                        selected_id = None
                        status_message = f"Kiklos {agent_id + 1} sélectionné — fiche à droite"
                    elif rects["play_pause"].collidepoint(event.pos):
                        paused = not paused
                        status_message = "Simulation en pause" if paused else "Simulation en cours"
                    elif rects["reset"].collidepoint(event.pos):
                        if paused:
                            monde = None
                            selection = None
                            selected_id = None
                            accumulator = 0
                            context_menu = None
                            creation_dialog = None
                            scroll_panneau = {"monde": 0, "observatoire": 0, "infos": 0, "vocabulaire": 0}
                            tribus_repliees.clear()
                            vocab_sections_repliees = {"individuel"}
                            vocab_sections_initialisees.clear()
                            monde_resume_replie = True
                            graph_popup = None
                            graph_popup_filter = None
                    elif rects["slower"].collidepoint(event.pos):
                        speed = max(0.25, speed / 2)
                    elif rects["faster"].collidepoint(event.pos):
                        speed = min(8.0, speed * 2)
                    elif inner.collidepoint(event.pos):
                        world_pos = screen_to_world(event.pos, inner)
                        selection = trouver_selection(world_pos)
                        selected_id = selection[1] if selection and selection[0] == "objet" else None
                        if selection:
                            status_message = "Élément sélectionné — fiche actualisée à droite"
                elif event.button == 3 and inner.collidepoint(event.pos):
                    context_world_pos = screen_to_world(event.pos, inner)
                    creation_choices = {"forme": "rond", "couleur": "bleu_cobalt", "taille": "petit", "mouvement": "statique", "deplacement": "immobile"}
                    menu_x = min(event.pos[0], width - 285)
                    menu_y = min(event.pos[1], height - BOTTOM_HEIGHT - 255)
                    creation_dialog = None
                    context_menu = pygame.Rect(max(5, menu_x), max(5, menu_y), 250, 230)
            elif event.type == pygame.MOUSEBUTTONUP:
                drag_scrollbar = False
            elif event.type == pygame.MOUSEMOTION and drag_scrollbar:
                track = scrollbar_rects.get("track")
                thumb = scrollbar_rects.get("thumb")
                max_scroll = scrollbar_rects.get("max_scroll", 0)
                if track and thumb and max_scroll > 0:
                    ratio = (event.pos[1] - thumb.height / 2 - track.y) / max(1, track.height - thumb.height)
                    scroll_panneau[vue_panneau] = max(0, min(int(ratio * max_scroll), max_scroll))
            elif event.type == pygame.MOUSEWHEEL:
                if graph_popup is not None:
                    continue
                if creation_dialog:
                    max_scroll = max(0, len(creation_dialog["values"]) * 42 - (640 - 116))
                    creation_dialog["scroll"] = max(
                        0, min(max_scroll, creation_dialog.get("scroll", 0) - int(event.y * 42))
                    )
                else:
                    mouse_x, mouse_y = pygame.mouse.get_pos()
                    main_panel = pygame.Rect(
                        width - PANEL_WIDTH - INFO_PANEL_WIDTH, 0,
                        PANEL_WIDTH, height - BOTTOM_HEIGHT
                    )
                    info_panel = pygame.Rect(
                        width - INFO_PANEL_WIDTH, 0,
                        INFO_PANEL_WIDTH, height - BOTTOM_HEIGHT
                    )
                    if info_panel.collidepoint(mouse_x, mouse_y):
                        max_scroll = max(
                            0, infos_content_height - (height - BOTTOM_HEIGHT - 106)
                        )
                        infos_scroll = max(0, min(max_scroll, infos_scroll - int(event.y * 45)))
                    elif main_panel.collidepoint(mouse_x, mouse_y):
                        defiler(-int(event.y * 45))
                    elif pygame.key.get_mods() & pygame.KMOD_CTRL:
                        map_zoom = max(1.0, min(8.0, map_zoom * (1.20 ** event.y)))
                        if map_zoom <= 1.0:
                            map_pan["x"] = 0.0
                            map_pan["y"] = 0.0
                        else:
                            _limiter_pan(inner)
                    elif map_zoom > 1.0:
                        if pygame.key.get_mods() & pygame.KMOD_SHIFT:
                            map_pan["x"] -= int(event.y * 45) + int(event.x * 45)
                        else:
                            map_pan["y"] += int(event.y * 45)
                            map_pan["x"] += int(event.x * 45)
                        _limiter_pan(inner)

        if monde is not None and not paused:
            # Évite le "spiral of death" : un frame lent ne doit pas déclencher
            # une rafale illimitée de tours qui bloque à nouveau la boucle UI.
            dt = min(dt, 100)
            accumulator += int(dt * speed)
            max_steps_per_frame = 3
            steps = 0
            while accumulator >= STEP_INTERVAL_MS and steps < max_steps_per_frame:
                monde.step()
                if _doit_actualiser_observatoire(monde.tour):
                    historique_observatoire.append(_snapshot_observatoire(monde))
                    if len(historique_observatoire) > 180:
                        del historique_observatoire[:-180]
                accumulator -= STEP_INTERVAL_MS
                steps += 1
            # Si le retard dépasse le budget de cette frame, on abandonne
            # les intervalles complets en attente mais on conserve le reliquat.
            if steps == max_steps_per_frame and accumulator >= STEP_INTERVAL_MS:
                accumulator %= STEP_INTERVAL_MS
        draw()

    pygame.quit()
    return 0


if __name__ == "__main__":
    sys.exit(run_pygame())
