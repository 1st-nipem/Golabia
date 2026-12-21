"""Interface Pygame pour la simulation Golabia.

Le moteur MondeDynamique2D reste celui du module de simulation existant.
"""
from __future__ import annotations

import math
import sys
import colorsys
import pygame

from src.monde import (
    HOME_POS,
    HOME_RADIUS,
    MODE_COULEURS_MONDE,
    MondeDynamique2D,
    WORLD_SIZE,
)
from src.constantes import RAYON_TERRITOIRE_TRIBU

WINDOW_WIDTH = 1260
WINDOW_HEIGHT = 850
PANEL_WIDTH = 340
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


def _snapshot_observatoire(monde):
    """Capture les indicateurs utiles à l'observatoire, sans modifier le monde."""
    agents = list(monde.agents)
    return {
        "tour": int(monde.tour),
        "agents": len(agents),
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
    }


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

    monde = MondeDynamique2D(mode_couleurs=MODE_COULEURS_MONDE)
    running = True
    paused = False
    speed = 1.0
    accumulator = 0
    selected_id = None
    context_menu = None
    context_world_pos = None
    creation_choices = {"forme": "rond", "couleur": "bleu_cobalt", "taille": "petit", "mouvement": "statique", "deplacement": "immobile"}
    status_message = "Simulation en cours"
    vue_panneau = "monde"
    selection = None
    scroll_panneau = {"monde": 0, "observatoire": 0, "infos": 0, "vocabulaire": 0}
    contenu_hauteur = {"monde": 0, "observatoire": 0, "infos": 0, "vocabulaire": 0}
    scrollbar_rects = {}
    drag_scrollbar = False
    historique_observatoire = [_snapshot_observatoire(monde)]

    def draw_text(surface, text, x, y, color=TEXT, selected_font=font):
        surface.blit(selected_font.render(str(text), True, color), (x, y))

    def button_rects(width, height):
        y = height - BOTTOM_HEIGHT + 20
        return {
            "play": pygame.Rect(24, y, 112, 44),
            "pause": pygame.Rect(148, y, 112, 44),
            "reset": pygame.Rect(272, y, 112, 44),
            "slower": pygame.Rect(430, y, 44, 44),
            "faster": pygame.Rect(482, y, 44, 44),
        }

    def defiler(delta):
        """Fait défiler le panneau de droite, borné à la hauteur du contenu."""
        max_scroll = scrollbar_rects.get("max_scroll", 0)
        scroll_panneau[vue_panneau] = max(0, min(scroll_panneau.get(vue_panneau, 0) + delta, max_scroll))

    def map_rect_for(width, height):
        return pygame.Rect(20, 20, width - PANEL_WIDTH - 50, height - BOTTOM_HEIGHT - 40)

    def world_to_screen(pos, rect):
        scale = min(rect.width, rect.height) / WORLD_SIZE
        ox = rect.x + (rect.width - WORLD_SIZE * scale) / 2
        oy = rect.y + (rect.height - WORLD_SIZE * scale) / 2
        return int(ox + float(pos[0]) * scale), int(oy + (WORLD_SIZE - float(pos[1])) * scale)

    def screen_to_world(point, rect):
        scale = min(rect.width, rect.height) / WORLD_SIZE
        ox = rect.x + (rect.width - WORLD_SIZE * scale) / 2
        oy = rect.y + (rect.height - WORLD_SIZE * scale) / 2
        x = (point[0] - ox) / scale
        y = WORLD_SIZE - (point[1] - oy) / scale
        return (max(0.0, min(WORLD_SIZE, x)), max(0.0, min(WORLD_SIZE, y)))

    def draw_agent(surface, agent, rect):
        hue = agent.genome.get("couleur_peau")
        color = tuple(int(channel * 255) for channel in colorsys.hsv_to_rgb(hue, 0.68, 0.90))
        points = [world_to_screen(p, rect) for p in agent.trajectoire_visuelle]
        if len(points) > 1:
            pygame.draw.lines(surface, (*color, 120), False, points, 2)
        center = world_to_screen(agent.pos, rect)
        radius = max(5, int(7 * (0.7 + agent.genome.get("taille") * 0.6)))
        shape_points = [(center[0] + int(x * radius), center[1] + int(y * radius))
                        for x, y in agent.genome.points_forme(rayon=1.0)]
        pygame.draw.polygon(surface, color, shape_points)
        pygame.draw.polygon(surface, (25, 30, 40), shape_points, 1)
        tribu = next((t for t in monde.tribus if t.id == agent.tribu_id), None)
        if tribu:
            pygame.draw.circle(surface, tribu.couleur, center, radius + 4, 2)

    def draw_object(surface, obj, rect):
        x, y = world_to_screen(obj["pos"], rect)
        shape, _, size_name, _, _ = obj["attributs"]
        radius = 8 if size_name == "petit" else 12
        color = tuple(max(0, min(255, int(c * 255))) for c in obj["rgb"])
        known = obj["id"] in monde.dictionnaire_objets
        selected = obj["id"] == selected_id
        border = (20, 25, 34) if known else (115, 122, 132)
        width = 3 if selected else (2 if known else 1)
        if shape == "carre":
            pygame.draw.rect(surface, color, (x-radius, y-radius, radius*2, radius*2))
            pygame.draw.rect(surface, border, (x-radius, y-radius, radius*2, radius*2), width)
        elif shape == "triangle":
            pts = [(x, y-radius-2), (x-radius-2, y+radius), (x+radius+2, y+radius)]
            pygame.draw.polygon(surface, color, pts)
            pygame.draw.polygon(surface, border, pts, width)
        else:
            pygame.draw.circle(surface, color, (x, y), radius)
            pygame.draw.circle(surface, border, (x, y), radius, width)
        if known:
            label = " ".join(monde.dictionnaire_objets[obj["id"]]["mots"])
        else:
            rumour = next((r for r in monde.rumeurs if r["obj_id"] == obj["id"]), None)
            label = " ".join(rumour["mots"]) if rumour else "?"
        label_img = tiny.render(label, True, (38, 43, 52))
        surface.blit(label_img, (x - label_img.get_width() // 2, y + radius + 3))

    def draw_panel(surface, x, y, width, height):
        pygame.draw.rect(surface, PANEL_BG, (x, y, width, height))
        px = x + 18
        draw_text(surface, "GOLABIA", px, y + 18, TEXT, title_font)

        # Navigation : informations instantanées, observatoire et fiche INFOS.
        tab_y = y + 58
        tab_width = (width - 36) // 4
        for index, (key, label) in enumerate((("monde", "MONDE"), ("observatoire", "OBSERVATOIRE"), ("infos", "INFOS"), ("vocabulaire", "VOCABULAIRE"))):
            tab = pygame.Rect(px + index * tab_width, tab_y, tab_width - 4, 30)
            active = vue_panneau == key
            pygame.draw.rect(surface, BLUE if active else (43, 51, 65), tab, border_radius=5)
            label_img = small.render(label, True, TEXT if active else MUTED)
            surface.blit(label_img, (tab.centerx - label_img.get_width() // 2,
                                     tab.centery - label_img.get_height() // 2))

        content_top = tab_y + 44
        ch = max(0, height - content_top)
        cst = pygame.Surface((width, 6000), pygame.SRCALPHA)
        px = 18  # coordonnées horizontales relatives au panneau
        py = 0

        def stat_cell(cell_x, cell_y, cell_w, label, value):
            pygame.draw.rect(cst, (39, 47, 60), (cell_x, cell_y, cell_w, 36), border_radius=4)
            draw_text(cst, label, cell_x + 7, cell_y + 4, MUTED, tiny)
            value_img = small.render(str(value), True, TEXT)
            cst.blit(value_img, (cell_x + 7, cell_y + 18))

        if vue_panneau == "observatoire":
            draw_text(cst, "ÉVOLUTION EN DIRECT", px, py, MUTED, small)
            latest = historique_observatoire[-1] if historique_observatoire else _snapshot_observatoire(monde)
            py += 26
            stats = [
                ("Kiklos", latest["agents"]),
                ("Tribus", latest["tribus"]),
                ("Plantes", latest["plantes"]),
                ("Faune", latest["faune"]),
                ("Objets appris", latest["objets_appris"]),
                ("Éléments nommés", latest["elements_nommes"]),
                ("Rumeurs actives", latest["rumeurs"]),
                ("Découvertes Zero-Shot", latest["zero_shot"]),
                ("Génération max.", latest["generation_max"]),
                ("Énergie moyenne", f'{latest["energie_moyenne"]:.1f}'),
            ]
            for index, (label, value) in enumerate(stats):
                col = index % 2
                row = index // 2
                stat_cell(px + col * ((width - 40) // 2), py + row * 43, (width - 44) // 2, label, value)
            py += 5 * 43 + 10
            draw_text(cst, "TENDANCES : POPULATION ET APPRENTISSAGE", px, py, MUTED, small)

            def draw_series_chart(chart_rect, key, color, label):
                pygame.draw.rect(cst, (35, 42, 54), chart_rect, border_radius=4)
                pygame.draw.line(cst, (75, 85, 101),
                                 (chart_rect.left + 8, chart_rect.bottom - 17),
                                 (chart_rect.right - 8, chart_rect.bottom - 17), 1)
                values = [point[key] for point in historique_observatoire]
                if len(values) >= 2:
                    maximum = max(1.0, float(max(values)))
                    points = []
                    for index, value in enumerate(values):
                        cx_graph = chart_rect.left + 8 + index * (chart_rect.width - 16) / (len(values) - 1)
                        cy_graph = chart_rect.bottom - 17 - (float(value) / maximum) * (chart_rect.height - 30)
                        points.append((int(cx_graph), int(cy_graph)))
                    if len(points) > 1:
                        pygame.draw.lines(cst, color, False, points, 2)
                draw_text(cst, f"{label} : {values[-1] if values else 0}",
                          chart_rect.left + 8, chart_rect.top + 5, TEXT, tiny)

            chart_height = 76
            draw_series_chart(
                pygame.Rect(px, py + 22, width - 36, chart_height),
                "agents", GREEN, "Kiklos"
            )
            draw_series_chart(
                pygame.Rect(px, py + 106, width - 36, chart_height),
                "tribus", BLUE, "Tribus"
            )
            draw_series_chart(
                pygame.Rect(px, py + 190, width - 36, chart_height),
                "objets_appris", ORANGE, "Objets appris"
            )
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
                    value_img = small.render(str(value), True, TEXT)
                    cst.blit(value_img, (px + 130, py))
                    py += 20
        elif vue_panneau == "vocabulaire":
            draw_text(cst, "VOCABULAIRE ÉMERGENT", px, py, MUTED, small)
            py += 24
            categories = ("forme", "couleur", "taille", "mouvement", "deplacement")
            draw_text(cst, "LEXIQUE GLOBAL", px, py, MUTED, tiny)
            py += 18
            mots_globaux = []
            for category in categories:
                for attribute, word in monde.lexique_emergent.get(category, {}).items():
                    mots_globaux.append((str(attribute), str(word)))
            if mots_globaux:
                for attribute, word in sorted(mots_globaux):
                    draw_text(cst, f"{attribute} = {word}", px + 8, py, TEXT, tiny)
                    py += 16
            else:
                draw_text(cst, "Aucun mot global.", px + 8, py, MUTED, tiny)
                py += 16
            py += 8
            for tribu in monde.tribus:
                pygame.draw.circle(cst, tribu.couleur, (px + 5, py + 5), 4)
                draw_text(cst, f"{tribu.nom} (G{tribu.generation})", px + 14, py, TEXT, tiny)
                py += 18
                mots_tribu = []
                for category, entries in tribu.lexique_partage.items():
                    for attribute, word in entries.items():
                        mots_tribu.append((str(category), str(attribute), str(word)))
                if mots_tribu:
                    for category, attribute, word in sorted(mots_tribu):
                        draw_text(cst, f"{category} · {attribute} = {word}", px + 8, py, MUTED, tiny)
                        py += 16
                else:
                    draw_text(cst, "Lexique vide.", px + 8, py, MUTED, tiny)
                    py += 16
                py += 6
        else:
            draw_text(cst, "MONDE", px, py, MUTED, small)
            py += 24
            stats = [
                ("Tour", monde.tour),
                ("Kiklos", len(monde.agents)),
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
                value_img = small.render(str(value), True, TEXT)
                cst.blit(value_img, (width - 22 - value_img.get_width(), py))
                py += 24
            py += 5
            pygame.draw.line(cst, (65, 74, 88), (px, py), (width - 18, py), 1)
            py += 10
            draw_text(cst, "KIKLOS", px, py, MUTED, small)
            py += 22
            for agent in monde.agents:
                color = agent.couleur_lignee
                pygame.draw.circle(cst, color, (px + 5, py + 6), 4)
                nom_tribu = next((t.nom for t in monde.tribus if t.id == agent.tribu_id), "sans tribu")
                draw_text(cst, f"Kiklos {agent.id + 1} · G{agent.generation} · {nom_tribu} · {agent.mode}",
                          px + 14, py, TEXT, tiny)
                py += 15
                emo = agent.emotions
                emotional_line = f"Conf. {emo.confiance:.2f} Cur. {emo.curiosite:.2f} Calme {emo.calme:.2f} Soc. {emo.sociabilite:.2f}"
                draw_text(cst, emotional_line, px + 14, py, MUTED, tiny)
                py += 15
                parents = "+".join(str(parent_id + 1) for parent_id in agent.parents) or "fondateur"
                draw_text(cst, f"Energie {agent.energie:.0f} Santé {agent.sante:.0f} Âge {agent.age}/{agent.longevite} P:{parents}",
                          px + 14, py, MUTED, tiny)
                py += 19

        # Barre de défilement verticale du panneau.
        contenu_hauteur[vue_panneau] = max(contenu_hauteur.get(vue_panneau, 0), min(py + 24, 5990))
        max_scroll = max(0, contenu_hauteur[vue_panneau] - ch)
        scroll_panneau[vue_panneau] = max(0, min(scroll_panneau.get(vue_panneau, 0), max_scroll))
        scroll = scroll_panneau[vue_panneau]
        old_clip = surface.get_clip()
        surface.set_clip(pygame.Rect(x, content_top, width, ch))
        if ch > 0:
            surface.blit(cst, (x, content_top), pygame.Rect(0, scroll, width, min(ch, 6000 - scroll)))
        dessiner_scrollbar(surface, x, width, content_top, ch, max_scroll)
        surface.set_clip(old_clip)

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

    def infos_du_element_selectionne():
        if not selection:
            return []
        type_e, ident = selection
        if type_e == "objet":
            obj = next((o for o in monde.objets if o["id"] == ident), None)
            if not obj:
                return []
            f_n, c_n, t_n, m_n, d_n = obj["attributs"]
            appris = monde.dictionnaire_objets.get(ident)
            rows = [
                ("Type", "objet"), ("Identifiant", ident),
                ("Forme", f_n), ("Couleur", c_n), ("Taille", t_n),
                ("Mouvement", m_n), ("Déplacement", d_n),
                ("Position", f"({float(obj['pos'][0]):.0f}, {float(obj['pos'][1]):.0f})"),
                ("Nom émergent", " ".join(appris["mots"]) if appris else "non nommé"),
            ]
            rumeur = next((r for r in monde.rumeurs if r["obj_id"] == ident), None)
            if rumeur:
                rows.append(("Rumeur", " ".join(rumeur["mots"])))
            return rows
        if type_e == "kiklos":
            agent = next((a for a in monde.agents if a.id == ident), None)
            if not agent:
                return []
            nom_tribu = next((t.nom for t in monde.tribus if t.id == agent.tribu_id), "sans tribu")
            emo = agent.emotions
            parents = "+".join(str(p + 1) for p in agent.parents) or "fondateur"
            return [
                ("Type", "kiklos"), ("Identifiant", f"Kiklos {agent.id + 1}"),
                ("Génération", agent.generation), ("Tribu", nom_tribu),
                ("Mode", agent.mode), ("Énergie", f"{agent.energie:.0f}"),
                ("Santé", f"{agent.sante:.0f}"), ("Âge", f"{agent.age}/{agent.longevite}"),
                ("Parents", parents),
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
                ("Curiosité (gène)", f"{agent.genome.get('curiosite'):.2f}"),
                ("Sociabilité (gène)", f"{agent.genome.get('sociabilite'):.2f}"),
                ("Agressivité", f"{agent.genome.get('agressivite'):.2f}"),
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
            nomme = monde.dictionnaire_elements.get(f"DECOR_{plante.id}")
            return [
                ("Type", "plante"), ("Identifiant", plante.id),
                ("Énergie", f"{plante.energie:.0f}/{plante.energie_max:.0f}"),
                ("Taille", f"{plante.taille:.2f}"),
                ("Zone", zone.nom if zone else plante.zone_id),
                ("Nom émergent", " ".join(nomme["mots"]) if nomme else "non nommé"),
            ]
        if type_e == "animal":
            animal = next((a for a in monde.faune.animaux if a.id == ident), None)
            if not animal:
                return []
            nomme = monde.dictionnaire_elements.get(f"DECOR_ANIMAL_{animal.id}")
            return [
                ("Type", "faune"), ("Identifiant", animal.id),
                ("Espèce", animal.espece),
                ("Régime", "carnivore" if animal.carnivore else "herbivore"),
                ("Énergie", f"{animal.energie:.0f}"), ("Santé", f"{animal.sante:.0f}"),
                ("Vitesse", f"{animal.vitesse:.2f}"),
                ("Nom émergent", " ".join(nomme["mots"]) if nomme else "non nommé"),
            ]
        if type_e == "obstacle":
            ob = next((o for o in monde.obstacles if o.id == ident), None)
            if not ob:
                return []
            nomme = monde.dictionnaire_elements.get(f"DECOR_OBSTACLE_{ob.id}")
            return [
                ("Type", "obstacle"), ("Identifiant", ob.id), ("Nature", ob.type),
                ("Rayon", f"{ob.rayon:.1f}"),
                ("Position", f"({float(ob.pos[0]):.0f}, {float(ob.pos[1]):.0f})"),
                ("Nom émergent", " ".join(nomme["mots"]) if nomme else "non nommé"),
            ]
        if type_e == "zone":
            zone = next((z for z in monde.zones if z.id == ident), None)
            if not zone:
                return []
            nomme = monde.dictionnaire_elements.get(f"DECOR_ZONE_{zone.id}")
            return [
                ("Type", "zone climatique"), ("Identifiant", zone.id), ("Nom", zone.nom),
                ("Température", f"{zone.temperature:.2f}"), ("Humidité", f"{zone.humidite:.2f}"),
                ("Fertilité", f"{zone.fertilite:.2f}"), ("Rayon", f"{zone.rayon:.0f}"),
                ("Nom émergent", " ".join(nomme["mots"]) if nomme else "non nommé"),
            ]
        return []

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
        fleche_haut = tiny.render("▲", True, (30, 35, 44))
        fleche_bas = tiny.render("▼", True, (30, 35, 44))
        surface.blit(fleche_haut, (up.x + 1, up.y))
        surface.blit(fleche_bas, (down.x + 1, down.y))

    def draw():
        width, height = screen.get_size()
        screen.fill(BACKGROUND)
        map_rect = map_rect_for(width, height)
        pygame.draw.rect(screen, MAP_BG, map_rect, border_radius=8)
        inner = map_rect.inflate(-26, -26)
        scale = min(inner.width, inner.height) / WORLD_SIZE
        ox = inner.x + (inner.width - WORLD_SIZE * scale) / 2
        oy = inner.y + (inner.height - WORLD_SIZE * scale) / 2
        world_area = pygame.Rect(int(ox), int(oy), int(WORLD_SIZE * scale), int(WORLD_SIZE * scale))
        prev_clip = screen.get_clip()
        screen.set_clip(map_rect)
        for zone in monde.zones:
            cz = world_to_screen(zone.centre, inner)
            pygame.draw.circle(screen, zone.couleur, cz, max(2, int(zone.rayon * scale)), 0)
        for tick in range(0, int(WORLD_SIZE) + 1, 10):
            gx = world_area.x + int(tick * scale)
            gy = world_area.y + int(tick * scale)
            pygame.draw.line(screen, GRID, (gx, world_area.y), (gx, world_area.bottom), 1)
            pygame.draw.line(screen, GRID, (world_area.x, gy), (world_area.right, gy), 1)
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
        for ob in monde.obstacles:
            oc = world_to_screen(ob.pos, inner)
            couleur_ob = (124, 128, 136) if ob.type == "rocher" else (48, 108, 188)
            pygame.draw.circle(screen, couleur_ob, oc, max(2, int(ob.rayon * scale)), 0)
            pygame.draw.circle(screen, (25, 30, 40), oc, max(2, int(ob.rayon * scale)), 1)
        for tribu in monde.tribus:
            home = world_to_screen(tribu.home, inner)
            rayon_territoire = max(8, int(RAYON_TERRITOIRE_TRIBU * scale))
            pygame.draw.circle(screen, tribu.couleur, home, rayon_territoire, 1)
            rayon_home = max(5, int(HOME_RADIUS * scale))
            pygame.draw.circle(screen, tribu.couleur, home, rayon_home, 0)
            pygame.draw.circle(screen, (35, 40, 48), home, rayon_home, 2)
            nom_home = tiny.render(f"{tribu.nom} · G{tribu.generation}", True, (25, 30, 40))
            screen.blit(nom_home, (home[0] - nom_home.get_width() // 2, home[1] - rayon_home - 14))
        # Noms émergents donnés par les kiklos au décor.
        for plante in monde.plantes:
            pos_ecran = world_to_screen(plante.pos, inner)
            nom = nom_decor(f"DECOR_{plante.id}")
            if nom:
                lbl = tiny.render(nom, True, (38, 43, 52))
                screen.blit(lbl, (pos_ecran[0] - lbl.get_width() // 2,
                                  pos_ecran[1] + max(2, int(plante.taille * scale)) + 2))
        for animal in monde.faune.animaux:
            pos_ecran = world_to_screen(animal.pos, inner)
            nom = nom_decor(f"DECOR_ANIMAL_{animal.id}")
            if nom:
                lbl = tiny.render(nom, True, (38, 43, 52))
                screen.blit(lbl, (pos_ecran[0] - lbl.get_width() // 2,
                                  pos_ecran[1] + max(3, int(animal.rayon * scale)) + 2))
        for ob in monde.obstacles:
            pos_ecran = world_to_screen(ob.pos, inner)
            nom = nom_decor(f"DECOR_OBSTACLE_{ob.id}")
            if nom:
                lbl = tiny.render(nom, True, (38, 43, 52))
                screen.blit(lbl, (pos_ecran[0] - lbl.get_width() // 2,
                                  pos_ecran[1] + max(2, int(ob.rayon * scale)) + 2))
        for zone in monde.zones:
            pos_ecran = world_to_screen(zone.centre, inner)
            nom = nom_decor(f"DECOR_ZONE_{zone.id}")
            if nom:
                lbl = tiny.render(nom, True, (25, 30, 40))
                screen.blit(lbl, (pos_ecran[0] - lbl.get_width() // 2, pos_ecran[1] - 8))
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
            veil = pygame.Surface(screen.get_size(), pygame.SRCALPHA)
            veil.fill((8, 10, 24, int((1.0 - luminosite) * 150)))
            screen.blit(veil, (0, 0))
        screen.set_clip(prev_clip)

        panel_x = width - PANEL_WIDTH
        draw_panel(screen, panel_x, 0, PANEL_WIDTH, height - BOTTOM_HEIGHT)
        pygame.draw.rect(screen, (17, 21, 29), (0, height - BOTTOM_HEIGHT, width, BOTTOM_HEIGHT))
        rects = button_rects(width, height)
        controls = [
            ("play", "Play", GREEN if paused else (48, 112, 83)),
            ("pause", "Pause", ORANGE if not paused else (112, 88, 48)),
            ("reset", "Reset", RED),
        ]
        for key, label, color in controls:
            r = rects[key]
            pygame.draw.rect(screen, color, r, border_radius=7)
            screen.blit(button_font.render(label, True, (255, 255, 255)),
                        (r.centerx - button_font.size(label)[0] // 2, r.centery - 10))
        for key, label in (("slower", "−"), ("faster", "+")):
            r = rects[key]
            pygame.draw.rect(screen, BLUE, r, border_radius=7)
            screen.blit(title_font.render(label, True, (255, 255, 255)),
                        (r.centerx - 7, r.centery - 14))
        draw_text(screen, f"Vitesse : {speed:g}x", 545, height - BOTTOM_HEIGHT + 31, TEXT, small)
        draw_text(screen, status_message, 690, height - BOTTOM_HEIGHT + 31, MUTED, small)

        if context_menu:
            mx, my = context_menu.topleft
            pygame.draw.rect(screen, (35, 42, 55), context_menu, border_radius=6)
            pygame.draw.rect(screen, (95, 108, 128), context_menu, 1, border_radius=6)
            draw_text(screen, "CARACTERISTIQUES DE L'OBJET", mx + 10, my + 8, TEXT, tiny)
            rows = [("Forme", "forme"), ("Couleur", "couleur"), ("Taille", "taille"), ("Mouvement", "mouvement"), ("Déplacement", "deplacement")]
            for idx, (label, key) in enumerate(rows):
                draw_text(screen, f"{label} : {creation_choices[key]}", mx + 10, my + 31 + idx * 25, TEXT, tiny)
            pygame.draw.line(screen, (95, 108, 128), (mx + 8, my + 157), (mx + context_menu.width - 8, my + 157), 1)
            draw_text(screen, "Créer l'objet", mx + 10, my + 165, GREEN, small)
            draw_text(screen, "Supprimer sélection", mx + 10, my + 194, TEXT if selected_id else MUTED, tiny)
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
            elif event.type == pygame.VIDEORESIZE:
                screen = pygame.display.set_mode(event.size, pygame.RESIZABLE)
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key == pygame.K_ESCAPE:
                    context_menu = None
                elif event.key in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
                    speed = min(8.0, speed * 2)
                elif event.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                    speed = max(0.25, speed / 2)
            elif event.type == pygame.MOUSEBUTTONDOWN:
                if event.button == 1:
                    if context_menu and context_menu.collidepoint(event.pos):
                        choice = event.pos[1] - context_menu.y
                        rows = [
                            ("forme", ("rond", "carre", "triangle")),
                            ("couleur", ("rouge_cerise", "rouge_framboise", "bleu_cobalt", "bleu_ciel", "jaune_or", "vert_emeraude")),
                            ("taille", ("petit", "grand")),
                            ("mouvement", ("statique", "oscille", "vibre")),
                            ("deplacement", ("immobile", "lent", "rapide")),
                        ]
                        if 27 <= choice < 152:
                            row_index = min(4, (choice - 27) // 25)
                            key, options = rows[row_index]
                            current = options.index(creation_choices[key]) if creation_choices[key] in options else 0
                            creation_choices[key] = options[(current + 1) % len(options)]
                        elif 157 <= choice < 191 and context_world_pos is not None:
                            wx, wy = context_world_pos
                            monde.ajouter_objet(pos=(wx, wy), attributs=creation_choices.copy())
                            status_message = "Objet créé avec les caractéristiques choisies"
                            context_menu = None
                        elif choice >= 191 and selected_id:
                            monde.supprimer_objet(selected_id)
                            selected_id = None
                            status_message = "Objet supprimé"
                            context_menu = None
                        continue
                    context_menu = None
                    if (width - PANEL_WIDTH + 18 <= event.pos[0] < width - 18
                            and 58 <= event.pos[1] < 88):
                        onglets = ("monde", "observatoire", "infos", "vocabulaire")
                        largeur_onglet = (PANEL_WIDTH - 36) // 4
                        index_onglet = min(3, (event.pos[0] - (width - PANEL_WIDTH + 18)) // largeur_onglet)
                        vue_panneau = onglets[index_onglet]
                    elif scrollbar_rects.get("up") and scrollbar_rects["up"].collidepoint(event.pos):
                        defiler(-45)
                    elif scrollbar_rects.get("down") and scrollbar_rects["down"].collidepoint(event.pos):
                        defiler(45)
                    elif scrollbar_rects.get("thumb") and scrollbar_rects["thumb"].collidepoint(event.pos):
                        drag_scrollbar = True
                    elif rects["play"].collidepoint(event.pos):
                        paused = False
                        status_message = "Simulation en cours"
                    elif rects["pause"].collidepoint(event.pos):
                        paused = True
                        status_message = "Simulation en pause"
                    elif rects["reset"].collidepoint(event.pos):
                        monde = MondeDynamique2D(mode_couleurs=MODE_COULEURS_MONDE)
                        historique_observatoire = [_snapshot_observatoire(monde)]
                        accumulator = 0
                        paused = False
                        selected_id = None
                        selection = None
                        scroll_panneau = {"monde": 0, "observatoire": 0, "infos": 0, "vocabulaire": 0}
                        context_menu = None
                        status_message = "Simulation réinitialisée — tour 0"
                    elif rects["slower"].collidepoint(event.pos):
                        speed = max(0.25, speed / 2)
                    elif rects["faster"].collidepoint(event.pos):
                        speed = min(8.0, speed * 2)
                    elif inner.collidepoint(event.pos):
                        world_pos = screen_to_world(event.pos, inner)
                        selection = trouver_selection(world_pos)
                        selected_id = selection[1] if selection and selection[0] == "objet" else None
                        if selection:
                            vue_panneau = "infos"
                            status_message = "Élément sélectionné — voir l'onglet INFOS"
                elif event.button == 3 and inner.collidepoint(event.pos):
                    context_world_pos = screen_to_world(event.pos, inner)
                    creation_choices = {"forme": "rond", "couleur": "bleu_cobalt", "taille": "petit", "mouvement": "statique", "deplacement": "immobile"}
                    menu_x = min(event.pos[0], width - 285)
                    menu_y = min(event.pos[1], height - BOTTOM_HEIGHT - 230)
                    context_menu = pygame.Rect(max(5, menu_x), max(5, menu_y), 270, 225)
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
                defiler(-int(event.y * 45))

        if not paused:
            accumulator += int(dt * speed)
            while accumulator >= STEP_INTERVAL_MS:
                monde.step()
                historique_observatoire.append(_snapshot_observatoire(monde))
                if len(historique_observatoire) > 180:
                    del historique_observatoire[:-180]
                accumulator -= STEP_INTERVAL_MS
        draw()

    pygame.quit()
    return 0


if __name__ == "__main__":
    sys.exit(run_pygame())
