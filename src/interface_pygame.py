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

        # Navigation entre les informations instantanées et l'observatoire.
        tab_y = y + 58
        tab_width = (width - 36) // 2
        for index, (key, label) in enumerate((("monde", "MONDE"), ("observatoire", "OBSERVATOIRE"))):
            tab = pygame.Rect(px + index * tab_width, tab_y, tab_width - 4, 30)
            active = vue_panneau == key
            pygame.draw.rect(surface, BLUE if active else (43, 51, 65), tab, border_radius=5)
            label_img = small.render(label, True, TEXT if active else MUTED)
            surface.blit(label_img, (tab.centerx - label_img.get_width() // 2,
                                     tab.centery - label_img.get_height() // 2))

        content_top = tab_y + 44
        old_clip = surface.get_clip()
        surface.set_clip(pygame.Rect(x, content_top, width, max(0, height - content_top)))
        if vue_panneau == "observatoire":
            draw_text(surface, "ÉVOLUTION EN DIRECT", px, content_top, MUTED, small)
            latest = historique_observatoire[-1] if historique_observatoire else _snapshot_observatoire(monde)
            py = content_top + 26
            stats = [
                ("Population", latest["agents"]),
                ("Tribus", latest["tribus"]),
                ("Plantes", latest["plantes"]),
                ("Faune", latest["faune"]),
                ("Objets appris", latest["objets_appris"]),
                ("Rumeurs actives", latest["rumeurs"]),
                ("Découvertes Zero-Shot", latest["zero_shot"]),
                ("Génération max.", latest["generation_max"]),
                ("Énergie moyenne", f'{latest["energie_moyenne"]:.1f}'),
            ]
            for index, (label, value) in enumerate(stats):
                col = index % 2
                row = index // 2
                cell_x = px + col * ((width - 40) // 2)
                cell_y = py + row * 43
                pygame.draw.rect(surface, (39, 47, 60),
                                 (cell_x, cell_y, (width - 44) // 2, 36), border_radius=4)
                draw_text(surface, label, cell_x + 7, cell_y + 4, MUTED, tiny)
                value_img = small.render(str(value), True, TEXT)
                surface.blit(value_img, (cell_x + 7, cell_y + 18))

            graph_y = py + 3 * 43 + 10
            draw_text(surface, "TENDANCES : POPULATION ET APPRENTISSAGE", px, graph_y, MUTED, small)

            def draw_series_chart(chart_rect, key, color, label):
                pygame.draw.rect(surface, (35, 42, 54), chart_rect, border_radius=4)
                pygame.draw.line(surface, (75, 85, 101),
                                 (chart_rect.left + 8, chart_rect.bottom - 17),
                                 (chart_rect.right - 8, chart_rect.bottom - 17), 1)
                values = [point[key] for point in historique_observatoire]
                if len(values) >= 2:
                    maximum = max(1.0, float(max(values)))
                    points = []
                    for index, value in enumerate(values):
                        px_graph = chart_rect.left + 8 + index * (chart_rect.width - 16) / (len(values) - 1)
                        py_graph = chart_rect.bottom - 17 - (float(value) / maximum) * (chart_rect.height - 30)
                        points.append((int(px_graph), int(py_graph)))
                    if len(points) > 1:
                        pygame.draw.lines(surface, color, False, points, 2)
                draw_text(surface, f"{label} : {values[-1] if values else 0}",
                          chart_rect.left + 8, chart_rect.top + 5, TEXT, tiny)

            chart_height = 76
            draw_series_chart(
                pygame.Rect(px, graph_y + 22, width - 36, chart_height),
                "agents", GREEN, "Agents"
            )
            draw_series_chart(
                pygame.Rect(px, graph_y + 106, width - 36, chart_height),
                "tribus", BLUE, "Tribus"
            )
            draw_series_chart(
                pygame.Rect(px, graph_y + 190, width - 36, chart_height),
                "objets_appris", ORANGE, "Objets appris"
            )
            events_y = graph_y + 278
            pygame.draw.line(surface, (65, 74, 88), (px, events_y), (x + width - 18, events_y), 1)
            draw_text(surface, "ÉVÉNEMENTS RÉCENTS", px, events_y + 10, MUTED, small)
            for index, log in enumerate(reversed(monde.logs[-8:])):
                event_text = str(log)
                if len(event_text) > 43:
                    event_text = event_text[:40] + "..."
                draw_text(surface, event_text, px, events_y + 34 + index * 19, TEXT, tiny)
        else:
            py = content_top
            draw_text(surface, "MONDE", px, py, MUTED, small)
            py += 24
            stats = [
                ("Tour", monde.tour),
                ("Agents", len(monde.agents)),
                ("Générations", max((agent.generation for agent in monde.agents), default=0)),
                ("Objets", len(monde.objets)),
                ("Plantes", len(monde.plantes)),
                ("Faune", len(monde.faune.animaux)),
                ("Tribus", len(monde.tribus)),
                ("Objets appris", len(monde.dictionnaire_objets)),
                ("Rumeurs", len(monde.rumeurs)),
                ("Découvertes Zero-Shot", monde.nb_zero_shot),
                ("Luminosité", f"{monde.luminosite():.2f}"),
            ]
            for label, value in stats:
                draw_text(surface, label, px, py, MUTED, small)
                value_img = small.render(str(value), True, TEXT)
                surface.blit(value_img, (x + width - 22 - value_img.get_width(), py))
                py += 24
            py += 5
            pygame.draw.line(surface, (65, 74, 88), (px, py), (x + width - 18, py), 1)
            py += 10
            draw_text(surface, "AGENTS", px, py, MUTED, small)
            py += 22
            for agent in monde.agents:
                if py + 48 > height:
                    break
                color = agent.couleur_lignee
                pygame.draw.circle(surface, color, (px + 5, py + 6), 4)
                nom_tribu = next((t.nom for t in monde.tribus if t.id == agent.tribu_id), "sans tribu")
                draw_text(surface, f"Agent {agent.id + 1} · G{agent.generation} · {nom_tribu} · {agent.mode}",
                          px + 14, py, TEXT, tiny)
                py += 15
                emo = agent.emotions
                emotional_line = f"Conf. {emo.confiance:.2f} Cur. {emo.curiosite:.2f} Calme {emo.calme:.2f} Soc. {emo.sociabilite:.2f}"
                draw_text(surface, emotional_line, px + 14, py, MUTED, tiny)
                py += 15
                parents = "+".join(str(parent_id + 1) for parent_id in agent.parents) or "fondateur"
                draw_text(surface, f"Energie {agent.energie:.0f} Santé {agent.sante:.0f} Âge {agent.age}/{agent.longevite} P:{parents}",
                          px + 14, py, MUTED, tiny)
                py += 19
            if py + 35 < height:
                pygame.draw.line(surface, (65, 74, 88), (px, py), (x + width - 18, py), 1)
                py += 9
                draw_text(surface, "VOCABULAIRE", px, py, MUTED, small)
                py += 20
                vocabulary = set()
                categories = ("forme", "couleur", "taille", "mouvement", "deplacement")
                for category in categories:
                    for attribute, word in monde.lexique_emergent.get(category, {}).items():
                        vocabulary.add((str(attribute), str(word)))
                for tribu in monde.tribus:
                    for category, entries in tribu.lexique_partage.items():
                        for attribute, word in entries.items():
                            vocabulary.add((str(attribute), str(word)))
                objects_by_id = {obj["id"]: obj for obj in monde.objets}
                for obj_id, learned in monde.dictionnaire_objets.items():
                    obj = objects_by_id.get(obj_id)
                    if obj:
                        for attribute, word in zip(obj["attributs"], learned["mots"]):
                            vocabulary.add((str(attribute), str(word)))
                for attribute, word in sorted(vocabulary, key=lambda pair: (pair[0], pair[1])):
                    if py + 16 > height:
                        break
                    draw_text(surface, f"{attribute} = {word}", px, py, TEXT, tiny)
                    py += 16
                if not vocabulary:
                    draw_text(surface, "Aucun mot appris.", px, py, MUTED, tiny)
        surface.set_clip(old_clip)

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
        for obj in monde.objets:
            draw_object(screen, obj, inner)
        for agent in monde.agents:
            draw_agent(screen, agent, inner)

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
                        vue_panneau = "monde" if event.pos[0] < width - PANEL_WIDTH + 18 + (PANEL_WIDTH - 36) // 2 else "observatoire"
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
                        context_menu = None
                        status_message = "Simulation réinitialisée — tour 0"
                    elif rects["slower"].collidepoint(event.pos):
                        speed = max(0.25, speed / 2)
                    elif rects["faster"].collidepoint(event.pos):
                        speed = min(8.0, speed * 2)
                    elif inner.collidepoint(event.pos):
                        world_pos = screen_to_world(event.pos, inner)
                        if monde.objets:
                            nearest = min(monde.objets,
                                          key=lambda o: math.dist(o["pos"], world_pos))
                            selected_id = nearest["id"] if math.dist(nearest["pos"], world_pos) <= 7 else None
                elif event.button == 3 and inner.collidepoint(event.pos):
                    context_world_pos = screen_to_world(event.pos, inner)
                    creation_choices = {"forme": "rond", "couleur": "bleu_cobalt", "taille": "petit", "mouvement": "statique", "deplacement": "immobile"}
                    menu_x = min(event.pos[0], width - 285)
                    menu_y = min(event.pos[1], height - BOTTOM_HEIGHT - 230)
                    context_menu = pygame.Rect(max(5, menu_x), max(5, menu_y), 270, 225)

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
