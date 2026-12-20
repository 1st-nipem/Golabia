"""Animation Matplotlib de la simulation (optionnelle, inspirée de la version Colab)."""

import numpy as np
import matplotlib.patches as patches
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Button

try:
    import google.colab  # noqa: F401
    from IPython.display import HTML, display
    IN_COLAB = True
except ImportError:
    IN_COLAB = False

from src.constantes import *  # noqa: F401,F403
from src.monde import MondeDynamique2D

def animer_monde(nb_frames=None, interval_ms=130):
    monde = MondeDynamique2D(mode_couleurs=MODE_COULEURS_MONDE)
    fig, ax_grid = plt.subplots(figsize=(9, 8))
    fig.subplots_adjust(top=0.88)
    couleurs_agents = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4"]
    markers_map = {"rond": "o", "carre": "s", "triangle": "^"}
    objet_selectionne = [None]
    position_ajout = [None]

    # Le menu est masqué jusqu'au clic droit sur la carte.
    ax_menu_add = fig.add_axes([0.69, 0.91, 0.14, 0.055])
    ax_menu_remove = fig.add_axes([0.84, 0.91, 0.14, 0.055])
    bouton_ajouter = Button(ax_menu_add, "Ajouter ici")
    bouton_supprimer = Button(ax_menu_remove, "Supprimer")
    ax_menu_add.set_visible(False)
    ax_menu_remove.set_visible(False)

    def fermer_menu():
        ax_menu_add.set_visible(False)
        ax_menu_remove.set_visible(False)
        fig.canvas.draw_idle()

    def ajouter_depuis_menu(event):
        if position_ajout[0] is not None:
            monde.ajouter_objet(position=position_ajout[0])
        fermer_menu()

    def supprimer_depuis_menu(event):
        if objet_selectionne[0] is not None:
            monde.supprimer_objet(objet_selectionne[0])
            objet_selectionne[0] = None
        fermer_menu()

    bouton_ajouter.on_clicked(ajouter_depuis_menu)
    bouton_supprimer.on_clicked(supprimer_depuis_menu)

    def gerer_clic(event):
        if event.inaxes is not ax_grid or event.xdata is None or event.ydata is None:
            return
        position = np.array([event.xdata, event.ydata], dtype=np.float32)
        if event.button == 1:
            if monde.objets:
                distances = [
                    float(np.linalg.norm(obj["pos"] - position))
                    for obj in monde.objets
                ]
                index = int(np.argmin(distances))
                objet_selectionne[0] = (
                    monde.objets[index]["id"]
                    if distances[index] <= 7.0 else None
                )
                fig.canvas.draw_idle()
        elif event.button == 3:
            position_ajout[0] = position
            ax_menu_add.set_visible(True)
            ax_menu_remove.set_visible(True)
            fig.canvas.draw_idle()

    fig.canvas.mpl_connect("button_press_event", gerer_clic)

    def update(frame):
        monde.step()
        ax_grid.clear()
        ax_grid.set_xlim(0, WORLD_SIZE)
        ax_grid.set_ylim(0, WORLD_SIZE)
        ax_grid.set_aspect("equal", adjustable="box")
        ax_grid.grid(True, color="#e8e8e8", linewidth=0.7)
        ax_grid.set_title(f"Monde 150x150 | Tour {monde.tour}")
        ax_grid.set_xlabel("Clic gauche : sélectionner un objet | Clic droit : menu")
        home_circle = patches.Circle(HOME_POS, HOME_RADIUS, color="#ffe119", alpha=0.45, zorder=1)
        ax_grid.add_patch(home_circle)
        for obj in monde.objets:
            ox, oy = obj["pos"]
            obj_id = obj["id"]
            f_nom, _, t_nom, m_nom, d_nom = obj["attributs"]
            taille_px = 110 if t_nom == "petit" else 260
            valide = obj_id in monde.dictionnaire_objets
            selectionne = obj_id == objet_selectionne[0]
            ax_grid.scatter(
                ox, oy, s=taille_px, marker=markers_map[f_nom], color=obj["rgb"],
                edgecolors="black" if (valide or selectionne) else "gray",
                linewidths=3.0 if selectionne else (2.0 if valide else 0.9),
                alpha=1.0 if valide or selectionne else 0.55, zorder=3
            )
            if valide:
                label = " ".join(monde.dictionnaire_objets[obj_id]["mots"])
            else:
                r_trouvee = next((r for r in monde.rumeurs if r["obj_id"] == obj_id), None)
                label = " ".join(r_trouvee["mots"]) if r_trouvee else f"? ({d_nom[:3]})"
            ax_grid.text(ox, oy + 3.2, label, ha="center", va="bottom", fontsize=7.2, fontweight="bold")
        for ag in monde.agents:
            col = couleurs_agents[ag.id % len(couleurs_agents)]
            trace = np.array(ag.trajectoire_visuelle)
            if len(trace) > 1:
                ax_grid.plot(trace[:, 0], trace[:, 1], color=col, alpha=0.45, linewidth=1.6, zorder=2)
            ax_grid.scatter(ag.pos[0], ag.pos[1], s=85, color=col, edgecolors="black", zorder=4)

    # Sur PC, frames=None laisse tourner l'animation sans limite.
    # Dans Colab, to_jshtml nécessite un nombre fini d'images.
    frames = (nb_frames or 160) if IN_COLAB else None
    anim = FuncAnimation(
        fig, update, frames=frames, interval=interval_ms,
        repeat=not IN_COLAB, cache_frame_data=False
    )
    if IN_COLAB:
        display(HTML(anim.to_jshtml()))
        plt.close(fig)
    else:
        plt.show()

