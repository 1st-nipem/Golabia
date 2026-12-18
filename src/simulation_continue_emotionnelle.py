import math
import random
import string
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Button

try:
    import google.colab  # noqa: F401
    from IPython.display import HTML, display
    IN_COLAB = True
except ImportError:
    IN_COLAB = False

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

class VisionLanguageBrain(nn.Module):
    def __init__(self, vocab_size, sensory_dim=SENSORY_DIM, d_model=64, nhead=4, num_layers=2, max_len=40):
        super().__init__()
        self.visual_encoder = nn.Sequential(
            nn.Linear(sensory_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model)
        )
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.pos_embedding = nn.Embedding(max_len, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=128, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.fc_out = nn.Linear(d_model, vocab_size)
        self.max_len = max_len

    def forward_text(self, token_ids, visual_vec=None):
        tok_emb = self.token_embedding(token_ids)
        if visual_vec is not None:
            vis_emb = self.visual_encoder(visual_vec).unsqueeze(1)
            h = torch.cat([vis_emb, tok_emb], dim=1)
        else:
            h = tok_emb
        seq_len = h.size(1)
        positions = torch.arange(0, seq_len, device=h.device).unsqueeze(0)
        h = h + self.pos_embedding(positions)
        mask = nn.Transformer.generate_square_subsequent_mask(seq_len).to(h.device)
        out = self.transformer(h, mask=mask)
        return self.fc_out(out)

    @torch.no_grad()
    def decrire_perception(self, capteur_vec, dictionnaire_objets, seuil_confiance=0.72):
        if len(dictionnaire_objets) < 3:
            return None, 0.0
        mots_valides_set = set()
        for d in dictionnaire_objets.values():
            for m in d["mots"]:
                mots_valides_set.add(m)
        self.eval()
        vis_tensor = torch.tensor([capteur_vec], dtype=torch.float32)
        tokens = [TOKEN_TO_ID["BOS"]]
        mots_predits = []
        confs = []
        for _ in range(5):
            x = torch.tensor([tokens], dtype=torch.long)
            logits = self.forward_text(x, visual_vec=vis_tensor)[0, -1]
            probs = torch.softmax(logits, dim=-1)
            meilleur_mot = None
            meilleure_p = 0.0
            for m in mots_valides_set:
                p = probs[TOKEN_TO_ID[m]].item()
                if p > meilleure_p:
                    meilleure_p = p
                    meilleur_mot = m
            if meilleur_mot and meilleure_p >= seuil_confiance:
                mots_predits.append(meilleur_mot)
                confs.append(meilleure_p)
                tokens.append(TOKEN_TO_ID[meilleur_mot])
            else:
                return None, meilleure_p
        return mots_predits, sum(confs) / len(confs)

def entrainer_vlm(model, optimizer, paires_visuelles, phrases_nav, epochs=25):
    if not paires_visuelles and not phrases_nav:
        return
    model.train()
    criterion = nn.CrossEntropyLoss(ignore_index=TOKEN_TO_ID["<PAD>"])
    for _ in range(epochs):
        optimizer.zero_grad()
        total_loss = 0.0
        if paires_visuelles:
            vis_batch = torch.tensor([v for v, _ in paires_visuelles], dtype=torch.float32)
            seq_batch = []
            for _, mots in paires_visuelles:
                seq = [TOKEN_TO_ID["BOS"]] + [TOKEN_TO_ID[m] for m in mots] + [TOKEN_TO_ID["EOS"]]
                seq_batch.append(seq)
            data_v = torch.tensor(seq_batch, dtype=torch.long)
            logits_v = model.forward_text(data_v[:, :-1], visual_vec=vis_batch)
            loss_v = criterion(logits_v[:, 1:, :].reshape(-1, VOCAB_SIZE), data_v[:, 1:].reshape(-1))
            total_loss = total_loss + loss_v
        if phrases_nav:
            max_len = min(model.max_len, max(len(p) for p in phrases_nav))
            batch_n = []
            for p in phrases_nav:
                ids = [TOKEN_TO_ID[t] for t in p[:max_len]]
                ids += [TOKEN_TO_ID["<PAD>"]] * (max_len - len(ids))
                batch_n.append(ids)
            data_n = torch.tensor(batch_n, dtype=torch.long)
            logits_n = model.forward_text(data_n[:, :-1], visual_vec=None)
            loss_n = criterion(logits_n.reshape(-1, VOCAB_SIZE), data_n[:, 1:].reshape(-1))
            total_loss = total_loss + loss_n
        if isinstance(total_loss, torch.Tensor):
            total_loss.backward()
            optimizer.step()

class CerveauEmotionnel:
    def __init__(self):
        self.confiance = random.uniform(0.45, 0.70)
        self.curiosite = random.uniform(0.50, 0.85)
        self.calme = random.uniform(0.45, 0.85)
        self.sociabilite = random.uniform(0.50, 0.85)

    def etat_dominant(self):
        if self.confiance < 0.32:
            return "PEUR"
        if self.calme < 0.35:
            return "COMPETITIF"
        if self.curiosite > 0.68:
            return "CURIEUX"
        if self.curiosite < 0.35:
            return "CASANIER"
        return "CALME"

    def mettre_a_jour_pas(self, dist_home, objet_rapide_proche=False):
        facteur_eloignement = dist_home / (WORLD_SIZE * 0.6)
        self.confiance = float(np.clip(self.confiance - 0.012 * facteur_eloignement, 0.05, 1.0))
        if objet_rapide_proche:
            self.confiance = float(np.clip(self.confiance - 0.18, 0.05, 1.0))
            self.calme = float(np.clip(self.calme - 0.12, 0.05, 1.0))
        self.curiosite = float(np.clip(self.curiosite - 0.015, 0.05, 1.0))

    def sur_retour_home(self, succes_decouverte=False):
        gain_conf = 0.14 if succes_decouverte else 0.07
        self.confiance = float(np.clip(self.confiance + gain_conf, 0.05, 1.0))
        if succes_decouverte:
            self.sociabilite = float(np.clip(self.sociabilite + 0.08, 0.05, 1.0))
            self.calme = float(np.clip(self.calme + 0.06, 0.05, 1.0))

    def sur_repos_home(self):
        self.curiosite = float(np.clip(self.curiosite + 0.08, 0.05, 1.0))
        self.confiance = float(np.clip(self.confiance + 0.03, 0.05, 1.0))

    def sur_echec_ou_conflit(self):
        self.calme = float(np.clip(self.calme - 0.15, 0.05, 1.0))
        self.confiance = float(np.clip(self.confiance - 0.08, 0.05, 1.0))

class Agent:
    def __init__(self, agent_id):
        self.id = agent_id
        self.pos = HOME_POS.copy()
        self.trajectoire_visuelle = [self.pos.copy()]
        self.emotions = CerveauEmotionnel()
        self.mode = "REPOS"
        self.chemin_aller = []
        self.cible_rumeur = None
        self.trajet_planifie = []
        self.decouverte = None

    def budget_pas_dynamique(self, tour):
        base = 3 + tour // 15
        mod_emotion = 0.5 + self.emotions.confiance
        return int(np.clip(round(base * mod_emotion), 2, 14))

    def reset_a_home(self):
        self.pos = HOME_POS.copy()
        self.chemin_aller = []
        self.cible_rumeur = None
        self.trajet_planifie = []
        self.decouverte = None
        self.mode = "REPOS"

class MondeDynamique2D:
    def __init__(self, mode_couleurs=MODE_COULEURS_MONDE):
        self.mode_couleurs = mode_couleurs
        self.objets = []
        self._generer_objets()
        self.agents = [Agent(i) for i in range(NUM_AGENTS)]
        self.rumeurs = []
        self.dictionnaire_objets = {}
        self.prototypes_sensoriels = []
        self.lexique_emergent = {
            "forme": {}, "couleur": {}, "taille": {}, "mouvement": {}, "deplacement": {}
        }
        self.memoire_visuelle = []
        self.memoire_nav = []
        self.logs = []
        self.nb_zero_shot = 0
        self.cerveau = VisionLanguageBrain(VOCAB_SIZE)
        self.optimizer = torch.optim.Adam(self.cerveau.parameters(), lr=0.008)
        self.tour = 0

    def _generer_objets(self):
        if self.mode_couleurs == "MULTICOLORE":
            palette = [
                ("rouge_cerise",    [0.92, 0.08, 0.12]),
                ("rouge_framboise", [0.85, 0.12, 0.28]),
                ("bleu_cobalt",     [0.10, 0.25, 0.90]),
                ("bleu_ciel",       [0.20, 0.45, 0.95]),
                ("jaune_or",        [0.95, 0.82, 0.10]),
                ("vert_emeraude",   [0.12, 0.78, 0.30]),
            ]
        else:
            palette = [
                ("rouge_vif",       [0.98, 0.05, 0.05]),
                ("rouge_framboise", [0.85, 0.15, 0.35]),
                ("rose_corail",     [0.95, 0.45, 0.45]),
                ("bordeaux",        [0.55, 0.05, 0.10]),
            ]
        formes_keys = list(FORMES_BASE.keys())
        mouv_keys = list(MOUVEMENTS_BASE.keys())
        depl_keys = list(DEPLACEMENTS_BASE.keys())
        for i in range(NUM_OBJECTS):
            while True:
                pos = np.array([
                    random.uniform(12.0, WORLD_SIZE - 12.0),
                    random.uniform(12.0, WORLD_SIZE - 12.0)
                ], dtype=np.float32)
                if np.linalg.norm(pos - HOME_POS) > 22.0:
                    break
            f_nom = formes_keys[i % len(formes_keys)]
            c_nom, c_rgb = palette[i % len(palette)]
            t_nom = "petit" if i % 2 == 0 else "grand"
            t_val = random.uniform(0.15, 0.28) if t_nom == "petit" else random.uniform(0.80, 0.95)
            m_nom = mouv_keys[i % len(mouv_keys)]
            d_nom = depl_keys[i % len(depl_keys)]
            vitesse_carte = 0.0 if d_nom == "immobile" else (1.8 if d_nom == "lent" else 5.2)
            angle = random.uniform(0, 2 * math.pi)
            vel = np.array([math.cos(angle), math.sin(angle)], dtype=np.float32) * vitesse_carte
            capteur = (
                FORMES_BASE[f_nom] + c_rgb + [t_val] + [MOUVEMENTS_BASE[m_nom]] + [DEPLACEMENTS_BASE[d_nom]]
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
        palettes = {
            "MULTICOLORE": [
                ("rouge_cerise", [0.92, 0.08, 0.12]),
                ("rouge_framboise", [0.85, 0.12, 0.28]),
                ("bleu_cobalt", [0.10, 0.25, 0.90]),
                ("bleu_ciel", [0.20, 0.45, 0.95]),
                ("jaune_or", [0.95, 0.82, 0.10]),
                ("vert_emeraude", [0.12, 0.78, 0.30]),
            ]
        }
        palette = palettes.get(self.mode_couleurs, palettes["MULTICOLORE"])
        if pos is None:
            while True:
                pos = np.array([
                    random.uniform(12.0, WORLD_SIZE - 12.0),
                    random.uniform(12.0, WORLD_SIZE - 12.0),
                ], dtype=np.float32)
                if np.linalg.norm(pos - HOME_POS) > 22.0:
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
        t_nom = attributs.get("taille") or random.choice(["petit", "grand"])
        t_val = random.uniform(0.15, 0.28) if t_nom == "petit" else random.uniform(0.80, 0.95)
        m_nom = attributs.get("mouvement") or random.choice(mouvements)
        d_nom = attributs.get("deplacement") or random.choice(deplacements)
        vitesse = 0.0 if d_nom == "immobile" else (1.8 if d_nom == "lent" else 5.2)
        angle = random.uniform(0, 2 * math.pi)
        vel = np.array([math.cos(angle), math.sin(angle)], dtype=np.float32) * vitesse
        capteur = (
            FORMES_BASE[f_nom] + c_rgb + [t_val]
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
        self.dictionnaire_objets.pop(obj_id, None)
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
                if np.linalg.norm(nouvelle_pos - HOME_POS) < 16.0:
                    obj["vel"] *= -1.0
                obj["pos"] = np.clip(obj["pos"] + obj["vel"], 8.0, WORLD_SIZE - 8.0)
            elif m_nom != "statique":
                amp = 0.8 if m_nom == "oscille" else 1.8
                freq = 0.5 if m_nom == "oscille" else 1.4
                obj["phase"] += freq
                obj["pos"] = obj["pos_base"] + np.array([math.cos(obj["phase"]), math.sin(obj["phase"])]) * amp

    def seuils_adaptatifs(self):
        if len(self.prototypes_sensoriels) < 2:
            return {"forme": 0.25, "couleur": 0.32, "taille": 0.25, "mouv": 0.22, "depl": 0.22}
        mat = np.array(self.prototypes_sensoriels, dtype=np.float32)
        std_c = float(np.mean(np.std(mat[:, 3:6], axis=0)))
        std_t = float(np.std(mat[:, 6]))
        std_m = float(np.std(mat[:, 7]))
        std_d = float(np.std(mat[:, 8]))
        return {
            "forme": 0.25,
            "couleur": float(np.clip(0.55 * std_c, 0.12, 0.42)),
            "taille":  float(np.clip(0.55 * std_t, 0.12, 0.30)),
            "mouv":    float(np.clip(0.55 * std_m, 0.12, 0.28)),
            "depl":    float(np.clip(0.55 * std_d, 0.12, 0.28)),
        }

    def tous_mots_valides(self):
        mots = set()
        for d in self.dictionnaire_objets.values():
            for m in d["mots"]:
                mots.add(m)
        return mots

    def nouveau_mot_2_lettres(self):
        utilises = {m.lower() for m in self.tous_mots_valides()}
        for r in self.rumeurs:
            for m in r["mots"]:
                utilises.add(m.lower())
        while True:
            m = random.choice(TWO_LETTERS_LOW)
            if m not in utilises:
                return m

    def composer_phrase_5_mots(self, capteur_vec):
        self.prototypes_sensoriels.append(capteur_vec)
        seuils = self.seuils_adaptatifs()
        v = np.array(capteur_vec, dtype=np.float32)
        mots = [None, None, None, None, None]
        sources = list(self.dictionnaire_objets.values()) + self.rumeurs
        for ref in sources:
            r = np.array(ref["capteur"], dtype=np.float32)
            m_ref = ref["mots"]
            if mots[0] is None and np.linalg.norm(v[:3] - r[:3]) <= seuils["forme"]:
                mots[0] = m_ref[0]
            if mots[1] is None and np.linalg.norm(v[3:6] - r[3:6]) <= seuils["couleur"]:
                mots[1] = m_ref[1]
            if mots[2] is None and abs(v[6] - r[6]) <= seuils["taille"]:
                mots[2] = m_ref[2]
            if mots[3] is None and abs(v[7] - r[7]) <= seuils["mouv"]:
                mots[3] = m_ref[3]
            if mots[4] is None and abs(v[8] - r[8]) <= seuils["depl"]:
                mots[4] = m_ref[4]
        for idx in range(5):
            if mots[idx] is None:
                mots[idx] = self.nouveau_mot_2_lettres()
        return mots

    def enregistrer_apprentissage(self, mots_maj, capteur_vec, chemin_aller):
        retour = [INVERSE_DIR[d] for d in reversed(chemin_aller)]
        phrase_nav = ["ALLER"] + mots_maj + ["HOME"] + chemin_aller + ["VOIR"] + mots_maj + ["RETOUR"] + retour + ["HOME", "EOS"]
        self.memoire_nav.append(phrase_nav)
        self.memoire_visuelle.append((capteur_vec, mots_maj))

    def step(self):
        self.tour += 1
        self.mettre_a_jour_objets()
        nouvelle_donnee = False
        for ag in self.agents:
            dist_home = float(np.linalg.norm(ag.pos - HOME_POS))
            if dist_home <= HOME_RADIUS:
                if ag.mode == "RETOUR":
                    ag.emotions.sur_retour_home(succes_decouverte=ag.decouverte is not None)
                    if ag.decouverte:
                        obj_id, mots_dec, chemin, capteur_vec, type_dec = ag.decouverte
                        obj_info = next(o for o in self.objets if o["id"] == obj_id)
                        f_n, c_n, t_n, m_n, d_n = obj_info["attributs"]
                        if type_dec == "ZERO_SHOT":
                            if obj_id not in self.dictionnaire_objets:
                                self.dictionnaire_objets[obj_id] = {
                                    "mots": mots_dec,
                                    "capteur": capteur_vec,
                                    "humain": f"{f_n[:3]}+{c_n}+{t_n[:3]}+{m_n[:4]}+{d_n[:4]}",
                                }
                                self.enregistrer_apprentissage(mots_dec, capteur_vec, chemin)
                                nouvelle_donnee = True
                                self.logs.append(f"[T{self.tour}] ZERO-SHOT IA : '{' '.join(mots_dec)}'")
                        else:
                            rumeur_trouvee = next((r for r in self.rumeurs if r["obj_id"] == obj_id), None)
                            if rumeur_trouvee and rumeur_trouvee["auteur"] != ag.id:
                                mots_valides = [m.upper() for m in rumeur_trouvee["mots"]]
                                self.dictionnaire_objets[obj_id] = {
                                    "mots": mots_valides,
                                    "capteur": capteur_vec,
                                    "humain": f"{f_n[:3]}+{c_n}+{t_n[:3]}+{m_n[:4]}+{d_n[:4]}",
                                }
                                self.lexique_emergent["forme"][f_n] = mots_valides[0]
                                self.lexique_emergent["couleur"][c_n] = mots_valides[1]
                                self.lexique_emergent["taille"][t_n] = mots_valides[2]
                                self.lexique_emergent["mouvement"][m_n] = mots_valides[3]
                                self.lexique_emergent["deplacement"][d_n] = mots_valides[4]
                                self.enregistrer_apprentissage(mots_valides, capteur_vec, chemin)
                                nouvelle_donnee = True
                                self.logs.append(f"[T{self.tour}] VALIDÉ : '{' '.join(mots_valides)}' ({c_n}, {d_n})")
                                self.rumeurs.remove(rumeur_trouvee)
                            elif not rumeur_trouvee and obj_id not in self.dictionnaire_objets:
                                self.rumeurs.append({
                                    "mots": mots_dec,
                                    "obj_id": obj_id,
                                    "capteur": capteur_vec,
                                    "chemin": list(chemin),
                                    "auteur": ag.id,
                                    "verifie_par": {ag.id},
                                })
                                self.logs.append(f"[T{self.tour}] RUMEUR (Ag.{ag.id}) : '{' '.join(mots_dec)}'")
                    ag.reset_a_home()
                    ag.trajectoire_visuelle = [ag.pos.copy()]
                if ag.mode == "REPOS":
                    ag.emotions.sur_repos_home()
                    if ag.emotions.curiosite >= 0.45:
                        rumeurs_dispo = [r for r in self.rumeurs if ag.id not in r["verifie_par"]]
                        proba_verif = 0.80 * ag.emotions.calme
                        if rumeurs_dispo and random.random() < proba_verif:
                            cible = random.choice(rumeurs_dispo)
                            ag.mode = "VERIFIE"
                            ag.cible_rumeur = cible
                            ag.trajet_planifie = list(cible["chemin"])
                        else:
                            ag.mode = "EXPLORE"
                    continue
            if ag.mode == "RETOUR":
                if ag.chemin_aller:
                    derniere_dir = ag.chemin_aller.pop()
                    pas = DIRECTIONS[INVERSE_DIR[derniere_dir]] * AGENT_STEP_SIZE
                    ag.pos = np.clip(ag.pos + pas, 4.0, WORLD_SIZE - 4.0)
                else:
                    vect_home = HOME_POS - ag.pos
                    norm = np.linalg.norm(vect_home)
                    if norm > 0.1:
                        ag.pos += (vect_home / norm) * min(AGENT_STEP_SIZE, norm)
            elif ag.mode == "VERIFIE":
                if ag.trajet_planifie:
                    d = ag.trajet_planifie.pop(0)
                    nouvelle_pos = ag.pos + DIRECTIONS[d] * AGENT_STEP_SIZE
                    if 4.0 <= nouvelle_pos[0] <= WORLD_SIZE - 4.0 and 4.0 <= nouvelle_pos[1] <= WORLD_SIZE - 4.0:
                        ag.pos = nouvelle_pos
                        ag.chemin_aller.append(d)
                    else:
                        ag.emotions.sur_echec_ou_conflit()
                        ag.mode = "RETOUR"
                else:
                    cible_obj = next((o for o in self.objets if o["id"] == ag.cible_rumeur["obj_id"]), None)
                    if cible_obj and np.linalg.norm(ag.pos - cible_obj["pos"]) <= PERCEPTION_RADIUS * 1.3:
                        ag.decouverte = (
                            cible_obj["id"], ag.cible_rumeur["mots"],
                            list(ag.chemin_aller), cible_obj["capteur"], "VERIF"
                        )
                    else:
                        ag.emotions.sur_echec_ou_conflit()
                    ag.mode = "RETOUR"
            elif ag.mode == "EXPLORE":
                objet_rapide_proche = any(
                    o["attributs"][4] == "rapide" and np.linalg.norm(ag.pos - o["pos"]) <= PERCEPTION_RADIUS * 1.4
                    for o in self.objets
                )
                ag.emotions.mettre_a_jour_pas(dist_home, objet_rapide_proche=objet_rapide_proche)
                if ag.emotions.confiance < 0.25:
                    ag.mode = "RETOUR"
                else:
                    dirs_valides = []
                    for d, vec in DIRECTIONS.items():
                        np_pos = ag.pos + vec * AGENT_STEP_SIZE
                        if 5.0 <= np_pos[0] <= WORLD_SIZE - 5.0 and 5.0 <= np_pos[1] <= WORLD_SIZE - 5.0:
                            if not ag.chemin_aller or d != INVERSE_DIR[ag.chemin_aller[-1]]:
                                dirs_valides.append(d)
                    if dirs_valides and len(ag.chemin_aller) < ag.budget_pas_dynamique(self.tour):
                        d = random.choice(dirs_valides)
                        ag.pos = ag.pos + DIRECTIONS[d] * AGENT_STEP_SIZE
                        ag.chemin_aller.append(d)
                        objets_vus = [
                            o for o in self.objets
                            if np.linalg.norm(ag.pos - o["pos"]) <= PERCEPTION_RADIUS
                        ]
                        if objets_vus:
                            obj = objets_vus[0]
                            obj_id = obj["id"]
                            capteur = obj["capteur"]
                            mots_ia, conf = self.cerveau.decrire_perception(capteur, self.dictionnaire_objets)
                            if mots_ia and obj_id not in self.dictionnaire_objets:
                                self.nb_zero_shot += 1
                                ag.decouverte = (obj_id, mots_ia, list(ag.chemin_aller), capteur, "ZERO_SHOT")
                                ag.mode = "RETOUR"
                            elif obj_id not in self.dictionnaire_objets:
                                mots_5 = self.composer_phrase_5_mots(capteur)
                                ag.decouverte = (obj_id, mots_5, list(ag.chemin_aller), capteur, "NOUVEAU")
                                if ag.emotions.sociabilite >= 0.40:
                                    ag.mode = "RETOUR"
                    else:
                        ag.mode = "RETOUR"
            ag.trajectoire_visuelle.append(ag.pos.copy())
            if len(ag.trajectoire_visuelle) > 8:
                ag.trajectoire_visuelle.pop(0)
        if nouvelle_donnee:
            entrainer_vlm(
                self.cerveau,
                self.optimizer,
                self.memoire_visuelle,
                self.memoire_nav[-14:],
                epochs=25,
            )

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
