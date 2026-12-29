"""Cerveau visuo-linguistique (PyTorch)."""

import numpy as np
import torch
import torch.nn as nn

from src.constantes import *  # noqa: F401,F403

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
        mots_valides = sorted({
            mot for entree in dictionnaire_objets.values()
            for mot in entree["mots"] if mot in TOKEN_TO_ID
        })
        if not mots_valides:
            return None, 0.0
        valid_ids = torch.tensor(
            [TOKEN_TO_ID[mot] for mot in mots_valides], dtype=torch.long
        )
        self.eval()
        vis_tensor = torch.as_tensor([capteur_vec], dtype=torch.float32)
        tokens = [TOKEN_TO_ID["BOS"]]
        mots_predits = []
        confs = []
        for _ in range(5):
            x = torch.tensor([tokens], dtype=torch.long)
            logits = self.forward_text(x, visual_vec=vis_tensor)[0, -1]
            probs = torch.softmax(logits, dim=-1)
            probabilites_valides = probs.index_select(0, valid_ids)
            meilleur_index = int(probabilites_valides.argmax().item())
            meilleure_p = float(probabilites_valides[meilleur_index].item())
            meilleur_mot = mots_valides[meilleur_index]
            if meilleure_p >= seuil_confiance:
                mots_predits.append(meilleur_mot)
                confs.append(meilleure_p)
                tokens.append(TOKEN_TO_ID[meilleur_mot])
            else:
                return None, meilleure_p
        return mots_predits, sum(confs) / len(confs)


def _token_id(token):
    """Convertit un token en ID ; les tokens inconnus deviennent UNK."""
    return TOKEN_TO_ID.get(token, TOKEN_TO_ID["UNK"])


def _encoder_phrase_navigation(phrase, max_len):
    """Encode une séquence de navigation sans interrompre l'entraînement."""
    ids = [_token_id(token) for token in phrase[:max_len]]
    ids += [TOKEN_TO_ID["<PAD>"]] * (max_len - len(ids))
    return ids

def entrainer_vlm(model, optimizer, paires_visuelles, phrases_nav, epochs=8):
    """Entraîne le VLM sur des mini-fenêtres préconverties une seule fois."""
    if not paires_visuelles and not phrases_nav:
        return

    criterion = nn.CrossEntropyLoss(ignore_index=TOKEN_TO_ID["<PAD>"])
    vis_batch = None
    data_v = None
    data_n = None

    if paires_visuelles:
        vis_batch = torch.as_tensor(
            [v for v, _ in paires_visuelles], dtype=torch.float32
        )
        seq_batch = [
            [TOKEN_TO_ID["BOS"]]
            + [_token_id(m) for m in mots]
            + [TOKEN_TO_ID["EOS"]]
            for _, mots in paires_visuelles
        ]
        data_v = torch.tensor(seq_batch, dtype=torch.long)

    if phrases_nav:
        max_len = min(model.max_len, max(len(phrase) for phrase in phrases_nav))
        batch_n = []
        for phrase in phrases_nav:
            ids = _encoder_phrase_navigation(phrase, max_len)
            batch_n.append(ids)
        data_n = torch.tensor(batch_n, dtype=torch.long)

    model.train()
    for _ in range(max(1, int(epochs))):
        optimizer.zero_grad()
        total_loss = None
        if data_v is not None:
            logits_v = model.forward_text(data_v[:, :-1], visual_vec=vis_batch)
            loss_v = criterion(
                logits_v[:, 1:, :].reshape(-1, VOCAB_SIZE),
                data_v[:, 1:].reshape(-1),
            )
            total_loss = loss_v
        if data_n is not None:
            logits_n = model.forward_text(data_n[:, :-1], visual_vec=None)
            loss_n = criterion(
                logits_n.reshape(-1, VOCAB_SIZE), data_n[:, 1:].reshape(-1)
            )
            total_loss = loss_n if total_loss is None else total_loss + loss_n
        if total_loss is not None:
            total_loss.backward()
            optimizer.step()
