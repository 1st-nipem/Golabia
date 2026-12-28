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

    def seuils_adaptatifs(self):
        if len(self.prototypes_sensoriels) < 2:
            return {"forme": 0.25, "couleur": 0.32, "taille": 0.25, "mouv": 0.22, "depl": 0.22}