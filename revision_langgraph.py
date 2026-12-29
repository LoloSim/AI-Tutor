from typing import TypedDict, Optional, List
from langgraph.graph import StateGraph, START, END

# On réutilise directement toute ta logique déjà fonctionnelle !
import revision_agents as ra


# ==============================================================================
# 1. L'ÉTAT PARTAGÉ (comme une struct passée par référence entre les fonctions)
# ==============================================================================

class EtatRevision(TypedDict):
    notes: str
    fiche: Optional[ra.FicheRevision]
    points_faibles: List[str]
    exercice: Optional[ra.Exercice]
    sympy_ok: bool
    essais_generation: int
    reponse_etudiant: str
    verdict_sympy: Optional[bool]
    evaluation: Optional[ra.Evaluation]
    continuer: bool


# ==============================================================================
# 2. LES NŒUDS DU GRAPHE
# ==============================================================================

def noeud_extracteur(state: EtatRevision) -> dict:
    print("=== [LangGraph] Nœud Extracteur ===")
    fiche = ra.agent_extracteur(state["notes"])
    print(f"Sujet : {fiche.sujet}")
    print(f"Notions : {', '.join(fiche.notions_cles)}")
    print(f"Formules : {fiche.formules}\n")

    points_faibles = ra.charger_points_faibles(fiche.sujet)
    if points_faibles:
        print(f"[Mémoire SQLite] Points à cibler : {', '.join(points_faibles)}\n")

    return {
        "fiche": fiche,
        "points_faibles": points_faibles,
        "essais_generation": 0,
    }


def noeud_generateur(state: EtatRevision) -> dict:
    essais = state.get("essais_generation", 0) + 1
    print(f"=== [LangGraph] Nœud Générateur (essai {essais}) ===")

    exercice = ra.agent_generateur(
        state["fiche"],
        difficulte_cible="moyen",
        points_faibles=state["points_faibles"] if state["points_faibles"] else None,
    )

    # Si l'exercice est censé être vérifiable par SymPy, on valide la syntaxe
    sympy_ok = True
    if exercice.operation_sympy != "aucune":
        solution_exacte = ra.verifier_exercice_sympy(exercice)
        sympy_ok = solution_exacte is not None

    return {
        "exercice": exercice,
        "sympy_ok": sympy_ok,
        "essais_generation": essais,
    }


def noeud_reponse_utilisateur(state: EtatRevision) -> dict:
    exercice = state["exercice"]
    print(f"[Difficulté : {exercice.difficulte}]")
    if exercice.solution_sympy:
        print(f"[SymPy actif : {exercice.operation_sympy} de {exercice.expression_sympy}]")
    print(f"Énoncé : {exercice.enonce}\n")

    rep = input("Ta réponse (ou 'q' pour quitter) : ").strip()
    if rep.lower() == "q":
        return {"reponse_etudiant": rep, "continuer": False}

    return {"reponse_etudiant": rep, "continuer": True}


def noeud_tuteur(state: EtatRevision) -> dict:
    exercice = state["exercice"]
    rep = state["reponse_etudiant"]

    verdict_sympy = ra.comparer_reponse_sympy(rep, exercice.solution_sympy)
    if verdict_sympy is not None:
        print(f"[Verdict SymPy : {'ÉQUIVALENT' if verdict_sympy else 'DIFFÉRENT'}]")

    print("\n=== [LangGraph] Nœud Tuteur ===")
    evaluation = ra.agent_tuteur(exercice, rep, verdict_sympy)
    print(f"Résultat : {'Correct' if evaluation.est_correct else 'À revoir'} ({evaluation.score}/10)")
    print(f"Feedback : {evaluation.feedback}")
    if evaluation.points_a_revoir:
        print(f"Points à revoir : {', '.join(evaluation.points_a_revoir)}")
    print(f"\n[Solution attendue] : {exercice.solution_attendue}")
    if exercice.solution_sympy:
        print(f"[Solution exacte SymPy] : {exercice.solution_sympy}\n")

    # Sauvegarde dans SQLite et mise à jour des points faibles
    ra.sauvegarder_tentative(state["fiche"].sujet, exercice, rep, verdict_sympy, evaluation)
    nouveaux_points = ra.charger_points_faibles(state["fiche"].sujet)

    choix = input("Faire un autre exercice sur cette fiche ? (o/n) : ").strip().lower()
    return {
        "verdict_sympy": verdict_sympy,
        "evaluation": evaluation,
        "points_faibles": nouveaux_points,
        "continuer": (choix == "o"),
        "essais_generation": 0,  # Réinitialise pour le prochain exercice
    }


# ==============================================================================
# 3. LES ARÊTES CONDITIONNELLES (les "if/else" du graphe)
# ==============================================================================

def route_apres_generateur(state: EtatRevision) -> str:
    """Si SymPy a échoué à parser l'exercice, on redemande au générateur (max 2 essais)."""
    if not state["sympy_ok"] and state["essais_generation"] < 2:
        print("[LangGraph] Expression SymPy invalide -> retour automatique au Générateur.")
        return "regenerer"
    return "poser_question"


def route_apres_utilisateur(state: EtatRevision) -> str:
    """Permet de quitter proprement si l'utilisateur a tapé 'q'."""
    if not state["continuer"]:
        return "fin"
    return "corriger"


def route_apres_tuteur(state: EtatRevision) -> str:
    """Boucle vers un nouvel exercice ou termine le graphe."""
    if state["continuer"]:
        return "nouvel_exercice"
    return "fin"


# ==============================================================================
# 4. CONSTRUCTION ET LANCEMENT DU GRAPHE
# ==============================================================================

def construire_graphe():
    builder = StateGraph(EtatRevision)

    # Ajout des nœuds
    builder.add_node("extracteur", noeud_extracteur)
    builder.add_node("generateur", noeud_generateur)
    builder.add_node("reponse_utilisateur", noeud_reponse_utilisateur)
    builder.add_node("tuteur", noeud_tuteur)

    # Connexions
    builder.add_edge(START, "extracteur")
    builder.add_edge("extracteur", "generateur")

    builder.add_conditional_edges(
        "generateur",
        route_apres_generateur,
        {
            "regenerer": "generateur",
            "poser_question": "reponse_utilisateur",
        },
    )

    builder.add_conditional_edges(
        "reponse_utilisateur",
        route_apres_utilisateur,
        {
            "corriger": "tuteur",
            "fin": END,
        },
    )

    builder.add_conditional_edges(
        "tuteur",
        route_apres_tuteur,
        {
            "nouvel_exercice": "generateur",
            "fin": END,
        },
    )

    return builder.compile()


if __name__ == "__main__":
    ra.init_db()

    notes_exemple = """
    Dérivée d'une fonction composée (règle de chaîne) : (f(g(x)))' = f'(g(x)) * g'(x).
    Ex: la dérivée de sin(3x^2) est cos(3x^2) * 6x.
    Dérivée du produit : (u*v)' = u'v + uv'.
    """

    chemin = input("Chemin vers un fichier .pdf/.txt/.md (ou Entrée pour l'exemple) : ").strip()
    notes = ra.charger_notes_depuis_fichier(chemin) if chemin else notes_exemple

    app = construire_graphe()

    # Lance le graphe avec l'état initial
    app.invoke({
        "notes": notes,
        "fiche": None,
        "points_faibles": [],
        "exercice": None,
        "sympy_ok": True,
        "essais_generation": 0,
        "reponse_etudiant": "",
        "verdict_sympy": None,
        "evaluation": None,
        "continuer": True,
    })
    print("\nGraphe terminé.")