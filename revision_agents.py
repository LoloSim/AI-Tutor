import os
import time
from pypdf import PdfReader
from typing import List, Literal, Optional
from pydantic import BaseModel, Field
from google import genai
from google.genai import types
from google.genai.errors import ServerError
import sympy as sp
import sqlite3

# ==============================================================================
# 1. SCHÉMAS DE DONNÉES (PYDANTIC)
# ==============================================================================

class FicheRevision(BaseModel):
    sujet: str = Field(description="Le titre ou sujet principal des notes.")
    notions_cles: List[str] = Field(description="Liste des concepts essentiels à maîtriser.")
    formules: List[str] = Field(default_factory=list, description="Formules mathématiques ou règles clés.")

class Exercice(BaseModel):
    enonce: str = Field(description="L'énoncé clair de l'exercice à résoudre.")
    solution_attendue: str = Field(description="La démarche complète et la réponse finale.")
    difficulte: Literal["facile", "moyen", "difficile"] = Field(description="Niveau de difficulté estimé.")
    # Nouveaux champs pour SymPy
    operation_sympy: Literal["derivee", "integrale", "aucune"] = Field(
        default="aucune",
        description="Type de calcul symbolique s'il s'agit d'une dérivée ou d'une intégrale indéfinie en x."
    )
    expression_sympy: Optional[str] = Field(
        default=None,
        description="Expression de départ en syntaxe Python/SymPy (ex: '(3*x**2 + 1)*log(2*x)'). Utiliser ** pour les puissances et log() pour ln()."
    )
    solution_sympy: Optional[str] = Field(
        default=None,
        description="Réponse finale attendue en syntaxe Python/SymPy (sans '+ C' pour les intégrales)."
    )

class Evaluation(BaseModel):
    est_correct: bool = Field(description="Vrai si la réponse finale et la démarche sont essentiellement justes.")
    score: int = Field(ge=0, le=10, description="Note sur 10.")
    feedback: str = Field(description="Commentaire pédagogique constructif expliquant ce qui est bon ou faux.")
    points_a_revoir: List[str] = Field(default_factory=list, description="Notions précises à retravailler en cas d'erreur.")


# ==============================================================================
# 2. UTILITAIRE SYMPY (VÉRIFICATION DÉTERMINISTE)
# ==============================================================================

x = sp.Symbol("x")

def verifier_exercice_sympy(exercice: Exercice) -> Optional[str]:
    """Vérifie le calcul du Générateur avec SymPy. Retourne la vraie expression si vérifiable."""
    if exercice.operation_sympy == "aucune" or not exercice.expression_sympy:
        return None
    try:
        expr_depart = sp.sympify(exercice.expression_sympy)
        if exercice.operation_sympy == "derivee":
            resultat_exact = sp.diff(expr_depart, x)
        elif exercice.operation_sympy == "integrale":
            resultat_exact = sp.integrate(expr_depart, x)
        else:
            return None

        # Si l'IA a fourni solution_sympy, on vérifie qu'elle est équivalente
        if exercice.solution_sympy:
            sol_ia = sp.sympify(exercice.solution_sympy)
            if sp.simplify(resultat_exact - sol_ia) != 0:
                print(f"[SymPy] Correction du générateur : {exercice.solution_sympy} -> {resultat_exact}")
                exercice.solution_sympy = str(resultat_exact)
        else:
            exercice.solution_sympy = str(resultat_exact)

        return str(resultat_exact)
    except Exception as e:
        print(f"[SymPy] Vérification ignorée (parsing impossible : {e})")
        return None


def comparer_reponse_sympy(reponse_etudiant: str, solution_sympy: Optional[str]) -> Optional[bool]:
    """Compare la réponse de l'étudiant à la solution exacte avec SymPy."""
    if not solution_sympy:
        return None
    try:
        # Petites conversions pratiques pour l'utilisateur (ex: ^ -> **, ln -> log)
        rep_nettoyee = reponse_etudiant.replace("^", "**").replace("ln(", "log(")
        # Enlève un éventuel "+ C" ou "+C" à la fin pour la comparaison
        rep_nettoyee = rep_nettoyee.replace("+ C", "").replace("+C", "").strip()

        expr_etudiant = sp.sympify(rep_nettoyee)
        expr_attendue = sp.sympify(solution_sympy)
        return sp.simplify(expr_etudiant - expr_attendue) == 0
    except Exception:
        return None


# ==============================================================================
# 3. INITIALISATION DU CLIENT & UTILITAIRE D'APPEL (AVEC RETRY 503)
# ==============================================================================

MODEL_ID = "gemini-3.5-flash-lite"
client = genai.Client()

def appeler_agent(system_instruction: str, prompt: str, schema: type[BaseModel]) -> BaseModel:
    max_essais = 3
    for essai in range(1, max_essais + 1):
        try:
            response = client.models.generate_content(
                model=MODEL_ID,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    response_mime_type="application/json",
                    response_schema=schema,
                    temperature=0.3,
                ),
            )
            return schema.model_validate_json(response.text)
        except ServerError:
            if essai == max_essais:
                raise
            print(f"[API saturée (503), nouvel essai {essai}/{max_essais} dans 5 secondes...]")
            time.sleep(5)


# ==============================================================================
# 4. LES 3 AGENTS (RÔLES SPÉCIALISÉS)
# ==============================================================================

def agent_extracteur(notes_brutes: str) -> FicheRevision:
    system_prompt = (
        "Tu es un assistant académique expert en synthèse. "
        "Analyse les notes de cours brutes fournies et extrais une fiche de révision structurée, "
        "claire et concise en français."
    )
    prompt = f"Voici mes notes de cours brutes :\n\n{notes_brutes}"
    return appeler_agent(system_prompt, prompt, FicheRevision)


def agent_generateur(fiche: FicheRevision, difficulte_cible: str = "moyen", points_faibles: Optional[List[str]] = None) -> Exercice:
    system_prompt = (
        "Tu es un professeur de mathématiques et sciences. "
        "À partir d'une fiche de révision, conçois un exercice pertinent. "
        "Si c'est une dérivée ou une intégrale en x, remplis aussi les champs SymPy en syntaxe Python valide "
        "(utiliser '*' pour la multiplication explicite, '**' pour les exposants, 'log' pour le logarithme naturel)."
    )
    consigne_faiblesses = ""
    if points_faibles:
        consigne_faiblesses = f"\nInsiste particulièrement sur ces points à revoir : {', '.join(points_faibles)}."

    prompt = (
        f"Fiche de révision :\n{fiche.model_dump_json(indent=2)}\n\n"
        f"Génère un exercice de niveau '{difficulte_cible}'.{consigne_faiblesses}"
    )
    return appeler_agent(system_prompt, prompt, Exercice)


def agent_tuteur(exercice: Exercice, reponse_utilisateur: str, verdict_sympy: Optional[bool]) -> Evaluation:
    system_prompt = (
        "Tu es un tuteur bienveillant mais rigoureux. "
        "Compare la réponse de l'étudiant à la solution attendue. "
        "Si un verdict SymPy est fourni, fie-toi absolument à lui pour la justesse algébrique finale."
    )
    info_sympy = "Non disponible (vérifie par toi-même)."
    if verdict_sympy is True:
        info_sympy = "VRAI (mathématiquement équivalent à la solution exacte)."
    elif verdict_sympy is False:
        info_sympy = "FAUX (non équivalent algébriquement à la solution exacte)."

    prompt = (
        f"Énoncé : {exercice.enonce}\n\n"
        f"Solution attendue : {exercice.solution_attendue}\n\n"
        f"Solution exacte SymPy : {exercice.solution_sympy}\n"
        f"Verdict SymPy sur la réponse de l'étudiant : {info_sympy}\n\n"
        f"Réponse de l'étudiant : {reponse_utilisateur}"
    )
    return appeler_agent(system_prompt, prompt, Evaluation)

# ==============================================================================
# 4B. LECTURE DE FICHIERS (PDF / TXT / MD)
# ==============================================================================

def charger_notes_depuis_fichier(chemin: str) -> str:
    """Lit un fichier .pdf, .txt ou .md et retourne son texte brut."""
    chemin = chemin.strip().strip('"').strip("'")  # Retire les guillemets si tu glisses le fichier dans le terminal

    if not os.path.exists(chemin):
        raise FileNotFoundError(f"Fichier introuvable : {chemin}")

    extension = os.path.splitext(chemin)[1].lower()

    if extension == ".pdf":
        reader = PdfReader(chemin)
        pages = []
        for i, page in enumerate(reader.pages, start=1):
            texte = page.extract_text() or ""
            if texte.strip():
                pages.append(f"--- Page {i} ---\n{texte}")
        return "\n\n".join(pages)

    elif extension in (".txt", ".md"):
        with open(chemin, "r", encoding="utf-8") as f:
            return f.read()

    else:
        raise ValueError(f"Format non supporté ({extension}). Utilise .pdf, .txt ou .md.")

# ==============================================================================
# 4C. MÉMOIRE LOCALE (SQLITE)
# ==============================================================================

DB_PATH = "revision_memory.db"

def init_db():
    """Crée la base de données SQLite et les tables si elles n'existent pas."""
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS tentatives (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                date TEXT DEFAULT (datetime('now', 'localtime')),
                sujet TEXT NOT NULL,
                difficulte TEXT,
                enonce TEXT,
                reponse_etudiant TEXT,
                verdict_sympy INTEGER,
                est_correct INTEGER,
                score INTEGER,
                feedback TEXT
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS points_faibles (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                sujet TEXT NOT NULL,
                notion TEXT NOT NULL,
                occurrences INTEGER DEFAULT 1,
                derniere_date TEXT DEFAULT (datetime('now', 'localtime')),
                UNIQUE(sujet, notion)
            )
        """)
        conn.commit()


def sauvegarder_tentative(
    sujet: str,
    exercice: Exercice,
    reponse_etudiant: str,
    verdict_sympy: Optional[bool],
    evaluation: Evaluation,
):
    """Enregistre la tentative et met à jour le compteur des points faibles."""
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            INSERT INTO tentatives (sujet, difficulte, enonce, reponse_etudiant, verdict_sympy, est_correct, score, feedback)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            sujet,
            exercice.difficulte,
            exercice.enonce,
            reponse_etudiant,
            None if verdict_sympy is None else int(verdict_sympy),
            int(evaluation.est_correct),
            evaluation.score,
            evaluation.feedback,
        ))

        for point in evaluation.points_a_revoir:
            notion = point.strip()
            if not notion:
                continue
            conn.execute("""
                INSERT INTO points_faibles (sujet, notion, occurrences, derniere_date)
                VALUES (?, ?, 1, datetime('now', 'localtime'))
                ON CONFLICT(sujet, notion) DO UPDATE SET
                    occurrences = occurrences + 1,
                    derniere_date = datetime('now', 'localtime')
            """, (sujet, notion))
        conn.commit()


def charger_points_faibles(sujet: str, limite: int = 5) -> List[str]:
    """Retourne les points les plus fréquemment ratés pour ce sujet."""
    with sqlite3.connect(DB_PATH) as conn:
        rows = conn.execute("""
            SELECT notion
            FROM points_faibles
            WHERE sujet = ?
            ORDER BY occurrences DESC, derniere_date DESC
            LIMIT ?
        """, (sujet, limite)).fetchall()
    return [row[0] for row in rows]

# ==============================================================================
# 5. ORCHESTRATEUR (BOUCLE PRINCIPALE)
# ==============================================================================

def executer_session():
    if not os.environ.get("GEMINI_API_KEY"):
        print("Erreur : La variable d'environnement GEMINI_API_KEY n'est pas définie.")
        return

    init_db()

    notes_exemple = """
    Dérivée d'une fonction composée (règle de chaîne) : (f(g(x)))' = f'(g(x)) * g'(x).
    Ex: la dérivée de sin(3x^2) est cos(3x^2) * 6x.
    Dérivée du produit : (u*v)' = u'v + uv'.
    Ne pas oublier la constante d'intégration C pour les primitives/intégrales indéfinies.
    """

    choix_notes = input(
        "Chemin vers un fichier .pdf/.txt/.md (ou appuie sur Entrée pour utiliser l'exemple intégré) : "
    ).strip()

    if choix_notes:
        try:
            notes_a_analyser = charger_notes_depuis_fichier(choix_notes)
            if not notes_a_analyser.strip():
                print("Aucun texte extractible trouvé (PDF scanné en image ?). On utilise l'exemple.")
                notes_a_analyser = notes_exemple
            else:
                print(f"[Fichier chargé : {len(notes_a_analyser)} caractères extraits]\n")
        except Exception as e:
            print(f"Erreur de lecture ({e}). On utilise l'exemple intégré.\n")
            notes_a_analyser = notes_exemple
    else:
        notes_a_analyser = notes_exemple

    print("=== 1. Agent Extracteur ===")
    fiche = agent_extracteur(notes_a_analyser)
    print(f"Sujet : {fiche.sujet}")
    print(f"Notions : {', '.join(fiche.notions_cles)}")
    print(f"Formules : {fiche.formules}\n")

    historique = []
    points_a_revoir_precedents = charger_points_faibles(fiche.sujet)
    if points_a_revoir_precedents:
        print(f"[Mémoire SQLite] Points à cibler pour ce sujet : {', '.join(points_a_revoir_precedents)}\n")

    while True:
        print("=== 2. Agent Générateur ===")
        exercice = agent_generateur(
            fiche,
            difficulte_cible="moyen",
            points_faibles=points_a_revoir_precedents if points_a_revoir_precedents else None,
        )
        # Vérification déterministe de l'exercice
        solution_exacte = verifier_exercice_sympy(exercice)

        print(f"[Difficulté : {exercice.difficulte}]")
        if solution_exacte:
            print(f"[SymPy actif : {exercice.operation_sympy} de {exercice.expression_sympy}]")
        print(f"Énoncé : {exercice.enonce}\n")

        reponse_etudiant = input("Ta réponse (ou 'q' pour quitter, ex: 6*x*log(2*x)+3*x+1/x) : ").strip()
        if reponse_etudiant.lower() == "q":
            break

        # Comparaison déterministe de ta réponse
        verdict_sympy = comparer_reponse_sympy(reponse_etudiant, exercice.solution_sympy)
        if verdict_sympy is not None:
            print(f"[Verdict SymPy : {'ÉQUIVALENT' if verdict_sympy else 'DIFFÉRENT'}]")

        print("\n=== 3. Agent Tuteur ===")
        evaluation = agent_tuteur(exercice, reponse_etudiant, verdict_sympy)
        print(f"Résultat : {'Correct' if evaluation.est_correct else 'À revoir'} ({evaluation.score}/10)")
        print(f"Feedback : {evaluation.feedback}")
        if evaluation.points_a_revoir:
            print(f"Points à revoir : {', '.join(evaluation.points_a_revoir)}")
        print(f"\n[Solution attendue] : {exercice.solution_attendue}")
        if exercice.solution_sympy:
            print(f"[Solution exacte SymPy] : {exercice.solution_sympy}\n")

        historique.append({
            "exercice": exercice.model_dump(),
            "reponse": reponse_etudiant,
            "verdict_sympy": verdict_sympy,
            "evaluation": evaluation.model_dump(),
        })
        sauvegarder_tentative(fiche.sujet, exercice, reponse_etudiant, verdict_sympy, evaluation)
        points_a_revoir_precedents = charger_points_faibles(fiche.sujet)

        continuer = input("Faire un autre exercice sur cette fiche ? (o/n) : ").strip().lower()
        if continuer != "o":
            break

    print(f"\nSession terminée. {len(historique)} exercice(s) complété(s).")


if __name__ == "__main__":
    executer_session()