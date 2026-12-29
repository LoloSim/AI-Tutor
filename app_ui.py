import os
import tempfile
import streamlit as st
import revision_agents as ra

# ==============================================================================
# CONFIGURATION DE LA PAGE
# ==============================================================================
st.set_page_config(
    page_title="Assistant de Révision IA",
    page_icon="🎓",
    layout="wide",
)

# ==============================================================================
# PROTECTION PAR MOT DE PASSE
# ==============================================================================
if "authentifie" not in st.session_state:
    st.session_state.authentifie = False

if not st.session_state.authentifie:
    st.title("🔒 Accès restreint")
    mot_de_passe = st.text_input("Entre le mot de passe pour accéder à l'assistant :", type="password")
    if st.button("Se connecter"):
        # Remplace par le mot de passe stocké dans les Secrets Streamlit
        if mot_de_passe == st.secrets.get("APP_PASSWORD", ""):
            st.session_state.authentifie = True
            st.rerun()
        else:
            st.error("Mot de passe incorrect.")
    st.stop()  # Empêche le reste de l'application (et les appels Gemini) de s'exécuter

# Initialisation de la base SQLite
ra.init_db()

# Variables persistantes entre les clics (mémoire de l'interface)
if "fiche" not in st.session_state:
    st.session_state.fiche = None
if "exercice" not in st.session_state:
    st.session_state.exercice = None
if "evaluation" not in st.session_state:
    st.session_state.evaluation = None
if "verdict_sympy" not in st.session_state:
    st.session_state.verdict_sympy = None
if "points_faibles" not in st.session_state:
    st.session_state.points_faibles = []


# ==============================================================================
# BARRE LATÉRALE : IMPORTATION DES NOTES & MÉMOIRE SQLITE
# ==============================================================================
with st.sidebar:
    st.title("📚 Tes notes de cours")

    # Vérification visuelle de la clé API
    if not os.environ.get("GEMINI_API_KEY"):
        st.error("La variable GEMINI_API_KEY n'est pas définie dans ton terminal.")
        st.stop()

    fichier_uploade = st.file_uploader(
        "Dépose un fichier (.pdf, .txt, .md)",
        type=["pdf", "txt", "md"],
    )

    notes_texte = st.text_area(
        "Ou colle tes notes ici :",
        height=150,
        placeholder="Ex: Dérivée du produit (u*v)' = u'v + uv'...",
    )

    if st.button("✨ Analyser mes notes (Extracteur)", type="primary", use_container_width=True):
        contenu_notes = ""

        # Si un fichier est déposé, on le sauvegarde temporairement pour pypdf
        if fichier_uploade is not None:
            suffix = os.path.splitext(fichier_uploade.name)[1]
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(fichier_uploade.getvalue())
                chemin_tmp = tmp.name
            try:
                contenu_notes = ra.charger_notes_depuis_fichier(chemin_tmp)
            finally:
                os.remove(chemin_tmp)
        elif notes_texte.strip():
            contenu_notes = notes_texte.strip()

        if not contenu_notes:
            st.warning("Dépose un fichier ou colle du texte avant d'analyser.")
        else:
            with st.spinner("L'Agent Extracteur lit tes notes..."):
                fiche = ra.agent_extracteur(contenu_notes)
                st.session_state.fiche = fiche
                st.session_state.exercice = None
                st.session_state.evaluation = None
                st.session_state.points_faibles = ra.charger_points_faibles(fiche.sujet)
            st.success("Fiche générée !")

    # Affichage des points faibles enregistrés dans SQLite
    if st.session_state.fiche:
        st.divider()
        st.subheader("🧠 Points faibles (SQLite)")
        if st.session_state.points_faibles:
            for p in st.session_state.points_faibles:
                st.warning(f"• {p}")
        else:
            st.info("Aucun point faible enregistré pour ce sujet.")


# ==============================================================================
# ZONE PRINCIPALE
# ==============================================================================
st.title("🎓 Assistant de Révision Multi-Agents")

if st.session_state.fiche is None:
    st.info("👈 Commence par déposer un PDF ou coller tes notes dans la barre latérale à gauche.")
    st.stop()

fiche = st.session_state.fiche

# --- 1. AFFICHAGE DE LA FICHE DE RÉVISION ---
with st.expander(f"📋 Fiche de révision : {fiche.sujet}", expanded=True):
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Notions clés**")
        for notion in fiche.notions_cles:
            st.markdown(f"- {notion}")
    with col2:
        st.markdown("**Formules**")
        for formule in fiche.formules:
            st.code(formule, language="text")

# --- 2. GÉNÉRATION D'EXERCICE ---
st.divider()
col_diff, col_btn = st.columns([1, 2])
with col_diff:
    difficulte = st.selectbox("Difficulté ciblée", ["facile", "moyen", "difficile"], index=1)
with col_btn:
    st.write("")  # Alignement vertical
    st.write("")
    if st.button("🎲 Générer un nouvel exercice", use_container_width=True):
        with st.spinner("L'Agent Générateur prépare un exercice (vérification SymPy)..."):
            ex = ra.agent_generateur(
                fiche,
                difficulte_cible=difficulte,
                points_faibles=st.session_state.points_faibles or None,
            )
            ra.verifier_exercice_sympy(ex)
            st.session_state.exercice = ex
            st.session_state.evaluation = None
            st.session_state.verdict_sympy = None

# --- 3. RÉSOLUTION & CORRECTION ---
if st.session_state.exercice is not None:
    ex = st.session_state.exercice

    st.subheader(f"✏️ Exercice ({ex.difficulte})")
    st.markdown(f"> {ex.enonce}")

    if ex.solution_sympy:
        st.caption(f"⚙️ Vérification SymPy active : `{ex.operation_sympy}` de `{ex.expression_sympy}`")

    with st.form("formulaire_reponse"):
        reponse_utilisateur = st.text_input(
            "Ta réponse :",
            placeholder="Ex: (6*x**2 + 6*x + 2)*exp(2*x) ou ta démarche...",
        )
        soumettre = st.form_submit_button("✅ Corriger ma réponse", type="primary")

    if soumettre and reponse_utilisateur.strip():
        with st.spinner("Vérification SymPy + Agent Tuteur en cours..."):
            verdict = ra.comparer_reponse_sympy(reponse_utilisateur, ex.solution_sympy)
            evaluation = ra.agent_tuteur(ex, reponse_utilisateur, verdict)

            # Sauvegarde automatique dans SQLite
            ra.sauvegarder_tentative(fiche.sujet, ex, reponse_utilisateur, verdict, evaluation)
            st.session_state.verdict_sympy = verdict
            st.session_state.evaluation = evaluation
            st.session_state.points_faibles = ra.charger_points_faibles(fiche.sujet)

# --- 4. RÉSULTAT DU TUTEUR ---
if st.session_state.evaluation is not None:
    eval_res = st.session_state.evaluation
    verdict = st.session_state.verdict_sympy

    st.divider()
    st.subheader("📊 Correction du Tuteur")

    m1, m2, m3 = st.columns(3)
    m1.metric("Note", f"{eval_res.score} / 10")
    m2.metric("Statut", "Correct ✅" if eval_res.est_correct else "À revoir ⚠️")
    if verdict is True:
        m3.metric("SymPy", "Équivalent ✅")
    elif verdict is False:
        m3.metric("SymPy", "Différent ❌")
    else:
        m3.metric("SymPy", "N/A")

    if eval_res.est_correct:
        st.success(eval_res.feedback)
    else:
        st.error(eval_res.feedback)

    if eval_res.points_a_revoir:
        st.markdown("**Points à revoir enregistrés en mémoire :**")
        for pt in eval_res.points_a_revoir:
            st.markdown(f"- {pt}")

    with st.expander("Voir la solution attendue"):
        st.markdown(st.session_state.exercice.solution_attendue)
        if st.session_state.exercice.solution_sympy:
            st.code(st.session_state.exercice.solution_sympy, language="python")