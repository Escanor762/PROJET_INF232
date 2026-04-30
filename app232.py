import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.linear_model import LinearRegression

st.set_page_config(page_title="Analyseur INF 232", layout="wide")

st.title("📊 Plateforme d'Analyse Descriptive & Prédictive")
st.write("Projet INF 232 - Système d'Analyse Automatisé")

# 1. COLLECTE : Upload du fichier
uploaded_file = st.file_uploader("Choisissez un fichier CSV pour l'analyse", type="csv")

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    
    # 2. ANALYSE DESCRIPTIVE
    st.subheader("1. Aperçu et Statistiques")
    col1, col2 = st.columns(2)
    with col1:
        st.write("Les 5 premières lignes :")
        st.dataframe(df.head())
    with col2:
        st.write("Description statistique :")
        st.write(df.describe())

    # 3. VISUALISATION (CRÉATIVITÉ)
    st.subheader("2. Visualisation des données")
    columns = df.columns.tolist()
    x_axis = st.selectbox("Choisissez l'axe X", columns)
    y_axis = st.selectbox("Choisissez l'axe Y", columns)
    
    fig = px.scatter(df, x=x_axis, y=y_axis, title=f"{y_axis} en fonction de {x_axis}")
    st.plotly_chart(fig)

    # 4. RÉGRESSION LINÉAIRE (POINT 1 DU PROGRAMME)
    st.subheader("3. Analyse Prédictive (Régression Simple)")
    if st.button("Lancer la régression"):
        # On prépare les données (simplifié)
        X = df[[x_axis]].values
        y = df[y_axis].values
        model = LinearRegression().fit(X, y)
        score = model.score(X, y)
        st.success(f"Modèle entraîné ! Précision ($R^2$) : {score:.2f}")