import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier


st.title("✈️ Previsão de Atraso de Voos")


@st.cache_data
def load_data():
    return pd.read_csv("flights.csv")

df = load_data()


@st.cache_resource
def train_model(df):
    X = df.drop("delayed", axis=1)
    y = df["delayed"]

    categorical_features = ["airline", "origin", "destination", "weather"]
    numeric_features = ["departure_hour", "day_of_week"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
            ("num", "passthrough", numeric_features)
        ]
    )

    model = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=100,
            random_state=42
        ))
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model.fit(X_train, y_train)
    return model

model = train_model(df)



st.subheader("🧾 Informações do voo")

airline = st.selectbox("Companhia aérea", df["airline"].unique())
origin = st.selectbox(
    "Origem", 
    options=df["origin"].unique(),
    format_func=lambda x: {
        "CNF":"Confins",
        "FOR":"Fortaleza",
        "GRU":"Guarulhos",
        "SSA":"Salvador",
        "CWB":"Curitiba",
        "BEL":"Belém",
        "REC":"Recife",
        "GIG":"Galeão",
        "POA":"Porto Alegre",
        "BSB":"Brasília",
    }[x]
)
destination = st.selectbox(
    "Destino", 
    options=df["destination"].unique(),
    format_func=lambda x: {
        "CNF":"Confins",
        "FOR":"Fortaleza",
        "GRU":"Guarulhos",
        "SSA":"Salvador",
        "CWB":"Curitiba",
        "BEL":"Belém",
        "REC":"Recife",
    }[x]
)

weather = st.selectbox(
    "Clima", 
    options=df["weather"].unique(),
    format_func=lambda x: {
        "Clear": "Céu limpo", "Rain": "Chuva", "Fog": "Nevoeiro", "Wind":"Ventania", "Storm":"Tempestade"
    }[x]
)

day_of_week = st.selectbox(
    "Dia da semana",
    options=[0, 1, 2, 3, 4, 5, 6],
    format_func=lambda x: [
        "Domingo", "Segunda", "Terça", "Quarta",
        "Quinta", "Sexta", "Sábado"
    ][x]
)
departure_hour = st.slider("Hora de partida", 0, 23, 12)



if st.button("🔮 Prever atraso"):
    novo_voo = pd.DataFrame([{
        "airline": airline,
        "origin": origin,
        "destination": destination,
        "departure_hour": departure_hour,
        "day_of_week": day_of_week,
        "weather": weather
    }])

    prediction = model.predict(novo_voo)[0]

    if prediction == 1:
        st.error("⚠️ Este voo tem ALTA chance de atraso!")
    else:
        st.success("✅ Este voo NÃO deve atrasar.")

