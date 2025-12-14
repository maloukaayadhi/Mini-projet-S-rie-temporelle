# streamlit_app_pro.py
import streamlit as st
import pandas as pd
import numpy as np
import json
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import io
import requests
import base64
from dotenv import load_dotenv
import os
from datetime import datetime, timedelta

# Configuration de la page avec thème pro
st.set_page_config(
    page_title="Bitcoin Analytics Platform",
    page_icon="₿",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS personnalisé pour un look professionnel
st.markdown("""
<style>
    /* Thème sombre élégant */
    .main {
        background: linear-gradient(135deg, #0f0f23 0%, #1a1a2e 100%);
    }
    
    /* Cards avec effet glassmorphism */
    .metric-card {
        background: rgba(255, 255, 255, 0.05);
        backdrop-filter: blur(10px);
        border-radius: 15px;
        padding: 20px;
        border: 1px solid rgba(255, 255, 255, 0.1);
        box-shadow: 0 8px 32px 0 rgba(31, 38, 135, 0.37);
        margin: 10px 0;
    }
    
    /* Titres stylés */
    .main-title {
        font-size: 3em;
        font-weight: 800;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 30px;
    }
    
    .section-title {
        font-size: 1.8em;
        font-weight: 700;
        color: #667eea;
        margin: 30px 0 20px 0;
        border-left: 5px solid #667eea;
        padding-left: 15px;
    }
    
    /* Boutons stylés */
    .stButton>button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 12px 30px;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 10px 20px rgba(102, 126, 234, 0.3);
    }
    
    /* Sidebar stylé */
    .css-1d391kg {
        background: rgba(15, 15, 35, 0.95);
    }
    
    /* Alertes personnalisées */
    .success-box {
        background: rgba(0, 255, 127, 0.1);
        border-left: 4px solid #00ff7f;
        padding: 15px;
        border-radius: 5px;
        margin: 10px 0;
    }
    
    .warning-box {
        background: rgba(255, 193, 7, 0.1);
        border-left: 4px solid #ffc107;
        padding: 15px;
        border-radius: 5px;
        margin: 10px 0;
    }
    
    .info-box {
        background: rgba(33, 150, 243, 0.1);
        border-left: 4px solid #2196f3;
        padding: 15px;
        border-radius: 5px;
        margin: 10px 0;
    }
</style>
""", unsafe_allow_html=True)

# --- Chargement des configurations ---
load_dotenv()

# Configuration des clés API
QROQ_API_KEY = os.getenv("QROQ_API_KEY") or os.getenv("GROQ_API_KEY")
HF_API_KEY = os.getenv("HF_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")

# Déterminer le fournisseur
if QROQ_API_KEY:
    LLM_PROVIDER = "qroq"
    LLM_API_KEY = QROQ_API_KEY
elif HF_API_KEY:
    LLM_PROVIDER = "huggingface"
    LLM_API_KEY = HF_API_KEY
elif OPENAI_API_KEY:
    LLM_PROVIDER = "openai"
    LLM_API_KEY = OPENAI_API_KEY
elif ANTHROPIC_API_KEY:
    LLM_PROVIDER = "anthropic"
    LLM_API_KEY = ANTHROPIC_API_KEY
else:
    LLM_PROVIDER = None
    LLM_API_KEY = None

MODEL_CONFIGS = {
    "qroq": {
        "models": ["llama-3.1-8b-instant", "llama-3.1-70b-versatile"],
        "api_url": "https://api.groq.com/openai/v1/chat/completions"
    },
    "huggingface": {
        "model": "nousresearch/gpt4all-mini",
        "api_url": "https://api-inference.huggingface.co/models/"
    },
    "openai": {
        "model": "gpt-3.5-turbo",
        "api_url": "https://api.openai.com/v1/chat/completions"
    },
    "anthropic": {
        "model": "claude-2",
        "api_url": "https://api.anthropic.com/v1/messages"
    },
}

# --- Fonctions utilitaires ---
def create_metric_card(title, value, delta=None, icon="📊"):
    """Crée une carte de métrique stylée"""
    delta_html = f"<p style='color: {'green' if delta and delta > 0 else 'red'}; font-size: 0.9em;'>{'▲' if delta and delta > 0 else '▼'} {abs(delta) if delta else 0}%</p>" if delta else ""
    
    card_html = f"""
    <div class="metric-card">
        <div style="display: flex; align-items: center; justify-content: space-between;">
            <div>
                <p style="color: #888; font-size: 0.9em; margin: 0;">{title}</p>
                <h2 style="color: #fff; margin: 10px 0;">{value}</h2>
                {delta_html}
            </div>
            <div style="font-size: 3em; opacity: 0.3;">{icon}</div>
        </div>
    </div>
    """
    return card_html

def is_model_results_json(data):
    """Vérifie si le JSON contient des résultats de modèles"""
    if isinstance(data, dict):
        known = ["ARIMA", "SARIMA", "VAR", "GARCH", "Prophet", "LSTM", "GRU", "ARIMA+LSTM"]
        return any(k in data.keys() for k in known)
    return False

def generate_sample_data(days=365):
    """Génère des données Bitcoin de démonstration"""
    dates = pd.date_range(end=datetime.now(), periods=days, freq='D')
    
    # Simulation d'un prix Bitcoin avec tendance et volatilité
    np.random.seed(42)
    trend = np.linspace(30000, 50000, days)
    seasonal = 5000 * np.sin(np.linspace(0, 4*np.pi, days))
    noise = np.random.normal(0, 2000, days)
    price = trend + seasonal + noise
    
    df = pd.DataFrame({
        'Date': dates,
        'Price': price,
        'Volume': np.random.uniform(20000, 80000, days),
        'Market_Cap': price * 19000000  # Approximation
    })
    
    return df

def create_price_chart(df):
    """Crée un graphique interactif du prix Bitcoin"""
    fig = go.Figure()
    
    # Ligne de prix principal
    fig.add_trace(go.Scatter(
        x=df['Date'],
        y=df['Price'],
        mode='lines',
        name='Prix BTC',
        line=dict(color='#667eea', width=2),
        fill='tozeroy',
        fillcolor='rgba(102, 126, 234, 0.1)'
    ))
    
    # Moyenne mobile 30 jours
    if len(df) >= 30:
        ma30 = df['Price'].rolling(window=30).mean()
        fig.add_trace(go.Scatter(
            x=df['Date'],
            y=ma30,
            mode='lines',
            name='MA 30j',
            line=dict(color='#ffc107', width=1, dash='dash')
        ))
    
    fig.update_layout(
        title='Évolution du Prix Bitcoin',
        xaxis_title='Date',
        yaxis_title='Prix (USD)',
        template='plotly_dark',
        hovermode='x unified',
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        height=500
    )
    
    return fig

def create_volume_chart(df):
    """Crée un graphique des volumes"""
    fig = go.Figure()
    
    colors = ['#667eea' if v > df['Volume'].median() else '#764ba2' for v in df['Volume']]
    
    fig.add_trace(go.Bar(
        x=df['Date'],
        y=df['Volume'],
        name='Volume',
        marker_color=colors
    ))
    
    fig.update_layout(
        title='Volume de Trading',
        xaxis_title='Date',
        yaxis_title='Volume',
        template='plotly_dark',
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        height=300
    )
    
    return fig

def create_model_comparison_chart(results):
    """Crée un graphique comparatif des performances des modèles"""
    models = []
    metrics = []
    
    # Extraire les métriques de chaque modèle
    for model_name, model_data in results.items():
        if isinstance(model_data, dict):
            if 'MAE' in model_data:
                models.append(model_name)
                metrics.append(model_data['MAE'])
    
    if not models:
        return None
    
    fig = go.Figure()
    
    fig.add_trace(go.Bar(
        x=models,
        y=metrics,
        text=[f'{m:.2f}' for m in metrics],
        textposition='auto',
        marker=dict(
            color=metrics,
            colorscale='Viridis',
            showscale=True
        )
    ))
    
    fig.update_layout(
        title='Comparaison des Modèles (MAE)',
        xaxis_title='Modèle',
        yaxis_title='Mean Absolute Error',
        template='plotly_dark',
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        height=400
    )
    
    return fig

def create_forecast_chart(historical_data, forecast_data):
    """Crée un graphique avec prévisions"""
    fig = go.Figure()
    
    # Données historiques
    fig.add_trace(go.Scatter(
        x=historical_data['Date'],
        y=historical_data['Price'],
        mode='lines',
        name='Historique',
        line=dict(color='#667eea', width=2)
    ))
    
    # Prévisions
    if forecast_data is not None and len(forecast_data) > 0:
        fig.add_trace(go.Scatter(
            x=forecast_data['Date'],
            y=forecast_data['Forecast'],
            mode='lines',
            name='Prévision',
            line=dict(color='#00ff7f', width=2, dash='dash')
        ))
        
        # Intervalle de confiance
        if 'Upper' in forecast_data.columns and 'Lower' in forecast_data.columns:
            fig.add_trace(go.Scatter(
                x=forecast_data['Date'],
                y=forecast_data['Upper'],
                mode='lines',
                line=dict(width=0),
                showlegend=False
            ))
            fig.add_trace(go.Scatter(
                x=forecast_data['Date'],
                y=forecast_data['Lower'],
                mode='lines',
                line=dict(width=0),
                fillcolor='rgba(0, 255, 127, 0.2)',
                fill='tonexty',
                name='Intervalle de confiance'
            ))
    
    fig.update_layout(
        title='Prix Bitcoin - Historique et Prévisions',
        xaxis_title='Date',
        yaxis_title='Prix (USD)',
        template='plotly_dark',
        hovermode='x unified',
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        height=500
    )
    
    return fig

def markdown_download_button(md_text: str, filename: str):
    """Crée un bouton de téléchargement pour le markdown"""
    b = md_text.encode("utf-8")
    b64 = base64.b64encode(b).decode()
    href = f'<a href="data:file/markdown;base64,{b64}" download="{filename}" style="text-decoration: none;"><button style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; border: none; border-radius: 10px; padding: 12px 30px; font-weight: 600; cursor: pointer;">⬇️ Télécharger le rapport (.md)</button></a>'
    st.markdown(href, unsafe_allow_html=True)

# --- Prompt LLM amélioré ---
PROMPT_TEMPLATE = """
Tu es un expert en Data Science spécialisé dans l'analyse de cryptomonnaies et les séries temporelles.
Voici les résultats de modèles de prévision pour le Bitcoin :

{json_results}

Fournis une analyse complète et professionnelle en Markdown incluant :

## 1. Résumé Exécutif
- Vue d'ensemble des résultats
- Principales conclusions
- Recommandations clés

## 2. Analyse Technique Détaillée
Pour chaque modèle :
- Performance (MAE, RMSE, MAPE)
- Forces et faiblesses
- Cas d'usage optimal

## 3. Comparaison des Modèles
- Classement par performance
- Trade-offs (précision vs complexité)
- Recommandation du meilleur modèle

## 4. Nouvelles Hypothèses de Modélisation
Propose 3 approches innovantes :
- Description du modèle
- Avantages potentiels
- Complexité d'implémentation

## 5. Recommandation d'Investissement
Basée sur les prévisions :
- Tendance prévue (Haussière/Baissière/Latérale)
- Niveau de confiance
- Horizons temporels (court/moyen/long terme)
- Facteurs de risque

## 6. Vulgarisation pour Décideurs
- Explication simple des résultats
- Implications business
- Actions recommandées

Sois précis, professionnel et actionnable dans ton analyse.
"""

def call_llm_qroq(prompt: str) -> str:
    """Appel à l'API Groq"""
    try:
        headers = {
            "Authorization": f"Bearer {LLM_API_KEY}",
            "Content-Type": "application/json"
        }

        models = MODEL_CONFIGS.get("qroq", {}).get("models", [])
        last_error = None

        for model_name in models:
            payload = {
                "model": model_name,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 2048,
                "temperature": 0.7
            }
            
            try:
                response = requests.post(
                    MODEL_CONFIGS["qroq"]["api_url"],
                    headers=headers,
                    json=payload,
                    timeout=60
                )

                if response.status_code != 200:
                    last_error = f"Model {model_name} -> Status {response.status_code}: {response.text}"
                    continue

                result = response.json()
                if "choices" in result and len(result["choices"]) > 0:
                    return result["choices"][0]["message"]["content"]
                
                last_error = f"Model {model_name} -> Réponse inattendue"
            except Exception as e:
                last_error = f"Model {model_name} -> Exception: {e}"

        raise RuntimeError(f"Tous les modèles ont échoué. Dernière erreur: {last_error}")
    except Exception as e:
        raise Exception(f"Erreur Groq: {e}")

def call_llm(json_results: dict) -> str:
    """Router pour appeler le LLM approprié"""
    prompt = PROMPT_TEMPLATE.format(
        json_results=json.dumps(json_results, indent=2, ensure_ascii=False)
    )
    
    try:
        if not LLM_PROVIDER or not LLM_API_KEY:
            raise RuntimeError("Aucune clé LLM configurée dans le fichier .env")
        
        if LLM_PROVIDER == "qroq":
            return call_llm_qroq(prompt)
        else:
            raise RuntimeError(f"Fournisseur '{LLM_PROVIDER}' non implémenté dans cette version")
    except Exception as e:
        return f"❌ Erreur LLM ({LLM_PROVIDER}): {e}"

# --- Interface principale ---
st.markdown('<h1 class="main-title">₿ Bitcoin Analytics Platform</h1>', unsafe_allow_html=True)

# Sidebar avec informations
with st.sidebar:
    st.image("https://upload.wikimedia.org/wikipedia/commons/4/46/Bitcoin.svg", width=100)
    st.markdown("## ⚙️ Configuration")
    
    # Statut de l'API
    if LLM_PROVIDER and LLM_API_KEY:
        st.markdown(f"""
        <div class="success-box">
            <strong>✅ LLM Actif</strong><br>
            Fournisseur: {LLM_PROVIDER.upper()}<br>
            Clé: {LLM_API_KEY[:10]}...
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="warning-box">
            <strong>⚠️ Aucun LLM configuré</strong><br>
            Ajoutez une clé API dans .env
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Options de visualisation
    st.markdown("## 📊 Options")
    show_volume = st.checkbox("Afficher le volume", value=True)
    show_ma = st.checkbox("Moyennes mobiles", value=True)
    forecast_days = st.slider("Jours de prévision", 7, 90, 30)
    
    st.markdown("---")
    
    # Mode démo
    demo_mode = st.checkbox("🎮 Mode Démo", value=False)
    
    st.markdown("---")
    st.markdown("""
    <div class="info-box">
        <strong>💡 À propos</strong><br>
        Plateforme d'analyse Bitcoin<br>
        avec IA et visualisations<br>
        Version: 2.0 Pro
    </div>
    """, unsafe_allow_html=True)

# Tabs pour organiser le contenu
tab1, tab2, tab3, tab4 = st.tabs(["📈 Dashboard", "🤖 Analyse IA", "📊 Modèles", "⚙️ Configuration"])

with tab1:
    # Dashboard principal
    st.markdown('<p class="section-title">Vue d\'ensemble</p>', unsafe_allow_html=True)
    
    # Métriques principales
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown(create_metric_card("Prix BTC", "$45,892", 2.34, "₿"), unsafe_allow_html=True)
    with col2:
        st.markdown(create_metric_card("Volume 24h", "$28.5B", 15.2, "💹"), unsafe_allow_html=True)
    with col3:
        st.markdown(create_metric_card("Market Cap", "$872B", -1.1, "📊"), unsafe_allow_html=True)
    with col4:
        st.markdown(create_metric_card("Dominance", "48.2%", 0.8, "👑"), unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Graphiques principaux
    if demo_mode:
        sample_df = generate_sample_data(365)
        
        # Graphique de prix
        price_fig = create_price_chart(sample_df)
        st.plotly_chart(price_fig, use_container_width=True)
        
        # Volume
        if show_volume:
            volume_fig = create_volume_chart(sample_df)
            st.plotly_chart(volume_fig, use_container_width=True)
        
        # Prévisions simulées
        st.markdown('<p class="section-title">Prévisions</p>', unsafe_allow_html=True)
        
        future_dates = pd.date_range(
            start=sample_df['Date'].iloc[-1] + timedelta(days=1),
            periods=forecast_days,
            freq='D'
        )
        
        last_price = sample_df['Price'].iloc[-1]
        forecast_values = last_price + np.cumsum(np.random.normal(100, 500, forecast_days))
        
        forecast_df = pd.DataFrame({
            'Date': future_dates,
            'Forecast': forecast_values,
            'Upper': forecast_values + 2000,
            'Lower': forecast_values - 2000
        })
        
        forecast_fig = create_forecast_chart(sample_df.tail(90), forecast_df)
        st.plotly_chart(forecast_fig, use_container_width=True)
    else:
        st.info("📁 Uploadez vos données dans l'onglet 'Analyse IA' ou activez le Mode Démo dans la sidebar")

with tab2:
    # Analyse IA
    st.markdown('<p class="section-title">Analyse Intelligente</p>', unsafe_allow_html=True)
    
    uploaded = st.file_uploader(
        "📤 Importer vos résultats (JSON ou CSV)",
        type=["json", "csv"],
        help="Uploadez un fichier JSON avec les résultats de vos modèles ou un CSV avec les données historiques"
    )
    
    if uploaded:
        try:
            if uploaded.name.endswith(".json"):
                content = uploaded.read()
                data = json.loads(content.decode("utf-8"))
                
                st.success("✅ Fichier JSON chargé avec succès")
                
                # Afficher les données dans un expander
                with st.expander("🔍 Voir les données brutes"):
                    st.json(data)
                
                # Générer le graphique de comparaison si possible
                comp_fig = create_model_comparison_chart(data)
                if comp_fig:
                    st.plotly_chart(comp_fig, use_container_width=True)
                
                st.markdown("---")
                
                # Bouton de génération
                col1, col2, col3 = st.columns([1, 2, 1])
                with col2:
                    if st.button("🚀 Générer l'Analyse IA", use_container_width=True):
                        if not LLM_PROVIDER or not LLM_API_KEY:
                            st.error("❌ Aucun LLM configuré. Ajoutez une clé API dans le fichier .env")
                        else:
                            with st.spinner(f"🤖 Analyse en cours avec {LLM_PROVIDER.upper()}..."):
                                report_md = call_llm(data)
                            
                            if report_md.startswith("❌"):
                                st.error(report_md)
                            else:
                                st.markdown('<p class="section-title">Rapport d\'Analyse</p>', unsafe_allow_html=True)
                                st.markdown(report_md)
                                
                                st.markdown("---")
                                markdown_download_button(report_md, f"rapport_bitcoin_{datetime.now().strftime('%Y%m%d')}.md")
            
            elif uploaded.name.endswith(".csv"):
                df = pd.read_csv(uploaded)
                st.success("✅ Fichier CSV chargé avec succès")
                
                st.dataframe(df.head(10), use_container_width=True)
                
                # Détection automatique des colonnes
                date_cols = [c for c in df.columns if "date" in c.lower() or c == "ds"]
                price_cols = [c for c in df.columns if "price" in c.lower() or c == "y" or c == "close"]
                
                if date_cols and price_cols:
                    df[date_cols[0]] = pd.to_datetime(df[date_cols[0]])
                    df = df.rename(columns={date_cols[0]: 'Date', price_cols[0]: 'Price'})
                    
                    # Créer des graphiques
                    fig = create_price_chart(df)
                    st.plotly_chart(fig, use_container_width=True)
                    
                    if 'Volume' in df.columns or 'volume' in df.columns:
                        vol_col = 'Volume' if 'Volume' in df.columns else 'volume'
                        df = df.rename(columns={vol_col: 'Volume'})
                        vol_fig = create_volume_chart(df)
                        st.plotly_chart(vol_fig, use_container_width=True)
                else:
                    st.warning("⚠️ Colonnes 'Date' et 'Price' non détectées automatiquement")
                    
        except Exception as e:
            st.error(f"❌ Erreur lors du traitement du fichier: {e}")

with tab3:
    # Comparaison des modèles
    st.markdown('<p class="section-title">Performance des Modèles</p>', unsafe_allow_html=True)
    
    # Tableau comparatif exemple
    model_data = {
        'Modèle': ['ARIMA', 'SARIMA', 'Prophet', 'LSTM', 'GRU', 'ARIMA+LSTM'],
        'MAE': [1234, 1156, 1089, 987, 1012, 876],
        'RMSE': [1567, 1489, 1398, 1234, 1267, 1098],
        'MAPE (%)': [2.8, 2.6, 2.4, 2.1, 2.3, 1.9],
        'Temps (s)': [2.3, 3.1, 5.7, 45.2, 38.9, 48.1]
    }
    
    model_df = pd.DataFrame(model_data)
    
    # Styling du dataframe
    st.dataframe(
        model_df.style.background_gradient(subset=['MAE', 'RMSE', 'MAPE (%)'], cmap='RdYlGn_r')
                      .background_gradient(subset=['Temps (s)'], cmap='YlOrRd')
                      .format({'MAE': '{:.0f}', 'RMSE': '{:.0f}', 'MAPE (%)': '{:.1f}', 'Temps (s)': '{:.1f}'}),
        use_container_width=True
    )
    
    st.markdown("---")
    
    # Graphiques de performance
    col1, col2 = st.columns(2)
    
    with col1:
        # Graphique MAE
        fig_mae = go.Figure(data=[
            go.Bar(x=model_df['Modèle'], y=model_df['MAE'],
                   marker_color='#667eea', text=model_df['MAE'],
                   textposition='outside')
        ])
        fig_mae.update_layout(
            title='Mean Absolute Error par Modèle',
            template='plotly_dark',
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            height=400
        )
        st.plotly_chart(fig_mae, use_container_width=True)
    
    with col2:
        # Graphique temps d'exécution
        fig_time = go.Figure(data=[
            go.Bar(x=model_df['Modèle'], y=model_df['Temps (s)'],
                   marker_color='#764ba2', text=model_df['Temps (s)'],
                   textposition='outside')
        ])
        fig_time.update_layout(
            title='Temps d\'Exécution (secondes)',
            template='plotly_dark',
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            height=400
        )
        st.plotly_chart(fig_time, use_container_width=True)

with tab4:
    # Configuration
    st.markdown('<p class="section-title">Configuration Avancée</p>', unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 🔑 Configuration API")
        
        # Inputs pour les clés API
        st.text_input(
            "Groq API Key",
            value=QROQ_API_KEY[:20] + "..." if QROQ_API_KEY else "",
            type="password",
            disabled=True,
            help="Configurez cette clé dans votre fichier .env"
        )
        
        st.text_input(
            "HuggingFace API Key",
            value=HF_API_KEY[:20] + "..." if HF_API_KEY else "",
            type="password",
            disabled=True,
            help="Configurez cette clé dans votre fichier .env"
        )
        
        st.markdown("---")
        
        st.markdown("### 📝 Instructions")
        st.markdown("""
        1. Créez un fichier `.env` à la racine du projet
        2. Ajoutez vos clés API :
        ```
        QROQ_API_KEY=votre_clé_ici
        HF_API_KEY=votre_clé_ici
        ```
        3. Redémarrez l'application
        """)
        
    with col2:
        st.markdown("### ⚙️ Paramètres d'Analyse")
        
        # Options de configuration
        confidence_level = st.slider(
            "Niveau de confiance (%)",
            min_value=80,
            max_value=99,
            value=95,
            help="Niveau de confiance pour les intervalles de prévision"
        )
        
        analysis_depth = st.selectbox(
            "Profondeur d'analyse",
            ["Rapide", "Standard", "Approfondie"],
            index=1,
            help="Plus l'analyse est approfondie, plus elle prend de temps"
        )
        
        include_technical = st.checkbox(
            "Inclure analyse technique",
            value=True,
            help="Ajoute des indicateurs techniques (RSI, MACD, etc.)"
        )
        
        include_sentiment = st.checkbox(
            "Inclure analyse de sentiment",
            value=False,
            help="Analyse du sentiment de marché (nécessite des données supplémentaires)"
        )
        
        st.markdown("---")
        
        st.markdown("### 🎯 Modèles Disponibles")
        
        models_available = {
            "ARIMA": "✅ Disponible",
            "SARIMA": "✅ Disponible",
            "Prophet": "✅ Disponible",
            "LSTM": "✅ Disponible",
            "GRU": "✅ Disponible",
            "Transformer": "🔄 En développement",
            "Ensemble": "✅ Disponible"
        }
        
        for model, status in models_available.items():
            st.markdown(f"**{model}**: {status}")
    
    st.markdown("---")
    
    # Section export et sauvegarde
    st.markdown('<p class="section-title">Export et Sauvegarde</p>', unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        <div class="metric-card">
            <h4>📄 Export Markdown</h4>
            <p>Exportez vos rapports au format Markdown pour une intégration facile dans vos documents.</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="metric-card">
            <h4>📊 Export Excel</h4>
            <p>Exportez vos données et résultats au format Excel pour une analyse approfondie.</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class="metric-card">
            <h4>📈 Export Graphiques</h4>
            <p>Sauvegardez vos visualisations en haute résolution (PNG, SVG, PDF).</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Section aide et documentation
    st.markdown('<p class="section-title">📚 Aide et Documentation</p>', unsafe_allow_html=True)
    
    with st.expander("❓ Comment utiliser cette plateforme"):
        st.markdown("""
        ### Guide d'utilisation rapide
        
        #### 1. Configuration initiale
        - Ajoutez vos clés API dans le fichier `.env`
        - Vérifiez le statut dans la sidebar (✅ = configuré)
        
        #### 2. Analyse de vos données
        - Allez dans l'onglet "Analyse IA"
        - Uploadez vos résultats (JSON) ou données brutes (CSV)
        - Cliquez sur "Générer l'Analyse IA"
        
        #### 3. Visualisation
        - L'onglet "Dashboard" affiche les graphiques principaux
        - Activez le "Mode Démo" pour tester sans données
        - Personnalisez l'affichage dans la sidebar
        
        #### 4. Comparaison des modèles
        - L'onglet "Modèles" compare les performances
        - Consultez les métriques (MAE, RMSE, MAPE)
        - Identifiez le meilleur modèle pour votre cas
        """)
    
    with st.expander("🔧 Dépannage"):
        st.markdown("""
        ### Problèmes courants
        
        **Erreur: Aucun LLM configuré**
        - Vérifiez que votre fichier `.env` existe
        - Assurez-vous que la clé API est valide
        - Redémarrez l'application après modification
        
        **Graphiques ne s'affichent pas**
        - Vérifiez le format de vos données (CSV doit avoir Date et Price)
        - Activez le Mode Démo pour tester l'affichage
        - Consultez les logs pour plus de détails
        
        **Analyse IA trop lente**
        - Choisissez "Analyse Rapide" dans Configuration
        - Réduisez la taille de vos données
        - Vérifiez votre connexion internet
        
        **Format JSON non reconnu**
        - Assurez-vous que votre JSON contient les clés de modèles (ARIMA, LSTM, etc.)
        - Vérifiez que les métriques sont présentes (MAE, RMSE)
        - Consultez l'exemple de format dans la documentation
        """)
    
    with st.expander("📖 Format des données"):
        st.markdown("""
        ### Format JSON attendu
        
        ```json
        {
          "ARIMA": {
            "MAE": 1234.56,
            "RMSE": 1567.89,
            "MAPE": 2.8,
            "AIC": 1234,
            "BIC": 1250
          },
          "LSTM": {
            "MAE": 987.65,
            "RMSE": 1234.56,
            "MAPE": 2.1
          }
        }
        ```
        
        ### Format CSV attendu
        
        ```csv
        Date,Price,Volume
        2024-01-01,45000,28500000
        2024-01-02,45200,30000000
        2024-01-03,44800,27000000
        ```
        
        **Colonnes requises :**
        - `Date` ou `ds` : Date au format YYYY-MM-DD
        - `Price`, `Close` ou `y` : Prix de clôture
        - `Volume` (optionnel) : Volume de trading
        """)
    
    with st.expander("🎓 Comprendre les métriques"):
        st.markdown("""
        ### Métriques de performance
        
        **MAE (Mean Absolute Error)**
        - Erreur moyenne en valeur absolue
        - Plus le MAE est faible, meilleur est le modèle
        - Unité : USD (pour le prix Bitcoin)
        
        **RMSE (Root Mean Squared Error)**
        - Racine carrée de l'erreur quadratique moyenne
        - Pénalise davantage les grandes erreurs
        - Plus sensible aux outliers que le MAE
        
        **MAPE (Mean Absolute Percentage Error)**
        - Erreur en pourcentage
        - Facilite la comparaison entre différents actifs
        - Un MAPE < 10% est considéré comme excellent
        
        **AIC/BIC (Akaike/Bayesian Information Criterion)**
        - Critères de sélection de modèles
        - Prennent en compte la complexité du modèle
        - Plus la valeur est faible, mieux c'est
        """)

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; padding: 20px; color: #666;">
    <p><strong>Bitcoin Analytics Platform v2.0</strong></p>
    <p>Développé avec ❤️ en Python | Powered by Streamlit, Plotly & LLMs</p>
    <p style="font-size: 0.8em;">⚠️ Disclaimer: Cette plateforme est à des fins éducatives uniquement. 
    Ne constitue pas un conseil financier.</p>
</div>
""", unsafe_allow_html=True)

# Fonction pour générer un rapport PDF (optionnel)
def generate_pdf_report(data, charts):
    """
    Fonction pour générer un rapport PDF complet
    Nécessite: pip install reportlab
    """
    pass

# Cache pour améliorer les performances
@st.cache_data
def load_and_process_data(file_content, file_type):
    """Cache les données chargées pour éviter les rechargements"""
    if file_type == "json":
        return json.loads(file_content)
    elif file_type == "csv":
        return pd.read_csv(io.StringIO(file_content.decode('utf-8')))

# Fonction pour sauvegarder les résultats
def save_results_to_json(results, filename="results_export.json"):
    """Sauvegarde les résultats dans un fichier JSON"""
    json_str = json.dumps(results, indent=2, ensure_ascii=False)
    b64 = base64.b64encode(json_str.encode()).decode()
    href = f'<a href="data:file/json;base64,{b64}" download="{filename}">📥 Télécharger JSON</a>'
    return href

# Fonction pour créer un rapport Excel
def create_excel_report(model_df):
    """Crée un rapport Excel avec les résultats"""
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine='openpyxl') as writer:
        model_df.to_excel(writer, sheet_name='Comparaison Modèles', index=False)
    
    output.seek(0)
    b64 = base64.b64encode(output.read()).decode()
    href = f'<a href="data:application/vnd.openxmlformats-officedocument.spreadsheetml.sheet;base64,{b64}" download="rapport_modeles.xlsx">📊 Télécharger Excel</a>'
    return href