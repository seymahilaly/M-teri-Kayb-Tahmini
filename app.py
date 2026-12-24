"""Interactive Cell2Cell churn demo for classroom presentation."""

from pathlib import Path
import os
import urllib.request

import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).parent
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
import matplotlib.pyplot as plt

DATA_PATH = ROOT / "data" / "Cell2Cell-train.csv"
DATA_URL = (
    "https://raw.githubusercontent.com/dilayapici/Customer-Churn-Analysis/"
    "main/cell2celltrain.csv"
)
DROP_COLUMNS = [
    "CustomerID", "Churn", "RetentionCalls", "RetentionOffersAccepted",
    "MadeCallToRetentionTeam",
]
st.set_page_config(
    page_title="Cell2Cell | Müşteri Kaybı Laboratuvarı",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
  .stApp { background: #f4f6f3; color: #17313a; }
  .stApp label, .stApp [data-testid="stWidgetLabel"],
  .stApp [data-testid="stWidgetLabel"] p,
  .stApp [data-testid="stRadio"] label,
  .stApp [data-testid="stRadio"] label p,
  .stApp [data-testid="stCaptionContainer"] p {
      color: #17313a !important; opacity: 1 !important; }
  [data-testid="stHeader"] { background: rgba(244,246,243,.92); }
  .block-container { max-width: 1240px; padding-top: 1.6rem; }
  .hero { background: linear-gradient(125deg,#102f3c,#14554f); color: #fff;
          padding: 30px 34px; border-radius: 22px; margin-bottom: 20px; }
  .hero h1 { color: #fff; margin: 0 0 8px 0; letter-spacing: -.04em; }
  .hero p { color: #d4e2dd; margin: 0; font-size: 1rem; }
  .kicker { color: #bce56d; letter-spacing: .13em; text-transform: uppercase;
            font-size: .74rem; font-weight: 800; }
  div[data-testid="stMetric"] { background: #fff; border: 1px solid #dce5df;
      border-radius: 15px; padding: 14px 17px; }
  div[data-testid="stMetric"] [data-testid="stMetricLabel"],
  div[data-testid="stMetric"] [data-testid="stMetricLabel"] p {
      color: #52676d !important; opacity: 1 !important; }
  div[data-testid="stMetric"] [data-testid="stMetricValue"],
  div[data-testid="stMetric"] [data-testid="stMetricValue"] div,
  div[data-testid="stMetric"] [data-testid="stMetricValue"] p {
      color: #17313a !important; opacity: 1 !important; }
  div[data-testid="stMetric"] [data-testid="stMetricDelta"] { color: #087e78 !important; }
  .note { color: #52676d; font-size: .9rem; }
  .riskbox { background: #fff; border: 1px solid #dce5df; border-radius: 18px;
      padding: 18px 22px; }
  .small { color: #60757d; font-size: .82rem; }
</style>
""", unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def load_data():
    if not DATA_PATH.exists():
        DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        with st.spinner("Cell2Cell veri dosyası indiriliyor…"):
            urllib.request.urlretrieve(DATA_URL, DATA_PATH)
    return pd.read_csv(DATA_PATH)


@st.cache_resource(show_spinner="İki model eğitiliyor; ilk açılışta kısa bir süre alabilir...")
def train_models(df):
    model_df = df.dropna(subset=["MonthlyRevenue", "Churn"]).copy()
    model_df["Churn"] = model_df["Churn"].map({"No": 0, "Yes": 1}).astype(int)
    X = model_df.drop(columns=DROP_COLUMNS, errors="ignore")
    y = model_df["Churn"]
    numeric = X.select_dtypes(include="number").columns.tolist()
    categorical = X.select_dtypes(exclude="number").columns.tolist()
    preprocessor = ColumnTransformer([
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), numeric),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=50)),
        ]), categorical),
    ])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=.2, random_state=42, stratify=y
    )
    estimators = {
        "Lojistik Regresyon": LogisticRegression(
            max_iter=2000, class_weight="balanced", solver="liblinear"
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=250, min_samples_leaf=5, class_weight="balanced",
            random_state=42, n_jobs=-1,
        ),
    }
    fitted, results = {}, {}
    for name, estimator in estimators.items():
        model = Pipeline([("prep", preprocessor), ("model", estimator)])
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        score = model.predict_proba(X_test)[:, 1]
        fitted[name] = model
        results[name] = {
            "Accuracy": accuracy_score(y_test, pred),
            "Precision": precision_score(y_test, pred, zero_division=0),
            "Recall": recall_score(y_test, pred, zero_division=0),
            "F1": f1_score(y_test, pred, zero_division=0),
            "ROC-AUC": roc_auc_score(y_test, score),
            "matrix": confusion_matrix(y_test, pred),
        }
    test_rows = X_test.copy()
    test_rows["Churn"] = y_test
    return fitted, results, X, y, test_rows, model_df


def format_percent(value):
    return f"{value:.1%}".replace(".", ",")


df = load_data()
models, results, X, y, test_rows, model_df = train_models(df)

st.markdown("""
<div class="hero">
 <div class="kicker">Veri madenciliği · canlı demo</div>
 <h1>Müşteri Kaybı Laboratuvarı</h1>
 <p>Bir Cell2Cell abonesi seçin, müşteri davranışını değiştirin ve modelin risk skorunun nasıl değiştiğini deneyin.</p>
</div>
""", unsafe_allow_html=True)

total_n = len(model_df)
churn_rate = model_df["Churn"].mean()
col1, col2, col3, col4 = st.columns(4)
col1.metric(
    "Analiz edilen abone", f"{total_n:,}".replace(",", "."),
    help="Ham 51.047 kayıttan MonthlyRevenue alanı boş olan 156 satır çıkarıldı.",
)
col2.metric(
    "Verideki kayıp oranı", format_percent(churn_rate),
    help="Etiketi Churn=Yes olan abonelerin analizdeki oranı.",
)
col3.metric(
    "Model girdisi", f"{X.shape[1]} değişken",
    help="Kimlik ve üç elde tutma alanı çıkarıldıktan sonra kullanılan tahmin özellikleri.",
)
col4.metric(
    "Test için ayrılan abone", f"{len(test_rows):,}".replace(",", "."),
    help="Eğitimde kullanılmayan, performans ölçümü için ayrılan %20 test kümesi.",
)

tab_demo, tab_data, tab_models = st.tabs([
    "🎛️ Risk simülatörü", "📊 Veriyi keşfet", "🧪 Model performansı"
])

with tab_demo:
    st.subheader("Bir müşteri profiliyle deneyin")
    st.markdown(
        "Model gerçek operatör kayıtları üzerinde eğitildi. Seçilen örnek müşteriyle başlayın; "
        "aşağıdaki beş özelliği değiştirince diğer özellikler seçilen kayıttaki değerlerinde kalır."
    )
    left, right = st.columns([1.04, .96], gap="large")
    with left:
        model_name = st.selectbox("Tahmin modeli", list(models))
        candidates = test_rows.drop(columns="Churn")
        candidate_ids = candidates.index.to_list()
        chosen_index = st.selectbox(
            "Örnek kayıt", candidate_ids[:100],
            format_func=lambda idx: f"Anonim örnek #{candidate_ids.index(idx)+1:03d}",
            key="sample_record",
        )
        base = candidates.loc[chosen_index]
        st.caption("Müşteri kimliği gösterilmez. Örnek kayıt, risk tahmini için başlangıç profili olarak kullanılır.")
        with st.form("scenario"):
            values = {}
            for feature, label_text, step in [
                ("MonthsInService", "Hizmet süresi (ay)", 1),
                ("MonthlyMinutes", "Aylık kullanım (dakika)", 25),
                ("MonthlyRevenue", "Aylık gelir (USD)", 1),
                ("CustomerCareCalls", "Müşteri hizmetleri araması", 1),
                ("DroppedCalls", "Kesilen çağrı", 1),
            ]:
                series = model_df[feature].dropna()
                lo, hi = float(series.quantile(.01)), float(series.quantile(.99))
                if hi <= lo:
                    hi = lo + step
                default = float(base[feature]) if pd.notna(base[feature]) else float(series.median())
                default = min(max(default, lo), hi)
                if step == 1:
                    values[feature] = st.slider(
                        label_text, min_value=int(lo), max_value=int(hi),
                        value=int(round(default)), step=1, key=f"{feature}_{chosen_index}"
                    )
                else:
                    values[feature] = st.slider(
                        label_text, min_value=int(lo), max_value=int(hi),
                        value=int(round(default / step) * step), step=step,
                        key=f"{feature}_{chosen_index}"
                    )
            threshold = st.slider("Risk karar eşiği", .20, .80, .50, .05,
                                  help="Eşik düşerse daha çok abone riskli işaretlenir; yanlış alarm artabilir.")
            run = st.form_submit_button("Riski hesapla", type="primary", use_container_width=True)
        if run:
            scenario = base.copy()
            for feature, value in values.items():
                scenario[feature] = value
            score = float(models[model_name].predict_proba(pd.DataFrame([scenario]))[0, 1])
            st.session_state["demo_result"] = {
                "score": score, "threshold": threshold, "model": model_name,
                "values": values,
            }

    with right:
        result = st.session_state.get("demo_result")
        st.markdown("### Tahmin sonucu")
        if result:
            score = result["score"]
            is_risk = score >= result["threshold"]
            st.metric("Model risk skoru", format_percent(score))
            st.progress(min(max(score, 0), 1))
            if is_risk:
                st.error("Eşik üzerinde: bu örnek riskli müşteri olarak işaretlendi.")
            else:
                st.success("Eşiğin altında: bu örnek riskli olarak işaretlenmedi.")
            st.caption(
                f"{result['model']} · karar eşiği {format_percent(result['threshold'])}. "
                "Skor kalibre edilmiş ticari olasılık değildir."
            )
            st.markdown("**Demo aksiyonu**")
            if result["values"]["DroppedCalls"] >= model_df["DroppedCalls"].quantile(.75):
                st.write("• Kesilen çağrı yoğunluğu için kapsama ve hat kalitesi kontrolü öner.")
            if result["values"]["CustomerCareCalls"] >= model_df["CustomerCareCalls"].quantile(.75):
                st.write("• Tekrarlayan destek ihtiyacı için müşteriyle geri dönüş görüşmesi planla.")
            if result["values"]["MonthsInService"] <= model_df["MonthsInService"].quantile(.25):
                st.write("• Yeni abone deneyimini ve ilk ay sorunlarını kontrol et.")
            if not any([
                result["values"]["DroppedCalls"] >= model_df["DroppedCalls"].quantile(.75),
                result["values"]["CustomerCareCalls"] >= model_df["CustomerCareCalls"].quantile(.75),
                result["values"]["MonthsInService"] <= model_df["MonthsInService"].quantile(.25),
            ]):
                st.write("• Aboneyi izle; kampanya öncesi teklif maliyeti ve müşteri değerini karşılaştır.")
            st.caption("Aksiyonlar eşik tabanlı demo önerileridir; model tarafından öğrenilmiş nedensel açıklamalar değildir.")
        else:
            st.info("Soldan bir profil seçip değerleri ayarlayın, ardından **Riski hesapla** düğmesine basın.")
        st.markdown("#### Nasıl deneyebilirsiniz?")
        st.markdown(
            "1. Bir örnek müşteri profili seçin.\n"
            "2. Müşteri hizmetleri araması ya da kesilen çağrıyı artırın.\n"
            "3. Risk skorunun ve eşik kararının nasıl değiştiğini inceleyin.\n"
            "4. Aynı profili iki modelle deneyin."
        )

with tab_data:
    st.subheader("Veri içinde neler görüyoruz?")
    tenure = model_df.assign(
        HizmetSuresi=pd.cut(
            model_df["MonthsInService"], [-1, 12, 24, 36, 100],
            labels=["0–12 ay", "13–24 ay", "25–36 ay", "37+ ay"],
        )
    ).groupby("HizmetSuresi", observed=True)["Churn"].agg(["count", "mean"])
    tenure["Kayıp oranı (%)"] = (tenure["mean"] * 100).round(1)
    a, b = st.columns([1.05, .95])
    with a:
        st.markdown("#### Hizmet süresine göre kayıp oranı")
        fig, ax = plt.subplots(figsize=(8, 4))
        tenure["Kayıp oranı (%)"].plot(kind="bar", ax=ax, color="#087e78")
        ax.set_ylabel("Kayıp oranı (%)")
        ax.set_xlabel("Hizmet süresi")
        ax.tick_params(axis="x", rotation=0)
        fig.tight_layout()
        st.pyplot(fig, clear_figure=True)
        st.dataframe(tenure[["count", "Kayıp oranı (%)"]].rename(
            columns={"count": "Abone sayısı"}
        ), width="stretch")
    with b:
        st.markdown("#### Gerçek müşteri kayıtları")
        st.write("Ham dosya: **51.047 satır × 58 sütun**")
        st.write("Gelir alanı eksik 156 kayıt çıkarıldı; analizde **50.891 abone** kaldı.")
        st.write("Churn sınıfı `Yes` / `No` olarak etiketlenmiş.")
        st.write("Kimlik ve üç elde tutma alanı tahmin girdilerinden çıkarıldı.")
        st.markdown(
            "[Veri kökeni ve değişken grupları](https://empulse.readthedocs.io/en/stable/guide/datasets/cell2cell.html)"
        )

with tab_models:
    st.subheader("Hangi model hangi durumda daha uygun?")
    st.write(
        "Aşağıdaki sonuçlar, modellerin eğitimde kullanılmayan aynı test aboneleri üzerindeki "
        "tahminlerini karşılaştırır. Ayrılacak müşterileri kaçırmamak mı, gereksiz risk uyarılarını "
        "azaltmak mı istediğinize göre metrikleri yorumlayın."
    )
    metric_rows = []
    for name, result in results.items():
        metric_rows.append({
            "Model": name,
            "Genel doğruluk": result["Accuracy"],
            "Risk uyarısı isabeti": result["Precision"],
            "Ayrılanları yakalama": result["Recall"],
            "Denge puanı": result["F1"],
            "Sıralama başarısı": result["ROC-AUC"],
        })
    metric_df = pd.DataFrame(metric_rows).set_index("Model")
    st.dataframe(metric_df.style.format("{:.3f}"), width="stretch")
    with st.expander("Bu ölçüler ne anlama geliyor?"):
        st.markdown(
            "- **Genel doğruluk:** Tüm müşteriler içinde doğru sınıflandırılanların oranı.\n"
            "- **Risk uyarısı isabeti:** Riskli denilenlerin ne kadarı gerçekten ayrılmış? Yüksek olması gereksiz teklifleri azaltmaya yardımcı olur.\n"
            "- **Ayrılanları yakalama:** Gerçekten ayrılanların ne kadarı riskli olarak bulundu? Yüksek olması kaybedilecek müşterileri kaçırmamaya yardımcı olur.\n"
            "- **Denge puanı:** Risk uyarısı isabetiyle ayrılanları yakalamayı birlikte özetler.\n"
            "- **Sıralama başarısı:** Modelin ayrılma riski yüksek müşterileri daha üst sıraya koyma başarısı."
        )
    st.caption("Değerler 0–1 arasındadır; 1, ilgili ölçütte daha iyi sonucu gösterir. Test kümesi: eğitimde kullanılmayan aboneler.")
    selected = st.selectbox("Karışıklık matrisini göster", list(models), key="matrix_model")
    matrix = results[selected]["matrix"]
    fig, ax = plt.subplots(figsize=(5.3, 3.8))
    ax.imshow(matrix, cmap="GnBu")
    ax.set_xticks([0, 1], ["Tahmin: kaldı", "Tahmin: ayrıldı"])
    ax.set_yticks([0, 1], ["Gerçek: kaldı", "Gerçek: ayrıldı"])
    ax.set_title(selected)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{matrix[i, j]:,}".replace(",", "."),
                    ha="center", va="center", color="#17313a", fontsize=12, fontweight="bold")
    ax.set_xlabel("Model tahmini")
    ax.set_ylabel("Gerçek sınıf")
    fig.tight_layout()
    st.pyplot(fig, clear_figure=True)
    st.markdown("**Matristeki sayıları nasıl okuyabilirsiniz?**")
    st.markdown(
        "- **Gerçek kaldı, tahmin kaldı:** doğru karar.\n"
        "- **Gerçek kaldı, tahmin ayrıldı:** gereksiz risk uyarısı; elde tutma teklifi boşa gidebilir.\n"
        "- **Gerçek ayrıldı, tahmin kaldı:** kaçırılan müşteri.\n"
        "- **Gerçek ayrıldı, tahmin ayrıldı:** doğru yakalanan müşteri."
    )
    recall_winner = max(results, key=lambda model: results[model]["Recall"])
    precision_winner = max(results, key=lambda model: results[model]["Precision"])
    st.info(
        f"Bu testte ayrılan müşterileri yakalama oranı en yüksek model: **{recall_winner}** "
        f"({format_percent(results[recall_winner]['Recall'])}). Gereksiz risk uyarılarını azaltma "
        f"açısından isabeti en yüksek model: **{precision_winner}** "
        f"({format_percent(results[precision_winner]['Precision'])}). Önceliğinize göre seçim yapın."
    )

st.divider()
st.caption(
    "Veri: Cell2Cell (ABD kablosuz operatörü), Duke/Teradata churn modelleme turnuvası için yayımlanmış kayıtlar. "
    "Açık veri aynası ve modelleme ayrıntıları README’de. Eğitim demosudur; güncel operatör performansı garantisi vermez."
)
