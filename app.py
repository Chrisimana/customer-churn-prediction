import json

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import xgboost as xgb

from features import INTERNET_DEPENDENT, add_features, instance_labels

st.set_page_config(page_title='Customer Churn Predictor', page_icon='📉', layout='wide')

# artefak
@st.cache_resource
def load_artifacts():
    model = joblib.load('models/churn_pipeline.joblib')
    with open('models/meta.json', encoding='utf-8') as f:
        meta = json.load(f)
    return model, meta


model, meta = load_artifacts()
schema = meta['schema']
threshold = meta['threshold']

GROUPS = {
    'Profil pelanggan': ['gender', 'SeniorCitizen', 'Partner', 'Dependents'],
    'Layanan': ['PhoneService', 'MultipleLines', 'InternetService', 'OnlineSecurity', 'OnlineBackup',
                'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies'],
    'Kontrak dan tagihan': ['tenure', 'Contract', 'PaperlessBilling', 'PaymentMethod', 'MonthlyCharges'],
}
LABELS = {'tenure': 'Lama berlangganan (bulan)', 'MonthlyCharges': 'Tagihan bulanan',
          'SeniorCitizen': 'Pelanggan lansia (SeniorCitizen)'}

PRESETS = {
    'Contoh: berisiko tinggi': dict(tenure=2, MonthlyCharges=85.0, Contract='Month-to-month',
                                    InternetService='Fiber optic', OnlineSecurity='No', TechSupport='No',
                                    PaymentMethod='Electronic check', PaperlessBilling='Yes',
                                    Partner='No', Dependents='No', SeniorCitizen='Ya'),
    'Contoh: berisiko rendah': dict(tenure=60, MonthlyCharges=60.0, Contract='Two year',
                                    InternetService='DSL', OnlineSecurity='Yes', TechSupport='Yes',
                                    PaymentMethod='Bank transfer (automatic)', PaperlessBilling='No',
                                    Partner='Yes', Dependents='Yes', SeniorCitizen='Tidak'),
}


def apply_preset(name):
    for key, value in PRESETS[name].items():
        st.session_state[key] = value


# sidebar
with st.sidebar:
    st.header('Tentang model')
    st.write(meta['model'])
    m = meta['metrics_test']
    st.caption(f"Dievaluasi pada {meta['n_test']:,} pelanggan test yang tidak dipakai saat pelatihan.")
    c1, c2 = st.columns(2)
    c1.metric('ROC-AUC', f"{m['roc_auc']:.3f}")
    c2.metric('PR-AUC', f"{m['pr_auc']:.3f}")
    c1.metric('Recall', f"{m['recall']:.1%}")
    c2.metric('Precision', f"{m['precision']:.1%}")
    st.caption(f'Threshold keputusan: **{threshold:.2f}** (dipilih dari biaya bisnis ilustratif).')
    st.divider()
    st.caption('Data: IBM Telco Customer Churn (dataset sampel). Skor adalah **skor risiko untuk pemeringkatan**, '
               'bukan probabilitas churn yang terkalibrasi.')

# header
st.title('📉 Customer Churn Predictor')
st.write('Isi profil pelanggan telekomunikasi, lalu lihat **skor risiko churn** beserta faktor-faktor yang '
         'mendorongnya. Coba salah satu contoh di bawah untuk melihat hasilnya dengan cepat.')

b1, b2, _ = st.columns([1, 1, 3])
for col, name in zip((b1, b2), PRESETS):
    col.button(name, on_click=apply_preset, args=(name,), use_container_width=True)

# form
inputs = {}
cols = st.columns(len(GROUPS))
for col, (title, names) in zip(cols, GROUPS.items()):
    with col:
        st.subheader(title)
        for name in names:
            spec = schema[name]
            label = LABELS.get(name, name)
            if spec['type'] == 'cat':
                options = spec['options']
                default = options.index(spec['default'])
                inputs[name] = st.selectbox(label, options, index=default, key=name)
            elif name == 'SeniorCitizen':
                choice = st.selectbox(label, ['Tidak', 'Ya'], key=name)
                inputs[name] = 1 if choice == 'Ya' else 0
            elif name == 'tenure':
                inputs[name] = st.slider(label, 0, 72, int(spec['default']), key=name)
            else:
                inputs[name] = st.number_input(label, min_value=spec['min'], max_value=300.0,
                                               value=float(spec['default']), step=1.0, key=name)

# Konsistensi layanan: layanan tambahan hanya ada bila pelanggan punya internet / telepon
if inputs['InternetService'] == 'No':
    for c in INTERNET_DEPENDENT:
        inputs[c] = 'No internet service'
if inputs['PhoneService'] == 'No':
    inputs['MultipleLines'] = 'No phone service'

# prediksi
st.divider()
if st.button('Prediksi risiko churn', type='primary'):
    row = pd.DataFrame([inputs])
    row['TotalCharges'] = row['MonthlyCharges'] * row['tenure']      # aproksimasi tagihan kumulatif
    row = add_features(row)

    prep, clf = model.named_steps['prep'], model.named_steps['model']
    score = float(model.predict_proba(row)[0, 1])

    left, right = st.columns([1, 2])
    with left:
        st.metric('Skor risiko churn', f'{score:.1%}')
        st.progress(min(max(score, 0.0), 1.0))
        if score >= threshold:
            st.error('**Risiko tinggi.** Prioritaskan untuk program retensi.')
        else:
            st.success('**Risiko rendah.** Tidak perlu diprioritaskan.')
        st.caption(f'Threshold keputusan: {threshold:.2f}')

    with right:
        st.subheader('Faktor yang paling memengaruhi skor')
        encoded = prep.transform(row)
        names = prep.get_feature_names_out()
        cat_cols = list(prep.transformers_[1][2])
        contribs = clf.get_booster().predict(xgb.DMatrix(encoded), pred_contribs=True)[0][:-1]
        labels = instance_labels(names, cat_cols, row.iloc[0], encoded[0])
        top = (pd.Series(contribs, index=labels)
               .sort_values(key=np.abs, ascending=False).head(8).sort_values())
        st.bar_chart(top.rename('Pengaruh terhadap skor (log-odds)'), horizontal=True)
        st.caption('Batang ke kanan (positif) menaikkan risiko churn, batang ke kiri menurunkannya. '
                   '`=` berarti kategori berlaku, `≠` berarti tidak berlaku. '
                   'Nilai dihitung langsung dari model (kontribusi SHAP bawaan XGBoost).')
else:
    st.info('Atur data pelanggan di atas, lalu klik **Prediksi risiko churn**.')
