import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Students' Dropout and Academic Success",
    layout="wide",
)

st.title("Students' Dropout and Academic Success")


@st.cache_data
def load_data() -> pd.DataFrame:
    return pd.read_csv("data.csv", sep=";")


df = load_data()

st.subheader("Veri Seti Boyutu")
col1, col2 = st.columns(2)
col1.metric("Satır Sayısı", df.shape[0])
col2.metric("Sütun Sayısı", df.shape[1])
st.write(f"`df.shape`: **{df.shape}**")

st.subheader("İlk 10 Satır")
st.dataframe(df.head(10))

st.subheader("'Target' Sütunu Sınıf Dağılımı")
target_counts = df["Target"].value_counts()
target_df = pd.DataFrame(
    {
        "Adet": target_counts,
        "Oran (%)": (target_counts / len(df) * 100).round(2),
    }
)

dist_col1, dist_col2 = st.columns(2)
with dist_col1:
    st.dataframe(target_df)
with dist_col2:
    st.bar_chart(target_counts)
