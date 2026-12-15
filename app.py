import os

import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Dashboard SPL Arus Rangkaian Listrik", page_icon="⚡", layout="wide")

# biar tampilannya ga polos
st.markdown("""
<style>
.stApp {background-color: #F4EFE3;}
[data-testid="stSidebar"] {background-color: #FFD23F; border-right: 3px solid black;}
h1, h2, h3 {font-style: italic; font-weight: 900 !important;}
[data-testid="stMetric"] {background-color: white; border: 3px solid black; border-radius: 10px; padding: 12px; box-shadow: 4px 4px 0px black;}
[data-testid="stTab"] {border: 2px solid black; border-radius: 8px; padding: 6px 12px !important; margin-right: 6px; background-color: white;}
[data-testid="stTab"][aria-selected="true"] {background-color: black;}
[data-testid="stTab"][aria-selected="true"] p {color: #FFD23F;}
</style>
""", unsafe_allow_html=True)

A = np.array([
    [2, -1, 0, 1],
    [-1, 3, -1, 1],
    [0, -1, 2, 1],
    [1, 1, 1, 3]
], dtype=float)

n = np.array([1, 1, 1, -1])  # vektor ruang null

# input b di sidebar
st.sidebar.header("Vektor tegangan b")
b1 = st.sidebar.number_input("b1 (V)", value=10.0, step=1.0)
b2 = st.sidebar.number_input("b2 (V)", value=4.0, step=1.0)
b3 = st.sidebar.number_input("b3 (V)", value=6.0, step=1.0)
b4 = st.sidebar.number_input("b4 (V)", value=20.0, step=1.0)
st.sidebar.write("Syarat konsisten: **b1 + b2 + b3 = b4**")
st.sidebar.write("Coba ganti b4 = 25 biar tidak konsisten")

b = np.array([b1, b2, b3, b4])

# hitung
Ab = np.column_stack((A, b))
rank_A = int(np.linalg.matrix_rank(A))
rank_Ab = int(np.linalg.matrix_rank(Ab))
nullity = 4 - rank_A
konsisten = rank_A == rank_Ab

A_pinv = np.linalg.pinv(A)
x = A_pinv @ b
r = b - A @ x
norm_r = np.linalg.norm(r)

st.title("Dashboard SPL Arus Rangkaian Listrik")
st.write("Studi kasus 3: arus pada rangkaian listrik (3 mesh dalam + 1 loop luar)")

st.subheader("Studi kasus")
folder = os.path.dirname(os.path.abspath(__file__))
st.image(os.path.join(folder, "rangkaian.png"), caption="Rangkaian listrik dan model SPL Ax = b")
st.write("Semua resistor 1 Ω (R1, R2, R3, R12, R23). Sumber tegangan V1 = 10 V, V2 = 4 V, V3 = 6 V.")
st.write("Loop luar I4 lewat R1, R2, R3 dan ketiga sumber, jadi b4 = 10 + 4 + 6 = 20 V.")

st.subheader("Hasil arus")
c1, c2, c3, c4 = st.columns(4)
c1.metric("I1 (A)", round(x[0], 3))
c2.metric("I2 (A)", round(x[1], 3))
c3.metric("I3 (A)", round(x[2], 3))
c4.metric("I4 (A)", round(x[3], 3))

c1, c2, c3, c4 = st.columns(4)
c1.metric("rank(A)", rank_A)
c2.metric("nullity(A)", nullity)
c3.metric("rank([A|b])", rank_Ab)
c4.metric("norma residual", round(norm_r, 4))

kiri, kanan = st.columns(2)
with kiri:
    st.subheader("Matriks [A | b]")
    df = pd.DataFrame(Ab, columns=["I1", "I2", "I3", "I4", "b"], index=["baris 1", "baris 2", "baris 3", "baris 4"])
    st.dataframe(df)

with kanan:
    st.subheader("Status")
    if konsisten:
        st.success(f"SPL konsisten. rank(A) = rank([A|b]) = {rank_A}, jadi solusinya tak hingga banyak")
    else:
        st.error(f"SPL tidak konsisten. rank(A) = {rank_A}, rank([A|b]) = {rank_Ab}. Pakai solusi kuadrat terkecil")
    st.write("b1 + b2 + b3 =", b1 + b2 + b3)
    st.write("b4 =", b4)
    st.write("||x|| =", round(np.linalg.norm(x), 4))

st.header("Pengerjaan Tugas")

tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs(["Tugas 1", "Tugas 2", "Tugas 3", "Tugas 4", "Tugas 5", "Tugas 6", "Tugas 7"])

# tugas 1
with tab1:
    st.subheader("Kebergantungan linear kolom A")
    st.write("c1 =", A[:, 0])
    st.write("c2 =", A[:, 1])
    st.write("c3 =", A[:, 2])
    st.write("c4 =", A[:, 3])
    st.write("c1 + c2 + c3 =", A[:, 0] + A[:, 1] + A[:, 2], "sama dengan c4")
    st.latex(r"c_1 + c_2 + c_3 - c_4 = 0")
    st.write("Cek A * [1, 1, 1, -1] =", A @ n)
    st.write("Jadi kolom A bergantung linear.")
    st.write("rank(A) =", rank_A)
    st.write("Basis ruang kolom = {c1, c2, c3}, dimensi =", rank_A)
    st.write("Dimensi ruang null =", nullity)

# tugas 2
with tab2:
    st.subheader("Syarat konsistensi, ruang null, solusi umum")
    st.write("Karena A simetris, y = [1, 1, 1, -1] dan yT A = 0. Jadi SPL konsisten kalau yT b = 0")
    st.latex(r"b_1 + b_2 + b_3 - b_4 = 0")
    st.write("yT A =", n @ A)
    st.write("yT b =", n @ b)
    st.write("Basis ruang null:")
    st.latex(r"Null(A) = span\{[1, 1, 1, -1]^T\}")
    st.write("Arti fisiknya: kalau I1, I2, I3 ditambah t dan I4 dikurangi t, tegangannya tetap sama. t bisa bilangan real berapa saja.")
    if konsisten:
        st.write("Solusi umum:")
        st.latex(r"x = x_p + t[1, 1, 1, -1]^T")
        st.write("dengan xp =", np.round(x, 4))
    else:
        st.warning("Data sekarang tidak konsisten jadi tidak ada solusi umum")

# tugas 3
with tab3:
    st.subheader("Vektor tegak lurus baris A dan solusi norma minimum")
    st.write("n = [1, 1, 1, -1] tegak lurus semua baris A:")
    for i in range(4):
        st.write("baris", i + 1, "=", A[i], "-> baris . n =", A[i] @ n)
    st.write("Solusi norma minimum pakai pseudoinvers x = A+ b")
    st.write("x =", np.round(x, 4))
    st.write("x . n =", round(x @ n, 6))
    st.write("||x|| =", round(np.linalg.norm(x), 4))

# tugas 4
with tab4:
    st.subheader("Data dibuat tidak konsisten")
    st.write("b4 diganti dari 20 jadi 25")
    b_baru = np.array([10, 4, 6, 25])
    rank_baru = np.linalg.matrix_rank(np.column_stack((A, b_baru)))
    x_ls = A_pinv @ b_baru
    r_ls = b_baru - A @ x_ls
    st.write("rank(A) =", rank_A, ", rank([A|b]) =", rank_baru, "-> tidak konsisten")
    st.write("Solusi kuadrat terkecil x =", np.round(x_ls, 4))
    st.write("Residual r = b - Ax =", np.round(r_ls, 4))
    st.write("||r|| =", round(np.linalg.norm(r_ls), 4))
    st.write("AT r =", np.round(A.T @ r_ls, 6))

# tugas 5
with tab5:
    st.subheader("Nilai eigen, vektor eigen, diagonalisasi")
    nilai_eigen, P = np.linalg.eigh(A)
    D = np.diag(nilai_eigen)
    st.write("Nilai eigen:", np.round(nilai_eigen, 4))
    st.write("P (vektor eigen):")
    st.dataframe(pd.DataFrame(np.round(P, 4)))
    st.write("D:")
    st.dataframe(pd.DataFrame(np.round(D, 4)))
    st.write("Cek A = P D PT, selisihnya =", np.linalg.norm(A - P @ D @ P.T))
    st.write("Jumlah nilai eigen =", round(sum(nilai_eigen), 4), ", trace(A) =", np.trace(A))
    st.write("Hasil kali nilai eigen =", round(np.prod(nilai_eigen), 4), ", det(A) =", round(np.linalg.det(A), 4))

# tugas 6
with tab6:
    st.subheader("Transformasi linear T(x) = Ax")
    st.write("Kernel = span{[1, 1, 1, -1]}, dimensi 1")
    st.write("T(n) =", A @ n)
    st.write("Range = ruang kolom A, basis {c1, c2, c3}, dimensi", rank_A)
    st.latex(r"rank(A) + nullity(A) = 3 + 1 = 4")
    st.write("Kernel tidak nol jadi T tidak injektif, rank < 4 jadi T tidak surjektif")

# tugas 7
with tab7:
    st.subheader("SVD")
    U, S, Vt = np.linalg.svd(A)
    st.write("Nilai singular:", np.round(S, 4))
    st.write("rank dari SVD =", np.sum(S > 1e-10))
    st.write("U:")
    st.dataframe(pd.DataFrame(np.round(U, 4)))
    st.write("Vt:")
    st.dataframe(pd.DataFrame(np.round(Vt, 4)))
    st.write("Cek A = U S Vt, selisihnya =", np.linalg.norm(A - U @ np.diag(S) @ Vt))
    st.write("Vektor untuk sigma = 0:", np.round(Vt[-1], 4))

st.divider()
st.write("Disusun oleh: Arkan Kautsar F., M. Haikal Purnama P., Muhammad W. Faisal")
