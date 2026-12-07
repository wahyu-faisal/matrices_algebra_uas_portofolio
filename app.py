import numpy as np
import streamlit as st

st.set_page_config(
    page_title="Analisis Arus Rangkaian Listrik",
    page_icon="⚡",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------
A = np.array(
    [
        [2.0, -1.0, 0.0, 1.0],
        [-1.0, 3.0, -1.0, 1.0],
        [0.0, -1.0, 2.0, 1.0],
        [1.0, 1.0, 1.0, 3.0],
    ],
    dtype=float,
)
TOL = 1e-10
N_VEC = np.array([1.0, 1.0, 1.0, -1.0])  # basis ruang null (hasil analisis tangan)


def fmt(M, nd=6):
    """Bulatkan dan hilangkan -0.0 agar tampilan rapi."""
    R = np.round(np.asarray(M, dtype=float), nd)
    return R + 0.0


def vec_str(v, nd=4):
    return "[" + ", ".join(f"{x:g}" for x in fmt(v, nd)) + "]ᵀ"


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("⚡ Dashboard SPL — Arus pada Rangkaian Listrik")
st.caption("Portofolio Aljabar Matriks | Study kasus 3 | Model 4-Loop (3 Mesh Dalam + 1 Loop Luar)")
st.markdown(
    "Dashboard ini menyelesaikan sistem **Ax = b**. Matriks A menyatakan matriks hambatan "
    "loop (Ω), vektor b menyatakan tegangan sumber (V), dan vektor x menyatakan arus loop (A)."
)

left, right = st.columns([1, 1])
with left:
    st.subheader("Matriks koefisien A")
    st.dataframe(A, hide_index=True, use_container_width=True)
    st.caption("Urutan variabel: I₁, I₂, I₃ (mesh dalam), I₄ (loop keliling luar). Satuan: Ω.")

with right:
    st.subheader("Vektor tegangan b")
    c1, c2 = st.columns(2)
    with c1:
        b1 = st.number_input("b₁ (V)", value=10.0, step=1.0, format="%.2f")
        b2 = st.number_input("b₂ (V)", value=4.0, step=1.0, format="%.2f")
    with c2:
        b3 = st.number_input("b₃ (V)", value=6.0, step=1.0, format="%.2f")
        b4 = st.number_input("b₄ (V)", value=20.0, step=1.0, format="%.2f")
    st.caption("Syarat konsistensi KVL: b₁ + b₂ + b₃ = b₄. Ubah nilai pada vektor tegangan untuk menguji konsistensi SPL.")

b = np.array([b1, b2, b3, b4], dtype=float)
augmented = np.column_stack((A, b))
rank_a = int(np.linalg.matrix_rank(A))
rank_aug = int(np.linalg.matrix_rank(augmented))
nullity = A.shape[1] - rank_a
consistent = rank_a == rank_aug
x_min = np.linalg.pinv(A) @ b
residual = b - A @ x_min
residual_norm = float(np.linalg.norm(residual))

# ---------------------------------------------------------------------------
# Ringkasan hasil (data input pengguna)
# ---------------------------------------------------------------------------
st.divider()
st.subheader("Hasil analisis")
m1, m2, m3, m4 = st.columns(4)
m1.metric("rank(A)", str(rank_a))
m2.metric("nullity(A)", str(nullity))
m3.metric("rank([A | b])", str(rank_aug))
m4.metric("Norma residual", f"{residual_norm:.6f} V")

if consistent:
    st.success(f"SPL konsisten: rank(A) = rank([A | b]) = {rank_a}.")
else:
    st.warning(
        f"SPL tidak konsisten: rank(A) = {rank_a} ≠ rank([A | b]) = {rank_aug}. "
        "Solusi yang ditampilkan adalah solusi kuadrat terkecil."
    )

st.markdown("**Solusi norma minimum / kuadrat terkecil**")
result = fmt(x_min, 8)
st.table(
    {
        "Variabel arus": ["I₁", "I₂", "I₃", "I₄"],
        "Nilai (ampere)": [f"{v:.8f}" for v in result],
    }
)

st.divider()
st.header("Pengerjaan per tugas")

tabs = st.tabs(
    [
        "1. Kolom & rank",
        "2. Konsistensi & solusi umum",
        "3. Norma minimum",
        "4. Data tidak konsisten",
        "5. Eigen & diagonalisasi",
        "6. Transformasi linear",
        "7. SVD",
    ]
)

# ---------------------------------------------------------------------------
# Tugas 1
# ---------------------------------------------------------------------------
with tabs[0]:
    st.subheader("Tugas 1 — Kebergantungan linear kolom A")
    cols = [A[:, j] for j in range(4)]
    st.markdown("Kolom-kolom A:")
    st.table(
        {
            "Kolom": ["c₁", "c₂", "c₃", "c₄"],
            "Vektor": [vec_str(c, 4) for c in cols],
        }
    )

    rel = A @ N_VEC
    st.markdown(
        "**Relasi kolom:** karena c₁ + c₂ + c₃ = (1, 1, 1, 3)ᵀ = c₄, maka"
    )
    st.latex(r"c_1 + c_2 + c_3 - c_4 = 0")
    st.write("Pemeriksaan A·[1, 1, 1, −1]ᵀ =", fmt(rel, 10))
    st.info("Kolom A **bergantung linear** (ada kombinasi tak trivial yang menghasilkan vektor nol).")

    A123 = A[:, :3]
    rank_123 = int(np.linalg.matrix_rank(A123))
    st.markdown(
        f"**Rank(A) = {rank_a}.** Kolom c₁, c₂, c₃ bebas linear (rank [c₁ c₂ c₃] = {rank_123}), "
        "sehingga:"
    )
    st.markdown(
        f"- Basis ruang kolom Col(A) = {{c₁, c₂, c₃}}\n"
        f"- Dimensi ruang kolom = rank(A) = **{rank_a}**\n"
        f"- Dimensi ruang null = 4 − {rank_a} = **{nullity}**"
    )

# ---------------------------------------------------------------------------
# Tugas 2
# ---------------------------------------------------------------------------
with tabs[1]:
    st.subheader("Tugas 2 — Syarat konsistensi, ruang null, dan solusi umum")
    st.markdown(
        "A simetris, sehingga vektor y dengan yᵀA = 0 sama dengan basis ruang null: "
        "**y = [1, 1, 1, −1]ᵀ**. SPL Ax = b konsisten bila yᵀb = 0:"
    )
    st.latex(r"b_1 + b_2 + b_3 - b_4 = 0 \;\Longleftrightarrow\; b_1 + b_2 + b_3 = b_4")
    st.write("Pemeriksaan yᵀA =", fmt(N_VEC @ A, 10))
    st.write(f"Untuk b saat ini: yᵀb = {float(N_VEC @ b):g} V")

    st.markdown("**Basis ruang null Null(A):**")
    st.latex(r"\mathrm{Null}(A)=\mathrm{span}\left\{\begin{bmatrix}1\\1\\1\\-1\end{bmatrix}\right\}")
    st.markdown("**Tafsiran fisik:**")
    st.markdown(
        "- Menambah arus +t pada ketiga mesh dalam (I₁, I₂, I₃) dan −t pada loop luar (I₄) tidak mengubah "
        "tegangan di setiap loop, karena kontribusinya saling meniadakan pada seluruh resistor.\n"
        "- Parameter t bebas, yaitu **t ∈ ℝ** (semua bilangan real diterima secara matematis). "
    )

    if consistent:
        x_str = ", ".join(f"{v:g}" for v in fmt(x_min, 4))
        st.markdown("**Solusi umum (data saat ini konsisten):**")
        st.latex(
            r"x = x_p + t\begin{bmatrix}1\\1\\1\\-1\end{bmatrix},\quad t\in\mathbb{R}"
        )
        st.markdown(f"dengan solusi partikular norma minimum **x_p = [{x_str}]ᵀ** ampere.")
    else:
        st.warning(
            "Data saat ini tidak konsisten (b₁ + b₂ + b₃ ≠ b₄), sehingga tidak ada solusi umum. "
        )

# ---------------------------------------------------------------------------
# Tugas 3
# ---------------------------------------------------------------------------
with tabs[2]:
    st.subheader("Tugas 3 — Vektor tegak lurus tiap baris A dan solusi norma minimum")
    st.markdown(
        "Vektor yang tegak lurus terhadap setiap baris A adalah vektor di ruang null: "
        "**n = [1, 1, 1, −1]ᵀ**. Bukti: hasil kali dalam n dengan tiap baris sama dengan nol."
    )
    dots = A @ N_VEC
    st.table(
        {
            "Baris": [f"baris {i+1}" for i in range(4)],
            "Vektor baris": [vec_str(A[i], 2) for i in range(4)],
            "baris · n": [f"{d:g}" for d in fmt(dots, 10)],
        }
    )
    st.markdown(
        "Solusi dengan norma minimum adalah solusi yang terletak di ruang baris A, yaitu tegak lurus terhadap n. "
        "Solusi ini diperoleh dari pseudoinvers: x⁺ = A⁺b."
    )
    st.write("x⁺ =", fmt(x_min, 8))
    st.write("x⁺ · n =", float(np.round(x_min @ N_VEC, 10)), "(harus 0, artinya x⁺ ⟂ n)")
    st.write("‖x⁺‖₂ =", float(np.round(np.linalg.norm(x_min), 8)))
    if consistent:
        st.caption(
            "Solusi lain berbentuk x⁺ + t·n. Karena x⁺ ⟂ n, ‖x⁺ + t·n‖² = ‖x⁺‖² + 4t² "
            "sehingga normanya minimum saat t = 0."
        )

# ---------------------------------------------------------------------------
# Tugas 4
# ---------------------------------------------------------------------------
with tabs[3]:
    st.subheader("Tugas 4 — Satu data diubah menjadi tidak konsisten")
    st.markdown(
        "Contoh tetap: b₄ diubah dari 20 V menjadi **25 V** (b₁ + b₂ + b₃ = 20 ≠ 25)."
    )
    b_bad = np.array([10.0, 4.0, 6.0, 25.0])
    aug_bad = np.column_stack((A, b_bad))
    r_a = int(np.linalg.matrix_rank(A))
    r_aug = int(np.linalg.matrix_rank(aug_bad))
    x_ls = np.linalg.pinv(A) @ b_bad
    r_bad = b_bad - A @ x_ls
    st.write(f"rank(A) = {r_a}, rank([A | b]) = {r_aug} → **tidak konsisten**")
    st.write("Solusi kuadrat terkecil norma minimum x̂ =", fmt(x_ls, 8))
    st.write("Residual r = b − Ax̂ =", fmt(r_bad, 8))
    st.write(f"‖r‖₂ = {np.linalg.norm(r_bad):.8f} V")
    st.write("Pemeriksaan Aᵀr =", fmt(A.T @ r_bad, 10), "(≈ 0 → r ⟂ Col(A))")
    st.caption(
        "Residual sejajar dengan [1, 1, 1, −1]ᵀ, yaitu komponen b yang berada di luar ruang kolom A "
        "dan tidak dapat dipenuhi oleh arus loop mana pun."
    )
    st.caption(
        "Gunakan input b₁…b₄ di bagian atas untuk menampilkan residual pada data tersebut."
    )

# ---------------------------------------------------------------------------
# Tugas 5
# ---------------------------------------------------------------------------
with tabs[4]:
    st.subheader("Tugas 5 — Nilai eigen, vektor eigen, dan diagonalisasi")
    w, P = np.linalg.eigh(A)  # A simetris → eigh, P ortogonal
    D = np.diag(w)
    st.markdown("Karena A simetris, A dapat didiagonalisasi secara ortogonal: **A = P D Pᵀ**.")
    st.table(
        {
            "Nilai eigen": [f"λ{i+1}" for i in range(4)],
            "Nilai": [f"{v:.8f}" for v in fmt(w, 8)],
        }
    )
    st.markdown("**Vektor eigen (kolom P, ternormalisasi):**")
    st.write(fmt(P, 6))
    st.markdown("**Matriks diagonal D:**")
    st.write(fmt(D, 6))
    st.write("Galat ‖A − PDPᵀ‖ =", f"{np.linalg.norm(A - P @ D @ P.T):.2e}")
    st.write("Galat ‖PᵀP − I‖ =", f"{np.linalg.norm(P.T @ P - np.eye(4)):.2e}")
    st.write("Galat ‖AP − PD‖ =", f"{np.linalg.norm(A @ P - P @ D):.2e}")
    st.caption(
        "Satu nilai eigen bernilai 0 dan vektor eigennya searah dengan [1, 1, 1, −1]ᵀ. "
        "Ini konsisten dengan ruang null A."
    )
    st.write("Jumlah nilai eigen =", float(np.round(w.sum(), 8)), "| trace(A) =", float(np.trace(A)))
    st.write("Hasil kali nilai eigen =", float(np.round(np.prod(w), 8)), "| det(A) =", float(np.round(np.linalg.det(A), 8)))

# ---------------------------------------------------------------------------
# Tugas 6
# ---------------------------------------------------------------------------
with tabs[5]:
    st.subheader("Tugas 6 — Transformasi linear T(x) = Ax")
    U_, S_, Vt_ = np.linalg.svd(A)
    r = int(np.sum(S_ > TOL))
    st.markdown("Pemetaan **T: ℝ⁴ → ℝ⁴, T(x) = Ax**.")
    st.markdown("**Kernel (ruang null):**")
    st.latex(r"\ker(T)=\mathrm{span}\left\{\begin{bmatrix}1\\1\\1\\-1\end{bmatrix}\right\},\quad \dim\ker(T)=1")
    st.write("Pemeriksaan T(n) = A·n =", fmt(A @ N_VEC, 10))
    st.markdown("**Range (ruang kolom):** basis {c₁, c₂, c₃}, dimensi = rank = " + str(r))
    st.write("Basis ortonormal range (kolom U dengan σ > 0):", fmt(U_[:, :r], 6))
    st.markdown(
        "Range adalah bidang-3D dalam ℝ⁴ yang tegak lurus terhadap [1, 1, 1, −1]ᵀ, "
        "yaitu semua b yang memenuhi b₁ + b₂ + b₃ = b₄."
    )
    st.markdown("**Teorema rank–nullity:**")
    st.latex(rf"\mathrm{{rank}}(A)+\mathrm{{nullity}}(A) = {r} + {A.shape[1]-r} = {A.shape[1]}")
    st.success(f"Terpenuhi: {r} + {A.shape[1]-r} = 4 = jumlah kolom A.")
    st.caption("Karena kernel tidak trivial, T tidak injektif; karena rank < 4, T tidak surjektif.")

# ---------------------------------------------------------------------------
# Tugas 7 (hanya SVD)
# ---------------------------------------------------------------------------
with tabs[6]:
    st.subheader("Tugas 7 — Dekomposisi Nilai Singular (SVD)")
    U, S, Vt = np.linalg.svd(A)  # A = U Σ Vᵀ
    Sigma = np.diag(S)
    rank_svd = int(np.sum(S > TOL))

    cc1, cc2 = st.columns(2)
    with cc1:
        st.markdown("**Nilai singular σ (urut menurun)**")
        st.table(
            {
                "σᵢ": [f"σ{i+1}" for i in range(len(S))],
                "Nilai": [f"{s:.8f}" for s in S],
            }
        )
    with cc2:
        st.metric("Rank dari SVD (σ > 1e-10)", str(rank_svd))
        st.metric("Nilai singular terkecil", f"{S[-1]:.2e}")
        st.metric("Nullity = 4 − rank", str(A.shape[1] - rank_svd))

    with st.expander("Lihat matriks U, Σ, dan Vᵀ"):
        st.write("U:", fmt(U, 6))
        st.write("Σ:", fmt(Sigma, 6))
        st.write("Vᵀ:", fmt(Vt, 6))

    err = np.linalg.norm(A - U @ Sigma @ Vt)
    st.write(f"Galat rekonstruksi ‖A − UΣVᵀ‖ = {err:.2e}")

    null_vec = Vt[-1]
    st.write("Vektor singular kanan untuk σ ≈ 0 (basis ruang null):", fmt(null_vec, 6))
    st.write("Pemeriksaan A·v =", fmt(A @ null_vec, 10))
    st.caption(
        "Satu nilai singular bernilai nol (≈ 1e-16 karena pembulatan) menunjukkan A singular dengan rank 3. "
        "Vektor singular kanan yang bersesuaian searah dengan [1, 1, 1, −1]ᵀ."
    )

# ---------------------------------------------------------------------------
# Nama
# ---------------------------------------------------------------------------
st.divider()
st.text("""
Arkan Kautsar F.
M. Haikal Purnama P.
Muhammad W. Faisal
""")