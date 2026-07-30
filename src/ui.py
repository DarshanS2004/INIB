from __future__ import annotations

import streamlit as st


def inject_luxury_css() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;700&family=Cormorant+Garamond:wght@500;600;700&display=swap');

        :root {
            --ink: #102a43;
            --teal: #0f766e;
            --teal-soft: #dff7f4;
            --gold: #b88917;
            --cream: #f5efe4;
            --sand: #fffaf0;
            --shadow: 0 22px 60px rgba(16, 42, 67, 0.12);
            --border: rgba(15, 118, 110, 0.16);
        }

        html, body, [class*="css"]  {
            font-family: "Space Grotesk", "Segoe UI", sans-serif;
            color: var(--ink);
        }

        [data-testid="stAppViewContainer"] {
            background:
                radial-gradient(circle at 8% 12%, rgba(15, 118, 110, 0.18), transparent 25%),
                radial-gradient(circle at 90% 10%, rgba(184, 137, 23, 0.18), transparent 20%),
                linear-gradient(180deg, #fbf7ef 0%, #f4efe4 36%, #eef6f5 100%);
        }

        [data-testid="stHeader"] {
            background: rgba(255, 250, 240, 0.55);
            backdrop-filter: blur(12px);
        }

        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, rgba(255,250,240,0.96), rgba(240,247,245,0.9));
            border-right: 1px solid rgba(16, 42, 67, 0.08);
        }

        .hero-shell {
            position: relative;
            overflow: hidden;
            border-radius: 30px;
            padding: 2.4rem 2.4rem 2rem;
            background:
                linear-gradient(125deg, rgba(7, 89, 83, 0.98), rgba(16, 42, 67, 0.96)),
                linear-gradient(45deg, rgba(184, 137, 23, 0.18), transparent);
            box-shadow: 0 30px 80px rgba(16, 42, 67, 0.24);
            color: #fdf9f0;
            margin-bottom: 1.25rem;
        }

        .hero-shell::after {
            content: "";
            position: absolute;
            inset: auto -10% -30% auto;
            width: 260px;
            height: 260px;
            border-radius: 50%;
            background: radial-gradient(circle, rgba(255,255,255,0.2), transparent 68%);
            animation: floatAura 7s ease-in-out infinite;
        }

        @keyframes floatAura {
            0% { transform: translateY(0px); }
            50% { transform: translateY(-18px); }
            100% { transform: translateY(0px); }
        }

        .hero-kicker {
            display: inline-flex;
            gap: 0.45rem;
            align-items: center;
            padding: 0.5rem 0.9rem;
            border-radius: 999px;
            background: rgba(255,255,255,0.1);
            border: 1px solid rgba(255,255,255,0.12);
            font-size: 0.82rem;
            letter-spacing: 0.08em;
            text-transform: uppercase;
        }

        .hero-title {
            font-family: "Cormorant Garamond", serif;
            font-size: clamp(2.8rem, 5vw, 4.6rem);
            line-height: 0.94;
            margin: 1rem 0 0.8rem;
            letter-spacing: -0.02em;
        }

        .hero-copy {
            max-width: 760px;
            font-size: 1.06rem;
            color: rgba(253, 249, 240, 0.86);
        }

        .glass-card {
            background: rgba(255, 250, 240, 0.84);
            border: 1px solid rgba(16, 42, 67, 0.08);
            border-radius: 24px;
            box-shadow: var(--shadow);
            padding: 1.1rem 1rem;
            backdrop-filter: blur(8px);
            height: 100%;
        }

        .metric-card {
            background: linear-gradient(180deg, rgba(255,255,255,0.82), rgba(255,250,240,0.92));
            border: 1px solid var(--border);
            border-radius: 22px;
            padding: 1rem 1rem 0.95rem;
            box-shadow: var(--shadow);
        }

        .metric-label {
            font-size: 0.76rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: rgba(16, 42, 67, 0.64);
        }

        .metric-value {
            font-size: 2rem;
            font-weight: 700;
            margin-top: 0.3rem;
            color: var(--ink);
        }

        .metric-note {
            color: rgba(16, 42, 67, 0.68);
            font-size: 0.9rem;
            margin-top: 0.2rem;
        }

        .section-title {
            font-family: "Cormorant Garamond", serif;
            font-size: 2rem;
            margin-bottom: 0.35rem;
        }

        .section-copy {
            color: rgba(16, 42, 67, 0.74);
            margin-bottom: 1rem;
        }

        .feature-tile {
            border-radius: 22px;
            padding: 1rem;
            background: linear-gradient(160deg, rgba(15,118,110,0.07), rgba(184,137,23,0.08));
            border: 1px solid rgba(16,42,67,0.08);
        }

        .feature-title {
            font-weight: 700;
            margin-bottom: 0.4rem;
        }

        .caption-chip {
            display: inline-block;
            font-size: 0.76rem;
            padding: 0.35rem 0.7rem;
            border-radius: 999px;
            background: rgba(15, 118, 110, 0.09);
            color: var(--teal);
            margin-bottom: 0.8rem;
        }

        .stTabs [data-baseweb="tab-list"] {
            gap: 0.5rem;
        }

        .stTabs [data-baseweb="tab"] {
            border-radius: 999px;
            padding: 0.55rem 1rem;
            background: rgba(255, 250, 240, 0.72);
            border: 1px solid rgba(16, 42, 67, 0.08);
        }

        .stTabs [aria-selected="true"] {
            background: linear-gradient(135deg, rgba(15,118,110,0.16), rgba(184,137,23,0.18)) !important;
            color: var(--ink) !important;
        }

        .stButton>button {
            border-radius: 999px;
            border: 0;
            padding: 0.75rem 1.2rem;
            background: linear-gradient(135deg, #0f766e, #0b5f7b);
            color: #fffaf0;
            font-weight: 700;
            box-shadow: 0 16px 34px rgba(15, 118, 110, 0.22);
        }

        .stButton>button:hover {
            transform: translateY(-1px);
        }

        .digit-preview {
            border-radius: 22px;
            background: linear-gradient(180deg, rgba(16,42,67,0.92), rgba(7,89,83,0.96));
            padding: 1rem;
            text-align: center;
            color: #fffaf0;
        }

        .digit-number {
            font-size: 4rem;
            line-height: 1;
            font-weight: 700;
            margin: 0.2rem 0;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_hero() -> None:
    st.markdown(
        """
        <section class="hero-shell">
            <div class="hero-kicker">Luxury ML Interface • CNN Pipeline • Internship Showcase</div>
            <div class="hero-title">Handwritten Digit Recognition</div>
            <p class="hero-copy">
                A premium computer vision workspace that trains a convolutional neural network,
                evaluates recognition quality, and predicts fresh handwritten digits through an elegant,
                presentation-ready interface.
            </p>
        </section>
        """,
        unsafe_allow_html=True,
    )


def section_heading(title: str, copy: str) -> None:
    st.markdown(
        f"""
        <div class="section-title">{title}</div>
        <div class="section-copy">{copy}</div>
        """,
        unsafe_allow_html=True,
    )


def metric_card(label: str, value: str, note: str) -> None:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def feature_tile(title: str, body: str) -> None:
    st.markdown(
        f"""
        <div class="feature-tile">
            <div class="feature-title">{title}</div>
            <div>{body}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

