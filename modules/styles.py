"""
Custom green-and-white (Light Mode) and dark-botanical (Dark Mode) agricultural design system for Streamlit.
"""

import streamlit as st

_THEME_HTML_CACHE: dict[bool, str] = {}


def apply_agricultural_theme(dark_mode: bool = False) -> None:
    """Inject refined CSS variables and component styles for AgroVision AI."""
    cached = _THEME_HTML_CACHE.get(dark_mode)
    if cached is not None:
        st.markdown(cached, unsafe_allow_html=True)
        return
    if dark_mode:
        theme_vars = """
            --agro-forest: #86EFAC;
            --agro-heading: #86EFAC;
            --agro-emerald: #34D399;
            --agro-accent: #34D399;
            --agro-leaf: #22C55E;
            --agro-mint: #1F3D2E;
            --agro-mint-soft: #14281E;
            --agro-bg: #0B1410;
            --agro-card: #13201A;
            --agro-surface-alt: #182921;
            --agro-border: #243E31;
            --agro-text: #E6F4EC;
            --agro-muted: #98B8A7;
            --agro-danger: #F87171;
            --agro-danger-bg: #2A1215;
            --agro-warn: #FBBF24;
            --agro-warn-bg: #29200D;
            --agro-shadow: rgba(0, 0, 0, 0.35);
            --agro-sidebar-bg: linear-gradient(180deg, #07120D 0%, #0D1F17 60%, #12291E 100%);
            --agro-hero-bg: linear-gradient(125deg, #0E2B1E 0%, #17432F 58%, #1F573E 100%);
            --agro-pill-healthy-bg: #123524;
            --agro-pill-healthy-fg: #86EFAC;
            --agro-pill-healthy-bd: #22C55E;
            --agro-pill-diseased-bg: #3B1216;
            --agro-pill-diseased-fg: #FCA5A5;
            --agro-pill-diseased-bd: #EF4444;
            --agro-pill-neutral-bg: #102A3B;
            --agro-pill-neutral-fg: #7DD3FC;
            --agro-pill-neutral-bd: #38BDF8;
        """
        dark_widget_overrides = """
        /* Force browser color-scheme and Streamlit root containers to dark */
        :root, html, body, .stApp,
        [data-testid="stAppViewContainer"],
        [data-testid="stAppViewBlockContainer"],
        section[data-testid="stMain"],
        [data-testid="stMain"],
        [data-testid="stMainBlockContainer"],
        .main .block-container,
        [data-testid="stBottom"],
        [data-testid="stBottom"] > div,
        [data-testid="stBottomBlockContainer"] {
            color-scheme: dark;
            background-color: var(--agro-bg) !important;
            color: var(--agro-text) !important;
        }
        [data-testid="stHeader"],
        header[data-testid="stHeader"],
        [data-testid="stToolbar"],
        [data-testid="stDecoration"] {
            background-color: rgba(11, 20, 16, 0.94) !important;
            color: var(--agro-text) !important;
        }
        [data-testid="stHeader"] button,
        [data-testid="stHeader"] svg,
        [data-testid="stToolbar"] button,
        [data-testid="stToolbar"] svg {
            color: var(--agro-text) !important;
            fill: currentColor;
        }
        h1, h2, h3, h4, h5, h6, p, li, label, span, strong, small, td, th, .stMarkdown, .stCaption {
            color: var(--agro-text);
        }
        [data-testid="stCaptionContainer"], .stCaption, .stCaption p {
            color: var(--agro-muted) !important;
        }

        /* Bordered containers & Chat scroll box */
        [data-testid="stVerticalBlockBorderWrapper"],
        [data-testid="stVerticalBlockBorderWrapper"] > div {
            background-color: var(--agro-card) !important;
            border-color: var(--agro-border) !important;
            border-radius: 14px;
            color: var(--agro-text) !important;
        }

        /* Expanders (details + summary + inner content) */
        [data-testid="stExpander"],
        [data-testid="stExpander"] details,
        [data-testid="stExpander"] summary,
        [data-testid="stExpanderDetails"] {
            background-color: var(--agro-card) !important;
            border-color: var(--agro-border) !important;
            color: var(--agro-text) !important;
            border-radius: 12px !important;
        }
        [data-testid="stExpander"] summary:hover,
        [data-testid="stExpander"] summary:focus {
            background-color: var(--agro-surface-alt) !important;
        }
        [data-testid="stExpander"] summary p,
        [data-testid="stExpander"] summary span,
        [data-testid="stExpander"] summary svg {
            color: var(--agro-text) !important;
            fill: var(--agro-text) !important;
        }

        /* Alerts (st.info, st.success, st.warning, st.error) */
        [data-testid="stAlert"],
        [data-testid="stAlertContainer"],
        div[role="alert"],
        [data-baseweb="notification"] {
            background-color: #132A20 !important;
            border: 1px solid var(--agro-border) !important;
            color: var(--agro-text) !important;
            border-radius: 12px !important;
        }
        [data-testid="stAlert"] *,
        [data-testid="stAlertContainer"] *,
        div[role="alert"] *,
        [data-baseweb="notification"] * {
            color: var(--agro-text) !important;
        }

        /* Inputs, Textareas, Selectboxes & Portaled Dropdown Menus */
        div[data-baseweb="input"],
        div[data-baseweb="input"] > div,
        div[data-baseweb="base-input"],
        div[data-baseweb="textarea"],
        div[data-baseweb="textarea"] > div,
        div[data-baseweb="select"] > div {
            background-color: var(--agro-surface-alt) !important;
            border-color: var(--agro-border) !important;
            color: var(--agro-text) !important;
        }
        div[data-baseweb="input"] input,
        div[data-baseweb="textarea"] textarea,
        div[data-baseweb="select"] span,
        div[data-baseweb="select"] input,
        div[data-baseweb="select"] div {
            color: var(--agro-text) !important;
            -webkit-text-fill-color: var(--agro-text) !important;
            caret-color: var(--agro-accent) !important;
        }
        input::placeholder, textarea::placeholder {
            color: var(--agro-muted) !important;
            -webkit-text-fill-color: var(--agro-muted) !important;
            opacity: 1 !important;
        }
        div[data-baseweb="select"] svg {
            fill: var(--agro-text) !important;
            color: var(--agro-text) !important;
        }
        div[data-baseweb="popover"],
        div[data-baseweb="popover"] > div,
        div[data-baseweb="menu"],
        ul[role="listbox"],
        li[role="option"],
        [data-testid="stPopoverBody"],
        [data-testid="stMainMenuPopover"] {
            background-color: var(--agro-card) !important;
            border-color: var(--agro-border) !important;
            color: var(--agro-text) !important;
        }
        li[role="option"] *, div[data-baseweb="menu"] * {
            color: var(--agro-text) !important;
        }
        li[role="option"]:hover,
        li[role="option"][aria-selected="true"] {
            background-color: #1F3B2E !important;
            color: #FFFFFF !important;
        }

        /* File uploader & Camera Input */
        [data-testid="stFileUploader"],
        [data-testid="stFileUploaderDropzone"],
        [data-testid="stFileUploaderFile"],
        [data-testid="stCameraInput"],
        [data-testid="stCameraInputWebcamStyledBox"] {
            background-color: var(--agro-surface-alt) !important;
            border-color: var(--agro-border) !important;
            color: var(--agro-text) !important;
            border-radius: 12px !important;
        }
        [data-testid="stFileUploaderDropzone"] *,
        [data-testid="stFileUploaderFile"] *,
        [data-testid="stCameraInput"] * {
            color: var(--agro-text) !important;
        }
        [data-testid="stFileUploaderDropzone"] button,
        [data-testid="stCameraInput"] button {
            background-color: #1D3529 !important;
            color: var(--agro-text) !important;
            border: 1px solid var(--agro-border) !important;
        }

        /* Secondary / Download / Popover Buttons */
        .stButton > button:not([kind="primary"]),
        .stDownloadButton > button,
        [data-testid="stPopover"] > button,
        [data-testid="baseButton-secondary"] {
            background-color: var(--agro-surface-alt) !important;
            color: var(--agro-text) !important;
            border: 1px solid var(--agro-border) !important;
            border-radius: 10px;
        }
        .stButton > button:not([kind="primary"]):hover,
        .stDownloadButton > button:hover,
        [data-testid="stPopover"] > button:hover {
            border-color: var(--agro-accent) !important;
            background-color: #1F362A !important;
        }
        .stButton > button:disabled,
        .stDownloadButton > button:disabled {
            background-color: #121E18 !important;
            color: var(--agro-muted) !important;
            opacity: 0.6 !important;
        }

        /* Tabs, Metrics, Sliders, Radio, Checkbox */
        .stTabs [data-baseweb="tab-list"] {
            border-bottom-color: var(--agro-border) !important;
            background-color: transparent !important;
        }
        .stTabs [data-baseweb="tab"] {
            color: var(--agro-muted) !important;
            background-color: transparent !important;
        }
        .stTabs [aria-selected="true"] {
            color: var(--agro-heading) !important;
        }
        [data-testid="stMetricValue"], [data-testid="stMetricLabel"],
        [data-testid="stRadio"] label, [data-testid="stCheckbox"] label,
        [data-testid="stSlider"] label, [data-testid="stSelectbox"] label,
        [data-testid="stTextInput"] label, [data-testid="stFileUploader"] label {
            color: var(--agro-text) !important;
        }

        /* DataFrame container fallback */
        [data-testid="stDataFrame"] {
            --gdg-bg-cell: #13201A;
            --gdg-bg-header: #182921;
            --gdg-bg-header-has-focus: #1F362A;
            --gdg-border-color: #243E31;
            --gdg-text-dark: #E6F4EC;
            --gdg-text-medium: #98B8A7;
            --gdg-text-light: #98B8A7;
            --gdg-text-group-header: #E6F4EC;
            background-color: var(--agro-card) !important;
            border: 1px solid var(--agro-border) !important;
            border-radius: 10px;
        }

        /* Chat input & messages */
        [data-testid="stChatInput"],
        [data-testid="stChatInput"] > div,
        [data-testid="stChatInput"] [data-baseweb="textarea"],
        [data-testid="stChatInput"] [data-baseweb="base-input"] {
            background-color: var(--agro-surface-alt) !important;
            border-color: var(--agro-border) !important;
            color: var(--agro-text) !important;
        }
        [data-testid="stChatInput"] textarea {
            color: var(--agro-text) !important;
            -webkit-text-fill-color: var(--agro-text) !important;
        }
        [data-testid="stChatMessage"] {
            background-color: var(--agro-surface-alt) !important;
            border: 1px solid var(--agro-border) !important;
            border-radius: 12px;
        }
        [data-testid="stChatMessage"] * {
            color: var(--agro-text) !important;
        }

        /* Inline code & code blocks */
        pre, [data-testid="stCode"], [data-testid="stCode"] pre {
            background-color: #0F1D16 !important;
            color: var(--agro-text) !important;
            border: 1px solid var(--agro-border) !important;
        }
        code {
            background-color: #1B3328 !important;
            color: #86EFAC !important;
            padding: 0.12rem 0.35rem;
            border-radius: 5px;
        }
        """
    else:
        theme_vars = """
            --agro-forest: #1B4332;
            --agro-heading: #1B4332;
            --agro-emerald: #2D6A4F;
            --agro-accent: #2D6A4F;
            --agro-leaf: #40916C;
            --agro-mint: #D8F3DC;
            --agro-mint-soft: #F0FAF2;
            --agro-bg: #F6FAF7;
            --agro-card: #FFFFFF;
            --agro-surface-alt: #FFFFFF;
            --agro-border: #D9E8DD;
            --agro-text: #132A1E;
            --agro-muted: #52796F;
            --agro-danger: #B91C1C;
            --agro-danger-bg: #FEF2F2;
            --agro-warn: #B45309;
            --agro-warn-bg: #FFFBEB;
            --agro-shadow: rgba(19, 42, 30, 0.04);
            --agro-sidebar-bg: linear-gradient(180deg, #163829 0%, #1B4332 60%, #22543D 100%);
            --agro-hero-bg: linear-gradient(125deg, #1B4332 0%, #2D6A4F 58%, #40916C 100%);
            --agro-pill-healthy-bg: #DCFCE7;
            --agro-pill-healthy-fg: #166534;
            --agro-pill-healthy-bd: #86EFAC;
            --agro-pill-diseased-bg: #FEE2E2;
            --agro-pill-diseased-fg: #991B1B;
            --agro-pill-diseased-bd: #FCA5A5;
            --agro-pill-neutral-bg: #E0F2FE;
            --agro-pill-neutral-fg: #075985;
            --agro-pill-neutral-bd: #7DD3FC;
        """
        dark_widget_overrides = ""

    style_html = f"""
        <style>
        :root {{
            {theme_vars}
        }}

        html, body, [class*="css"] {{
            font-family: 'Plus Jakarta Sans', 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
            color: var(--agro-text);
        }}

        /* Main canvas background */
        .stApp {{
            background-color: var(--agro-bg);
            color: var(--agro-text);
        }}

        /* Sidebar styling */
        section[data-testid="stSidebar"] {{
            background: var(--agro-sidebar-bg);
            border-right: 1px solid rgba(255, 255, 255, 0.08);
        }}
        section[data-testid="stSidebar"] * {{
            color: #ECFDF5 !important;
        }}
        section[data-testid="stSidebar"] .stRadio > div {{
            gap: 0.35rem;
        }}
        section[data-testid="stSidebar"] .stRadio label {{
            background: rgba(255, 255, 255, 0.05);
            border: 1px solid rgba(255, 255, 255, 0.08);
            border-radius: 10px;
            padding: 0.55rem 0.85rem;
            transition: all 0.18s ease;
            cursor: pointer;
        }}
        section[data-testid="stSidebar"] .stRadio label:hover {{
            background: rgba(255, 255, 255, 0.14);
            border-color: rgba(183, 228, 199, 0.45);
        }}

        /* Hero banner */
        .agro-hero {{
            background: var(--agro-hero-bg);
            color: #FFFFFF;
            padding: 1.85rem 2.1rem;
            border-radius: 18px;
            box-shadow: 0 12px 28px rgba(27, 67, 50, 0.18);
            margin-bottom: 1.5rem;
            border: 1px solid rgba(255, 255, 255, 0.12);
        }}
        .agro-hero h1 {{
            color: #FFFFFF !important;
            font-size: 1.95rem;
            font-weight: 800;
            margin: 0 0 0.45rem 0;
            letter-spacing: -0.02em;
        }}
        .agro-hero p {{
            color: #D8F3DC !important;
            font-size: 0.98rem;
            margin: 0;
            line-height: 1.55;
            max-width: 760px;
        }}

        /* Elevated cards */
        .agro-card {{
            background: var(--agro-card);
            border: 1px solid var(--agro-border);
            border-radius: 16px;
            padding: 1.3rem 1.45rem;
            box-shadow: 0 4px 16px var(--agro-shadow);
            margin-bottom: 1rem;
            color: var(--agro-text);
        }}

        /* Metric KPI card */
        .agro-kpi {{
            background: var(--agro-card);
            border: 1px solid var(--agro-border);
            border-top: 4px solid var(--agro-leaf);
            border-radius: 14px;
            padding: 1.1rem 1.2rem;
            box-shadow: 0 3px 12px var(--agro-shadow);
        }}
        .agro-kpi-label {{
            font-size: 0.78rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: var(--agro-muted);
            margin-bottom: 0.35rem;
        }}
        .agro-kpi-value {{
            font-size: 1.75rem;
            font-weight: 800;
            color: var(--agro-heading);
            line-height: 1.15;
            font-family: 'Plus Jakarta Sans', sans-serif;
        }}
        .agro-kpi-sub {{
            font-size: 0.8rem;
            color: var(--agro-muted);
            margin-top: 0.3rem;
        }}

        /* Status pills */
        .status-healthy {{
            display: inline-block;
            background: var(--agro-pill-healthy-bg);
            color: var(--agro-pill-healthy-fg);
            border: 1px solid var(--agro-pill-healthy-bd);
            padding: 0.28rem 0.78rem;
            border-radius: 999px;
            font-size: 0.8rem;
            font-weight: 700;
        }}
        .status-diseased {{
            display: inline-block;
            background: var(--agro-pill-diseased-bg);
            color: var(--agro-pill-diseased-fg);
            border: 1px solid var(--agro-pill-diseased-bd);
            padding: 0.28rem 0.78rem;
            border-radius: 999px;
            font-size: 0.8rem;
            font-weight: 700;
        }}
        .status-neutral {{
            display: inline-block;
            background: var(--agro-pill-neutral-bg);
            color: var(--agro-pill-neutral-fg);
            border: 1px solid var(--agro-pill-neutral-bd);
            padding: 0.28rem 0.78rem;
            border-radius: 999px;
            font-size: 0.8rem;
            font-weight: 700;
        }}

        /* Primary Buttons */
        .stButton > button[kind="primary"] {{
            background: linear-gradient(135deg, #2D6A4F 0%, #1B4332 100%);
            color: #FFFFFF !important;
            border: none;
            border-radius: 10px;
            font-weight: 700;
            padding: 0.55rem 1.25rem;
            box-shadow: 0 4px 12px rgba(45, 106, 79, 0.22);
        }}
        .stButton > button[kind="primary"]:hover {{
            background: linear-gradient(135deg, #40916C 0%, #2D6A4F 100%);
        }}

        /* Clean section headings */
        .agro-section-title {{
            font-size: 1.15rem;
            font-weight: 700;
            color: var(--agro-heading);
            margin: 0.4rem 0 0.85rem 0;
            padding-bottom: 0.4rem;
            border-bottom: 2px solid var(--agro-mint);
        }}

        /* Theme-aware HTML tables (works seamlessly in Light & Dark Mode) */
        .agro-table-wrap {{
            width: 100%;
            overflow-x: auto;
            background: var(--agro-card);
            border: 1px solid var(--agro-border);
            border-radius: 12px;
            box-shadow: 0 3px 12px var(--agro-shadow);
            margin-bottom: 0.75rem;
        }}
        .agro-table {{
            width: 100%;
            border-collapse: collapse;
            font-size: 0.88rem;
            color: var(--agro-text);
            background: transparent;
        }}
        .agro-table thead th {{
            background: var(--agro-mint-soft);
            color: var(--agro-heading);
            font-weight: 700;
            text-align: left;
            padding: 0.65rem 0.85rem;
            border-bottom: 1px solid var(--agro-border);
            white-space: nowrap;
        }}
        .agro-table tbody td {{
            padding: 0.58rem 0.85rem;
            border-bottom: 1px solid var(--agro-border);
            color: var(--agro-text);
            vertical-align: middle;
        }}
        .agro-table tbody tr:last-child td {{
            border-bottom: none;
        }}
        .agro-table tbody tr:hover {{
            background: var(--agro-mint-soft);
        }}

        /* Ensure images never overflow narrow mobile screens */
        [data-testid="stImage"] img {{
            max-width: 100% !important;
            height: auto !important;
            border-radius: 10px;
        }}
        [data-testid="stRadio"] div[role="radiogroup"] {{
            flex-wrap: wrap !important;
            gap: 0.45rem !important;
        }}

        @media (max-width: 768px) {{
            .main .block-container,
            [data-testid="stMainBlockContainer"] {{
                padding-left: 0.85rem !important;
                padding-right: 0.85rem !important;
                padding-top: 2.2rem !important;
            }}
            .agro-hero {{
                padding: 1.1rem 1.05rem !important;
                border-radius: 14px !important;
                margin-bottom: 1rem !important;
            }}
            .agro-hero h1 {{
                font-size: 1.32rem !important;
                line-height: 1.25 !important;
            }}
            .agro-hero p {{
                font-size: 0.88rem !important;
                line-height: 1.45 !important;
            }}
            .agro-card, .agro-kpi {{
                padding: 0.95rem 1rem !important;
                border-radius: 12px !important;
            }}
            .agro-kpi-value {{
                font-size: 1.4rem !important;
            }}
            .stButton > button,
            .stDownloadButton > button {{
                min-height: 44px !important;
                width: 100%;
            }}
        }}

        {dark_widget_overrides}

        /* Hide default Streamlit hamburger footer clutter subtly */
        footer {{visibility: hidden;}}
        </style>
        """
    _THEME_HTML_CACHE[dark_mode] = style_html
    st.markdown(style_html, unsafe_allow_html=True)
