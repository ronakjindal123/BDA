"""dashboard/theme.py -- Ochre-inspired Bento Design System, Lucide icons, and Plotly theming.

Provides:
- Lucide SVG icon generators (clean, scalable, stroke-based vector icons)
- Global CSS design system (warm alabaster canvas, forest-sage-lime palette, rounded Bento cards)
- Plotly chart theme standardizer
- Reusable UI component blocks (Ochre Header + KPIs, Bento Cards, Chart Descriptions, Callouts)
"""
import plotly.graph_objects as go
import streamlit as st


# ==============================================================================
# 1. LUCIDE SVG ICONS
# ==============================================================================
def lucide_icon(name: str, size: int = 16, color: str = "currentColor", stroke_width: float = 2.0) -> str:
    """Return inline SVG for requested Lucide icon."""
    paths = {
        "activity": '<polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/>',
        "alert-triangle": '<path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3Z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/>',
        "alert-circle": '<circle cx="12" cy="12" r="10"/><line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12.01" y2="16"/>',
        "arrow-up-right": '<line x1="7" y1="17" x2="17" y2="7"/><polyline points="7 7 17 7 17 17"/>',
        "arrow-down-left": '<line x1="17" y1="7" x2="7" y2="17"/><polyline points="17 17 7 17 7 7"/>',
        "arrow-down-right": '<line x1="7" y1="7" x2="17" y2="17"/><polyline points="17 7 17 17 7 17"/>',
        "bar-chart-2": '<line x1="18" y1="20" x2="18" y2="10"/><line x1="12" y1="20" x2="12" y2="4"/><line x1="6" y1="20" x2="6" y2="14"/>',
        "bar-chart-3": '<path d="M3 3v18h18"/><path d="M18 17V9"/><path d="M13 17V5"/><path d="M8 17v-3"/>',
        "calendar": '<rect width="18" height="18" x="3" y="4" rx="2" ry="2"/><line x1="16" y1="2" x2="16" y2="6"/><line x1="8" y1="2" x2="8" y2="6"/><line x1="3" y1="10" x2="21" y2="10"/>',
        "check-circle": '<path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/>',
        "clock": '<circle cx="12" cy="12" r="10"/><polyline points="12 6 12 12 16 14"/>',
        "cpu": '<rect width="16" height="16" x="4" y="4" rx="2"/><rect width="6" height="6" x="9" y="9" rx="1"/><path d="M15 2v2"/><path d="M15 20v2"/><path d="M2 15h2"/><path d="M2 9h2"/><path d="M20 15h2"/><path d="M20 9h2"/><path d="M9 2v2"/><path d="M9 20v2"/>',
        "database": '<ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M3 5v14c0 1.66 4 3 9 3s9-1.34 9-3V5"/><path d="M3 12c0 1.66 4 3 9 3s9-1.34 9-3"/>',
        "filter": '<polygon points="22 3 2 3 10 12.46 10 19 14 21 14 12.46 22 3"/>',
        "gauge": '<path d="m12 14 4-4"/><path d="M3.34 19a10 10 0 1 1 17.32 0"/>',
        "hard-drive": '<line x1="22" y1="12" x2="2" y2="12"/><path d="M5.45 5.11 2 12v6a2 2 0 0 0 2 2h16a2 2 0 0 0 2-2v-6l-3.45-6.89A2 2 0 0 0 16.76 4H7.24a2 2 0 0 0-1.79 1.11z"/><line x1="6" y1="16" x2="6.01" y2="16"/><line x1="10" y1="16" x2="10.01" y2="16"/>',
        "info": '<circle cx="12" cy="12" r="10"/><line x1="12" y1="16" x2="12" y2="12"/><line x1="12" y1="8" x2="12.01" y2="8"/>',
        "layers": '<polygon points="12 2 2 7 12 12 22 7 12 2"/><polyline points="2 17 12 22 22 17"/><polyline points="2 12 12 17 22 12"/>',
        "leaf": '<path d="M11 20A7 7 0 0 1 9.8 6.1C15.5 5 17 4.48 19 2c1 2 2 4.18 2 8 0 5.5-4.78 10-10 10Z"/><path d="M2 21c0-3 1.85-5.36 5.08-6C9.5 14.52 12 13 13 12"/>',
        "map-pin": '<path d="M20 10c0 6-8 12-8 12s-8-6-8-12a8 8 0 0 1 16 0Z"/><circle cx="12" cy="10" r="3"/>',
        "play": '<polygon points="5 3 19 12 5 21 5 3"/>',
        "shield-check": '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><path d="m9 12 2 2 4-4"/>',
        "trending-up": '<polyline points="23 6 13.5 15.5 8.5 10.5 1 18"/><polyline points="17 6 23 6 23 12"/>',
        "trending-down": '<polyline points="23 18 13.5 8.5 8.5 13.5 1 6"/><polyline points="17 18 23 18 23 12"/>',
        "zap": '<polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"/>',
        "sliders": '<line x1="4" y1="21" x2="4" y2="14"/><line x1="4" y1="10" x2="4" y2="3"/><line x1="12" y1="21" x2="12" y2="12"/><line x1="12" y1="8" x2="12" y2="3"/><line x1="20" y1="21" x2="20" y2="16"/><line x1="20" y1="12" x2="20" y2="3"/><line x1="1" y1="14" x2="7" y2="14"/><line x1="9" y1="8" x2="15" y2="8"/><line x1="17" y1="16" x2="23" y2="16"/>',
        "file-text": '<path d="M14.5 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7.5L14.5 2z"/><polyline points="14 2 14 8 20 8"/><line x1="16" y1="13" x2="8" y2="13"/><line x1="16" y1="17" x2="8" y2="17"/><line x1="10" y1="9" x2="8" y2="9"/>',
        "terminal": '<polyline points="4 17 10 11 4 5"/><line x1="12" y1="19" x2="20" y2="19"/>',
        "compass": '<circle cx="12" cy="12" r="10"/><polygon points="16.24 7.76 14.12 14.12 7.76 16.24 9.88 9.88 16.24 7.76"/>',
        "download": '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/>',
        "search": '<circle cx="11" cy="11" r="8"/><line x1="21" y1="21" x2="16.65" y2="16.65"/>',
        "git-compare": '<circle cx="18" cy="18" r="3"/><circle cx="6" cy="6" r="3"/><path d="M13 6h3a2 2 0 0 1 2 2v7"/><path d="M11 18H8a2 2 0 0 1-2-2V9"/>',
        "award": '<circle cx="12" cy="8" r="6"/><path d="M15.477 12.89 17 22l-5-3-5 3 1.523-9.11"/>',
        "code": '<polyline points="16 18 22 12 16 6"/><polyline points="8 6 2 12 8 18"/>',
    }
    inner = paths.get(name, '<circle cx="12" cy="12" r="10"/>')
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" '
        f'viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="{stroke_width}" '
        f'stroke-linecap="round" stroke-linejoin="round" class="lucide lucide-{name}" '
        f'style="display:inline-block; vertical-align: -2px; flex-shrink: 0;">'
        f'{inner}</svg>'
    )


# ==============================================================================
# 2. GLOBAL CSS DESIGN SYSTEM (OCHRE BENTO TEMPLATE)
# ==============================================================================
GLOBAL_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

:root {
    /* Colors */
    --ochre-bg: #F3F4EF;
    --ochre-surface: #FFFFFF;
    --ochre-surface-soft: #F8F9F5;
    --ochre-surface-muted: #ECEEE7;
    --ochre-forest: #244736;
    --ochre-forest-hover: #2D5743;
    --ochre-forest-dark: #1B3629;
    --ochre-sage: #5C745E;
    --ochre-sage-soft: #A8B8A2;
    --ochre-lime: #BEDB72;
    --ochre-track: #EAECE4;
    --ochre-border: rgba(24, 32, 27, 0.06);
    --ochre-border-strong: rgba(24, 32, 27, 0.11);
    --ochre-ink: #18201B;
    --ochre-muted: #667068;

    /* Radii */
    --radius-btn: 12px;
    --radius-input: 11px;
    --radius-card: 16px;
    --radius-panel: 20px;
    --radius-badge: 8px;

    /* Shadows */
    --shadow-sm: 0 1px 3px rgba(24, 32, 27, 0.035), 0 1px 2px rgba(24, 32, 27, 0.02);
    --shadow-md: 0 8px 24px rgba(24, 32, 27, 0.045), 0 2px 6px rgba(24, 32, 27, 0.02);
    --shadow-focus: 0 0 0 3px rgba(36, 71, 54, 0.14);

    /* Transitions */
    --transition-ui: all 0.2s cubic-bezier(0.22, 1, 0.36, 1);
}

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif !important;
    letter-spacing: -0.012em;
    color: var(--ochre-ink);
}

.hero-stat-value, div[data-testid="stMetricValue"], .sidebar-stat-value, .ochre-kpi-val {
    font-variant-numeric: tabular-nums;
}

/* Warm alabaster / sage-tinted canvas */
.stApp {
    background-color: #F3F4EF !important;
}

/* Hide default streamlit clutter */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header[data-testid="stHeader"] {
    background: transparent !important;
}

/* Main Container Padding */
.main .block-container {
    padding-top: 1.4rem !important;
    padding-bottom: 3rem !important;
    max-width: 1440px;
}

/* --- Ochre Top Header + 3 KPI Cards --- */
.ochre-top-row {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 20px;
    margin-bottom: 22px;
}
.ochre-title-block {
    flex: 1 1 320px;
}
.ochre-page-title {
    font-size: 32px;
    font-weight: 600;
    color: #18201B;
    letter-spacing: -0.03em;
    line-height: 1.15;
    margin: 0 0 6px 0;
}
.ochre-page-subtitle {
    font-size: 13.5px;
    color: #6C756E;
    margin: 0;
    line-height: 1.45;
}
.ochre-kpi-strip {
    display: flex;
    gap: 14px;
    flex-wrap: wrap;
}
.ochre-kpi-card {
    background: var(--ochre-surface);
    border: 1px solid var(--ochre-border);
    border-radius: var(--radius-card);
    padding: 16px 20px;
    min-width: 175px;
    position: relative;
    box-shadow: var(--shadow-sm);
    transition: var(--transition-ui);
}
.ochre-kpi-card:hover {
    transform: translateY(-2px);
    box-shadow: var(--shadow-md);
    border-color: var(--ochre-border-strong);
}
.ochre-kpi-arrow {
    position: absolute;
    top: 14px;
    right: 14px;
    color: #8C958E;
    display: inline-flex;
    align-items: center;
    justify-content: center;
}
.ochre-kpi-val {
    font-size: 24px;
    font-weight: 600;
    color: #18201B;
    letter-spacing: -0.025em;
    line-height: 1.2;
    margin-top: 2px;
    margin-bottom: 4px;
    padding-right: 18px;
}
.ochre-kpi-lbl {
    font-size: 12px;
    color: #7D867F;
    font-weight: 500;
}

/* --- Bento Cards --- */
.bento-card {
    background: var(--ochre-surface);
    border: 1px solid var(--ochre-border);
    border-radius: var(--radius-panel);
    padding: 22px 24px;
    box-shadow: var(--shadow-sm);
    margin-bottom: 18px;
    transition: var(--transition-ui);
}
.bento-card:hover {
    box-shadow: var(--shadow-md);
}
.bento-card-header {
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    margin-bottom: 16px;
}
.bento-card-title {
    font-size: 16px;
    font-weight: 600;
    color: var(--ochre-ink);
    margin: 0 0 2px 0;
}
.bento-card-sub {
    font-size: 12.5px;
    color: var(--ochre-muted);
    margin: 0;
}
.bento-pill-btn {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: var(--ochre-surface-muted);
    color: #2E3A32;
    font-size: 12px;
    font-weight: 500;
    padding: 6px 12px;
    border-radius: var(--radius-badge);
}
.bento-circle-btn {
    width: 32px;
    height: 32px;
    border-radius: 10px;
    background: var(--ochre-surface-muted);
    color: #2E3A32;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    transition: var(--transition-ui);
}

/* Proportional Allocation Blocks (Where Network Traffic Sits) */
.alloc-layout {
    display: flex;
    align-items: stretch;
    gap: 22px;
    flex-wrap: wrap;
}
.alloc-bars {
    flex: 1 1 380px;
    display: flex;
    gap: 8px;
    min-height: 175px;
}
.alloc-block {
    border-radius: 16px;
    padding: 14px 14px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    transition: transform 0.16s ease;
}
.alloc-block:hover {
    transform: translateY(-2px);
}
.alloc-pct {
    font-size: 18px;
    font-weight: 600;
    line-height: 1.1;
}
.alloc-name {
    font-size: 12px;
    font-weight: 500;
    opacity: 0.92;
}
.alloc-side-kpis {
    flex: 0 0 155px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    padding: 4px 0;
}
.alloc-side-val {
    font-size: 26px;
    font-weight: 600;
    color: #18201B;
    letter-spacing: -0.02em;
    line-height: 1.15;
}
.alloc-side-lbl {
    font-size: 12px;
    color: #7D867F;
    margin-top: 3px;
}

/* Vertical Pill-Bar Goals Card */
.goals-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 12px;
    margin-top: 8px;
}
.goal-track {
    background: #ECEEE7;
    border-radius: 16px;
    height: 175px;
    position: relative;
    overflow: hidden;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
}
.goal-title {
    position: relative;
    z-index: 2;
    font-size: 12px;
    font-weight: 500;
    color: #323D36;
    padding: 12px 12px 0 12px;
}
.goal-fill {
    width: 100%;
    border-radius: 14px;
    padding: 10px 12px;
    display: flex;
    align-items: flex-end;
    font-size: 17px;
    font-weight: 600;
    transition: height 0.3s ease;
}

/* 4x3 Month-by-Month Heatmap Grid */
.month-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 8px;
    margin-top: 10px;
}
.month-tile {
    border-radius: 12px;
    padding: 10px 10px;
    min-height: 58px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    transition: transform 0.14s ease;
}
.month-tile:hover {
    transform: scale(1.03);
}
.month-tile-val {
    font-size: 12px;
    font-weight: 600;
}
.month-tile-lbl {
    font-size: 11px;
    font-weight: 500;
    opacity: 0.85;
}

/* 4-Column Activity / Highlights Strip */
.activity-strip {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 0;
    margin-top: 10px;
}
.activity-col {
    padding: 8px 16px;
    border-right: 1px solid #ECEEE7;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    min-height: 145px;
}
.activity-col:first-child {
    padding-left: 2px;
}
.activity-col:last-child {
    border-right: none;
}
.activity-badge {
    width: 30px;
    height: 30px;
    border-radius: 50%;
    background: #EFF1EB;
    display: inline-flex;
    align-items: center;
    justify-content: center;
}
.activity-val {
    font-size: 22px;
    font-weight: 600;
    color: #18201B;
    letter-spacing: -0.02em;
    margin-top: 32px;
    margin-bottom: 4px;
}
.activity-lbl {
    font-size: 12px;
    color: #7D867F;
}

/* --- Brief Description Box for Every Graph --- */
.chart-desc {
    background: var(--ochre-surface-soft);
    border: none;
    border-radius: var(--radius-btn);
    padding: 11px 16px;
    font-size: 12.5px;
    color: #465149;
    line-height: 1.55;
    margin: -2px 0 20px 0;
}
.chart-desc strong {
    color: var(--ochre-forest);
    font-weight: 600;
}

/* --- Legacy Hero & Metric Cards (restyled in Ochre) --- */
.dashboard-header-container {
    background: var(--ochre-surface);
    border: 1px solid var(--ochre-border);
    border-radius: var(--radius-panel);
    padding: 20px 24px;
    margin-bottom: 20px;
    box-shadow: var(--shadow-sm);
}
.dashboard-badge-bar {
    display: flex;
    align-items: center;
    gap: 10px;
    margin-bottom: 8px;
}
.system-tag {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-size: 11px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--ochre-forest);
    background: var(--ochre-surface-muted);
    padding: 4px 10px;
    border-radius: var(--radius-badge);
    border: none;
}
.status-indicator {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background-color: #4D7C0F;
    display: inline-block;
}
.dashboard-title {
    font-size: 24px;
    font-weight: 600;
    color: var(--ochre-ink);
    margin: 0 0 6px 0;
    letter-spacing: -0.025em;
    line-height: 1.25;
}
.dashboard-subtitle {
    font-size: 13px;
    color: var(--ochre-muted);
    margin: 0;
    line-height: 1.45;
}

div[data-testid="stMetric"] {
    background-color: var(--ochre-surface) !important;
    border: 1px solid var(--ochre-border) !important;
    border-radius: var(--radius-card) !important;
    padding: 16px 18px !important;
    box-shadow: var(--shadow-sm) !important;
    transition: var(--transition-ui);
}
div[data-testid="stMetric"]:hover {
    border-color: var(--ochre-border-strong) !important;
    box-shadow: var(--shadow-md) !important;
    transform: translateY(-1px);
}
div[data-testid="stMetricLabel"] {
    font-size: 11.5px !important;
    font-weight: 600 !important;
    text-transform: uppercase !important;
    letter-spacing: 0.04em !important;
    color: var(--ochre-muted) !important;
    margin-bottom: 6px !important;
}
div[data-testid="stMetricValue"] {
    font-size: 24px !important;
    font-weight: 600 !important;
    color: var(--ochre-ink) !important;
    letter-spacing: -0.02em !important;
}

/* Custom Hero Stat Card */
.hero-stat-card {
    background: var(--ochre-surface);
    border: 1px solid var(--ochre-border);
    border-radius: var(--radius-card);
    padding: 16px 20px;
    box-shadow: var(--shadow-sm);
    height: 100%;
    transition: var(--transition-ui);
}
.hero-stat-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 8px;
}
.hero-stat-label {
    font-size: 11.5px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--ochre-muted);
}
.hero-stat-value {
    font-size: 24px;
    font-weight: 600;
    color: var(--ochre-ink);
    letter-spacing: -0.02em;
    line-height: 1.1;
    margin-bottom: 4px;
}
.hero-stat-caption {
    font-size: 11.5px;
    color: #7D867F;
}

/* --- Soft Segmented Tabs --- */
.stTabs [data-baseweb="tab-list"] {
    gap: 6px;
    border-bottom: none;
    background-color: var(--ochre-surface-muted);
    padding: 5px;
    border-radius: 14px;
    margin-bottom: 22px;
    flex-wrap: wrap;
}
.stTabs [data-baseweb="tab"] {
    height: 38px;
    padding: 6px 15px !important;
    background-color: transparent !important;
    border: none !important;
    font-size: 13px !important;
    font-weight: 500 !important;
    color: #4D5850 !important;
    border-radius: 10px !important;
    transition: var(--transition-ui) !important;
}
.stTabs [data-baseweb="tab"]:hover {
    color: var(--ochre-ink) !important;
    background-color: rgba(255, 255, 255, 0.65) !important;
}
.stTabs [aria-selected="true"] {
    background-color: var(--ochre-forest) !important;
    color: #FFFFFF !important;
    font-weight: 600 !important;
    box-shadow: 0 2px 8px rgba(36, 71, 54, 0.16) !important;
}

/* --- Section Headers --- */
.section-header {
    display: flex;
    align-items: center;
    gap: 8px;
    font-size: 17px;
    font-weight: 600;
    color: var(--ochre-ink);
    letter-spacing: -0.015em;
    margin: 24px 0 4px 0;
}
.section-subtitle {
    font-size: 13px;
    color: var(--ochre-muted);
    margin-bottom: 16px;
    line-height: 1.45;
}

/* --- Callout Banners (Soft Tinted Surface, No Harsh Borders) --- */
.custom-callout {
    display: flex;
    align-items: flex-start;
    gap: 12px;
    padding: 13px 16px;
    border-radius: var(--radius-card);
    font-size: 13px;
    line-height: 1.55;
    margin: 12px 0;
}
.callout-info {
    background-color: var(--ochre-surface-soft);
    border: 1px solid var(--ochre-border);
    color: #323D36;
}
.callout-note {
    background-color: #EFF4EC;
    border: 1px solid rgba(36, 71, 54, 0.08);
    color: #2A352D;
}
.callout-alert {
    background-color: #FDF2F2;
    border: 1px solid rgba(185, 28, 28, 0.12);
    color: #991B1B;
}

/* --- Sidebar Styling (Ochre Left Rail) --- */
section[data-testid="stSidebar"] {
    background-color: #ECEEE8 !important;
    border-right: 1px solid var(--ochre-border) !important;
}
section[data-testid="stSidebar"] .block-container {
    padding-top: 1.5rem !important;
    padding-left: 1.15rem !important;
    padding-right: 1.15rem !important;
}
.ochre-brand {
    display: flex;
    align-items: center;
    gap: 10px;
    margin-bottom: 18px;
    padding: 4px 4px;
}
.ochre-brand-icon {
    width: 34px;
    height: 34px;
    border-radius: 10px;
    background: var(--ochre-forest);
    display: inline-flex;
    align-items: center;
    justify-content: center;
    box-shadow: 0 2px 8px rgba(36, 71, 54, 0.18);
}
.ochre-brand-name {
    font-size: 18px;
    font-weight: 700;
    color: var(--ochre-ink);
    letter-spacing: -0.03em;
}
.sidebar-section-title {
    font-size: 11px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--ochre-muted);
    margin: 16px 0 8px 0;
    display: flex;
    align-items: center;
    gap: 6px;
}
.sidebar-stat-box {
    background: var(--ochre-surface);
    border: 1px solid var(--ochre-border);
    border-radius: var(--radius-card);
    padding: 12px 14px;
    margin: 12px 0;
    box-shadow: var(--shadow-sm);
}
.sidebar-stat-label {
    font-size: 11px;
    font-weight: 600;
    text-transform: uppercase;
    color: var(--ochre-muted);
    display: flex;
    align-items: center;
    gap: 6px;
}
.sidebar-stat-value {
    font-size: 16px;
    font-weight: 700;
    color: var(--ochre-ink);
    margin-top: 4px;
}

/* --- DataFrames & Tables --- */
[data-testid="stDataFrame"] {
    border: 1px solid var(--ochre-border) !important;
    border-radius: var(--radius-card) !important;
    overflow: hidden;
    background: var(--ochre-surface);
    box-shadow: var(--shadow-sm);
}

/* --- Unified Button Redesign (12px radius, soft states, 200ms transitions) --- */
.stButton > button,
[data-testid="stDownloadButton"] > button,
button[kind="primary"],
button[kind="secondary"] {
    border-radius: var(--radius-btn) !important;
    min-height: 40px !important;
    padding: 8px 18px !important;
    font-size: 13.5px !important;
    font-weight: 600 !important;
    letter-spacing: -0.01em !important;
    transition: var(--transition-ui) !important;
    cursor: pointer !important;
}

button[kind="primary"],
[data-testid="stBaseButton-primary"] {
    background-color: var(--ochre-forest) !important;
    color: #FFFFFF !important;
    border: none !important;
    box-shadow: 0 2px 6px rgba(36, 71, 54, 0.18) !important;
}
button[kind="primary"]:hover,
[data-testid="stBaseButton-primary"]:hover {
    background-color: var(--ochre-forest-hover) !important;
    box-shadow: 0 4px 12px rgba(36, 71, 54, 0.22) !important;
    transform: translateY(-1px);
}
button[kind="primary"]:active,
[data-testid="stBaseButton-primary"]:active {
    transform: scale(0.985) !important;
    background-color: var(--ochre-forest-dark) !important;
}

button[kind="secondary"],
[data-testid="stBaseButton-secondary"],
[data-testid="stDownloadButton"] > button {
    background-color: var(--ochre-surface) !important;
    color: var(--ochre-ink) !important;
    border: 1px solid var(--ochre-border) !important;
    box-shadow: var(--shadow-sm) !important;
}
button[kind="secondary"]:hover,
[data-testid="stBaseButton-secondary"]:hover,
[data-testid="stDownloadButton"] > button:hover {
    background-color: var(--ochre-surface-soft) !important;
    border-color: var(--ochre-border-strong) !important;
    box-shadow: var(--shadow-md) !important;
    transform: translateY(-1px);
}
button[kind="secondary"]:active,
[data-testid="stBaseButton-secondary"]:active,
[data-testid="stDownloadButton"] > button:active {
    transform: scale(0.985) !important;
    background-color: var(--ochre-surface-muted) !important;
}

.stButton > button:focus-visible,
[data-testid="stDownloadButton"] > button:focus-visible {
    outline: none !important;
    box-shadow: var(--shadow-focus) !important;
}
.stButton > button:disabled,
[data-testid="stDownloadButton"] > button:disabled {
    opacity: 0.48 !important;
    cursor: not-allowed !important;
    transform: none !important;
}

/* --- Inputs, Dropdowns, TextAreas, Expanders & Code Blocks (11px radius, soft focus ring) --- */
[data-baseweb="input"] > div,
[data-baseweb="base-input"],
[data-baseweb="select"] > div,
.stTextArea textarea,
.stTextInput input,
.stNumberInput input {
    border-radius: var(--radius-input) !important;
    border-color: var(--ochre-border-strong) !important;
    background-color: var(--ochre-surface) !important;
    color: var(--ochre-ink) !important;
    transition: var(--transition-ui) !important;
    box-shadow: none !important;
}
.stTextInput input::placeholder,
.stTextArea textarea::placeholder {
    color: #848E86 !important;
    opacity: 1 !important;
}
[data-baseweb="input"] > div:focus-within,
[data-baseweb="select"] > div:focus-within,
.stTextArea textarea:focus,
.stTextInput input:focus,
.stNumberInput input:focus {
    border-color: rgba(36, 71, 54, 0.45) !important;
    box-shadow: var(--shadow-focus) !important;
    outline: none !important;
}

/* Multi-select tags */
[data-baseweb="tag"] {
    background-color: var(--ochre-surface-muted) !important;
    color: var(--ochre-forest) !important;
    border-radius: var(--radius-badge) !important;
    border: none !important;
    font-weight: 500 !important;
}

/* Expanders & Code Blocks */
[data-testid="stExpander"] {
    background: var(--ochre-surface) !important;
    border: 1px solid var(--ochre-border) !important;
    border-radius: var(--radius-card) !important;
    box-shadow: var(--shadow-sm) !important;
    overflow: hidden;
}
[data-testid="stCode"], pre {
    border-radius: var(--radius-card) !important;
    border: 1px solid var(--ochre-border) !important;
}

/* --- Insight & Rubric Cards --- */
.insight-card {
    background: var(--ochre-surface);
    border: 1px solid var(--ochre-border);
    border-radius: var(--radius-card);
    padding: 18px 20px;
    margin-bottom: 14px;
    box-shadow: var(--shadow-sm);
    transition: var(--transition-ui);
}
.insight-card:hover {
    box-shadow: var(--shadow-md);
}
.insight-tag {
    font-size: 10.5px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    display: inline-flex;
    align-items: center;
    gap: 5px;
    padding: 4px 10px;
    border-radius: var(--radius-badge);
    margin-bottom: 8px;
}
.insight-tag-danger {
    background-color: #FDF2F2;
    color: #B91C1C;
    border: none;
}
.insight-tag-success {
    background-color: #EFF5EC;
    color: var(--ochre-forest);
    border: none;
}
.insight-tag-warning {
    background-color: #FEF7EA;
    color: #B45309;
    border: none;
}
.insight-tag-info {
    background-color: #F0F3EC;
    color: #4A634C;
    border: none;
}
.insight-body {
    font-size: 13.5px;
    color: #2A352D;
    line-height: 1.55;
    margin: 0;
}

/* --- Architecture Pipeline Grid --- */
.arch-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(185px, 1fr));
    gap: 12px;
    text-align: left;
}
.arch-step {
    background: var(--ochre-surface-soft);
    border: 1px solid var(--ochre-border);
    border-radius: var(--radius-card);
    padding: 16px;
    transition: var(--transition-ui);
}
.arch-step:hover {
    transform: translateY(-2px);
    box-shadow: var(--shadow-sm);
}
.arch-step-active {
    background: var(--ochre-forest);
    border-radius: var(--radius-card);
    padding: 16px;
    color: #FFFFFF;
    box-shadow: var(--shadow-sm);
}
.arch-step-accent {
    background: #EFF5EC;
    border: 1px solid rgba(36, 71, 54, 0.08);
    border-radius: var(--radius-card);
    padding: 16px;
}

/* Plotly chart rounded container */
[data-testid="stPlotlyChart"] {
    background: var(--ochre-surface);
    border: 1px solid var(--ochre-border);
    border-radius: var(--radius-panel);
    padding: 12px 14px 8px 14px;
    box-shadow: var(--shadow-sm);
    margin-bottom: 10px;
}

/* --- Responsive Breakpoints --- */
@media (max-width: 900px) {
    .ochre-page-title {
        font-size: 24px;
    }
    .ochre-kpi-card {
        flex: 1 1 140px;
        min-width: 140px;
    }
    .activity-strip {
        grid-template-columns: repeat(2, 1fr);
        gap: 12px;
    }
    .activity-col {
        border-right: none;
        border-bottom: 1px solid #ECEEE7;
        padding: 10px 4px;
        min-height: 105px;
    }
    .activity-val {
        margin-top: 14px;
    }
    .goals-grid {
        grid-template-columns: 1fr;
    }
    .goal-track {
        height: 110px;
    }
}
</style>
"""


def inject_theme():
    """Inject global CSS rules into the Streamlit session."""
    st.markdown(GLOBAL_CSS, unsafe_allow_html=True)


# ==============================================================================
# 3. PLOTLY THEME STANDARDIZATION (OCHRE SAGE / FOREST / LIME PALETTE)
# ==============================================================================
PALETTE_PRIMARY = "#244736"      # Deep Forest Green
PALETTE_SECONDARY = "#5C745E"    # Muted Sage Green
PALETTE_SUCCESS = "#65A30D"      # Olive / Lime Green
PALETTE_WARNING = "#D97706"      # Warm Amber
PALETTE_DANGER = "#B91C1C"       # Terracotta / Crimson

SCALE_CONGESTION = ["#F3F4EF", "#D6DFC8", "#A8B8A2", "#D97706", "#B91C1C"]
SCALE_FLOW = ["#EFF1EB", "#C8D5C2", "#8AA38C", "#5C745E", "#244736"]
SCALE_UTILIZATION = ["#F3F4EF", "#D5DEC9", "#A8B8A2", "#D97706", "#B91C1C"]
SCALE_HEATMAP = ["#EFF1EB", "#CED9C8", "#8AA38C", "#46634B", "#244736"]
SCALE_VIRIDIS_CLEAN = ["#F3F7EC", "#BEDB72", "#88A87A", "#5C745E", "#244736"]


def style_plot(fig: go.Figure, height: int = 380, title: str = None) -> go.Figure:
    """Apply clean Ochre Bento styling to any Plotly chart."""
    font_family = "Plus Jakarta Sans, Inter, -apple-system, BlinkMacSystemFont, sans-serif"

    layout_update = dict(
        font=dict(family=font_family, size=12, color="#465149"),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        margin=dict(l=44, r=24, t=48 if title else 24, b=40),
        height=height,
        hoverlabel=dict(
            bgcolor="#244736",
            font_size=12,
            font_family=font_family,
            font_color="#FFFFFF",
            bordercolor="#244736",
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(size=11, color="#465149"),
            bgcolor="rgba(255,255,255,0.85)",
        ),
    )

    if title:
        layout_update["title"] = dict(
            text=title,
            font=dict(size=14, color="#18201B", family=font_family, weight=600),
            x=0,
            xanchor="left",
            y=0.97,
        )

    fig.update_layout(**layout_update)
    fig.update_xaxes(
        gridcolor="#F1F3EC",
        linecolor="#E5E8DF",
        zerolinecolor="#E5E8DF",
        tickfont=dict(size=11, color="#6C756E"),
        title_font=dict(size=12, color="#323D36", family=font_family),
    )
    fig.update_yaxes(
        gridcolor="#F1F3EC",
        linecolor="#E5E8DF",
        zerolinecolor="#E5E8DF",
        tickfont=dict(size=11, color="#6C756E"),
        title_font=dict(size=12, color="#323D36", family=font_family),
    )
    return fig


MADRID_MAP_CENTER = {"lat": 40.4168, "lon": -3.7038}
MADRID_MAP_BOUNDS = {"west": -3.86, "east": -3.52, "south": 40.31, "north": 40.55}
MADRID_MAP_CONFIG = {"scrollZoom": False, "displayModeBar": True}


def lock_madrid_map(fig: go.Figure, height: int = 480, title: str = None, zoom: float = 11.0) -> go.Figure:
    """Lock a Plotly scatter_map strictly to Madrid center & bounds and prevent scroll-drift."""
    font_family = "Plus Jakarta Sans, Inter, -apple-system, BlinkMacSystemFont, sans-serif"
    layout_kw = dict(
        height=height,
        margin=dict(l=0, r=0, t=38 if title else 8, b=0),
        uirevision="madrid-map",
        map=dict(
            style="carto-positron",
            center=MADRID_MAP_CENTER,
            zoom=zoom,
            bounds=MADRID_MAP_BOUNDS,
        ),
    )
    if title:
        layout_kw["title"] = dict(
            text=title,
            font=dict(family=font_family, size=13.5, color="#18201B", weight=600),
            x=0.01,
            y=0.98,
        )
    fig.update_layout(**layout_kw)
    return fig


# ==============================================================================
# 4. REUSABLE UI BLOCKS
# ==============================================================================
def render_ochre_header(title: str, subtitle: str, kpis: list[dict]):
    """Render top header row matching the Ochre template (Title left, 3 rounded KPI cards right).

    Each item in kpis: {"value": str, "label": str}
    """
    arrow_svg = lucide_icon("arrow-up-right", size=14, color="#8C958E")
    cards_html = ""
    for k in kpis:
        cards_html += (
            f'<div class="ochre-kpi-card">'
            f'<span class="ochre-kpi-arrow">{arrow_svg}</span>'
            f'<div class="ochre-kpi-val">{k["value"]}</div>'
            f'<div class="ochre-kpi-lbl">{k["label"]}</div>'
            f'</div>'
        )
    html = (
        f'<div class="ochre-top-row">'
        f'<div class="ochre-title-block">'
        f'<h1 class="ochre-page-title">{title}</h1>'
        f'<p class="ochre-page-subtitle">{subtitle}</p>'
        f'</div>'
        f'<div class="ochre-kpi-strip">{cards_html}</div>'
        f'</div>'
    )
    st.markdown(html, unsafe_allow_html=True)


def render_hero_header(
    title: str = "Smart Urban Traffic Congestion Analysis",
    subtitle: str = "GO-MO Madrid Traffic Big Data Pipeline · Apache Spark 3.5 · Parquet Lake · MongoDB Serving",
    badge_text: str = "2024 Madrid Network Baseline",
    status_text: str = "166.3M Observations Processed",
):
    """Render top hero header block."""
    db_icon = lucide_icon("database", size=13, color="#244736")
    html = f"""
    <div class="dashboard-header-container">
        <div class="dashboard-badge-bar">
            <span class="system-tag"><span class="status-indicator"></span>{status_text}</span>
            <span class="system-tag">{db_icon}{badge_text}</span>
        </div>
        <h1 class="dashboard-title">{title}</h1>
        <p class="dashboard-subtitle">{subtitle}</p>
    </div>
    """
    st.markdown(html, unsafe_allow_html=True)


def render_section_title(title: str, subtitle: str = None, icon_name: str = "bar-chart-2"):
    """Render section title with Lucide icon and subtitle."""
    icon_svg = lucide_icon(icon_name, size=18, color="#244736")
    st.markdown(f'<div class="section-header">{icon_svg}<span>{title}</span></div>', unsafe_allow_html=True)
    if subtitle:
        st.markdown(f'<div class="section-subtitle">{subtitle}</div>', unsafe_allow_html=True)


def render_chart_description(text: str, title: str = "What this chart shows"):
    """Render a brief, informative description directly under a graph."""
    st.markdown(
        f'<div class="chart-desc"><strong>{title}:</strong> {text}</div>',
        unsafe_allow_html=True,
    )


def render_callout(text: str, kind: str = "note", icon_name: str = None):
    """Render a clean information callout."""
    if not icon_name:
        icon_name = "alert-triangle" if kind == "alert" else "info"
    color = "#B91C1C" if kind == "alert" else "#244736"
    icon_svg = lucide_icon(icon_name, size=16, color=color)
    st.markdown(
        f'<div class="custom-callout callout-{kind}">{icon_svg}<div>{text}</div></div>',
        unsafe_allow_html=True,
    )


def render_bento_allocation_card(
    title: str,
    subtitle: str,
    pill_text: str,
    segments: list[dict],
    side_kpis: list[dict],
):
    """Render the Ochre 'Where Network Traffic Sits' proportional block card.

    segments: [{"pct": float, "label": str, "bg": str, "fg": str}]
    side_kpis: [{"value": str, "label": str}]
    """
    arrow_svg = lucide_icon("arrow-up-right", size=14, color="#2E3A32")
    blocks_html = ""
    for seg in segments:
        flex_w = max(seg["pct"], 10.0)
        blocks_html += (
            f'<div class="alloc-block" style="flex:{flex_w} 1 0; background:{seg["bg"]}; color:{seg["fg"]};">'
            f'<div class="alloc-pct">{seg["pct"]:.1f}%</div>'
            f'<div class="alloc-name">{seg["label"]}</div>'
            f'</div>'
        )
    side_html = ""
    for sk in side_kpis:
        side_html += (
            f'<div>'
            f'<div class="alloc-side-val">{sk["value"]}</div>'
            f'<div class="alloc-side-lbl">{sk["label"]}</div>'
            f'</div>'
        )
    html = (
        f'<div class="bento-card">'
        f'<div class="bento-card-header">'
        f'<div><div class="bento-card-title">{title}</div><div class="bento-card-sub">{subtitle}</div></div>'
        f'<div style="display:flex; gap:8px; align-items:center;">'
        f'<span class="bento-pill-btn">{pill_text}</span>'
        f'<span class="bento-circle-btn">{arrow_svg}</span>'
        f'</div></div>'
        f'<div class="alloc-layout">'
        f'<div class="alloc-bars">{blocks_html}</div>'
        f'<div class="alloc-side-kpis">{side_html}</div>'
        f'</div></div>'
    )
    st.markdown(html, unsafe_allow_html=True)


def render_bento_goals_card(title: str, subtitle: str, goals: list[dict]):
    """Render the Ochre 'Corridor & SLA Targets' vertical pill-bar progress card.

    goals: [{"label": str, "pct": float, "bg": str, "fg": str}]
    """
    arrow_svg = lucide_icon("arrow-up-right", size=14, color="#2E3A32")
    cols_html = ""
    for g in goals:
        pct_clamped = max(18.0, min(95.0, float(g["pct"])))
        cols_html += (
            f'<div class="goal-track">'
            f'<div class="goal-title">{g["label"]}</div>'
            f'<div class="goal-fill" style="height:{pct_clamped:.0f}%; background:{g["bg"]}; color:{g["fg"]};">'
            f'{g["pct"]:.0f}%'
            f'</div></div>'
        )
    html = (
        f'<div class="bento-card">'
        f'<div class="bento-card-header">'
        f'<div><div class="bento-card-title">{title}</div><div class="bento-card-sub">{subtitle}</div></div>'
        f'<span class="bento-circle-btn">{arrow_svg}</span>'
        f'</div>'
        f'<div class="goals-grid">{cols_html}</div>'
        f'</div>'
    )
    st.markdown(html, unsafe_allow_html=True)


def render_bento_month_grid(title: str, subtitle: str, tiles: list[dict]):
    """Render the Ochre 4x3 'Month by Month' heatmap tile card.

    tiles: [{"month": str, "val": str, "bg": str, "fg": str}]
    """
    arrow_svg = lucide_icon("arrow-up-right", size=14, color="#2E3A32")
    tiles_html = ""
    for t in tiles:
        tiles_html += (
            f'<div class="month-tile" style="background:{t["bg"]}; color:{t["fg"]};">'
            f'<div class="month-tile-val">{t["val"]}</div>'
            f'<div class="month-tile-lbl">{t["month"]}</div>'
            f'</div>'
        )
    html = (
        f'<div class="bento-card">'
        f'<div class="bento-card-header">'
        f'<div><div class="bento-card-title">{title}</div><div class="bento-card-sub">{subtitle}</div></div>'
        f'<span class="bento-circle-btn">{arrow_svg}</span>'
        f'</div>'
        f'<div class="month-grid">{tiles_html}</div>'
        f'</div>'
    )
    st.markdown(html, unsafe_allow_html=True)


def render_bento_activity_strip(title: str, subtitle: str, items: list[dict]):
    """Render the Ochre 4-column 'Recent Network Highlights' divider strip.

    items: [{"direction": "up"|"down", "value": str, "label": str}]
    """
    cols_html = ""
    for item in items:
        icon_name = "arrow-up-right" if item.get("direction", "up") == "up" else "arrow-down-left"
        icon_svg = lucide_icon(icon_name, size=13, color="#244736")
        cols_html += (
            f'<div class="activity-col">'
            f'<span class="activity-badge">{icon_svg}</span>'
            f'<div>'
            f'<div class="activity-val">{item["value"]}</div>'
            f'<div class="activity-lbl">{item["label"]}</div>'
            f'</div></div>'
        )
    html = (
        f'<div class="bento-card">'
        f'<div class="bento-card-header">'
        f'<div><div class="bento-card-title">{title}</div><div class="bento-card-sub">{subtitle}</div></div>'
        f'</div>'
        f'<div class="activity-strip">{cols_html}</div>'
        f'</div>'
    )
    st.markdown(html, unsafe_allow_html=True)
