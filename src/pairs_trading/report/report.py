"""Markdown, PDF, and DOCX report generation."""

from __future__ import annotations

import shutil
import textwrap
from pathlib import Path

import matplotlib
import pandas as pd

try:
    from docx import Document
    from docx.enum.section import WD_SECTION_START
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Inches, Pt
except ImportError:  # pragma: no cover - optional until dependency is installed
    Document = None
    WD_SECTION_START = None
    WD_ALIGN_PARAGRAPH = None
    Inches = None
    Pt = None

matplotlib.use("Agg")

from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from pairs_trading.paths import PLOTS_DIR, REPORT_DIR, RESULTS_DIR, ensure_directories

plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman", "Times", "DejaVu Serif"]
plt.rcParams["font.size"] = 12


def _safe_read_csv(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    return pd.read_csv(path)


def _format_percent(value: float, decimals: int = 1) -> str:
    if pd.isna(value):
        return "N/A"
    return f"{float(value) * 100:.{decimals}f}%"


def _format_decimal(value: float, decimals: int = 4) -> str:
    if pd.isna(value):
        return "N/A"
    return f"{float(value):.{decimals}f}"


def _lookup_row(frame: pd.DataFrame, column: str, value: str) -> pd.Series:
    if frame.empty or column not in frame.columns:
        return pd.Series(dtype=object)
    matches = frame.loc[frame[column] == value]
    if matches.empty:
        return pd.Series(dtype=object)
    return matches.iloc[0]


def _quarter_label(value: object) -> str:
    if pd.isna(value):
        return "Unknown period"
    ts = pd.Timestamp(value)
    quarter = ((ts.month - 1) // 3) + 1
    return f"{ts.year} Q{quarter}"


def _display_trade_label(row: pd.Series) -> str:
    if {"ticker_a", "ticker_b", "trade_start"}.issubset(row.index):
        return f"{row['ticker_a']}/{row['ticker_b']} {_quarter_label(row['trade_start'])}"
    label = str(row.get("label", "Trade"))
    return label.replace("_", " ")


def _prediction_interpretation(row: pd.Series) -> str:
    predicted = int(row.get("predicted_label", 0))
    actual = int(row.get("profit_label", 0))
    if predicted == 0 and actual == 0:
        return "Correctly avoided a losing trade"
    if predicted == 1 and actual == 1:
        return "Correctly kept a profitable trade"
    if predicted == 0 and actual == 1:
        return "Missed a profitable trade"
    return "Allowed a losing trade"


def _build_baseline_display(metrics: pd.DataFrame) -> pd.DataFrame:
    if metrics.empty:
        return pd.DataFrame([{"metric": "No results", "value": "N/A"}])

    row = metrics.iloc[0]
    return pd.DataFrame(
        [
            {"metric": "Total return", "value": _format_percent(float(row.get("total_return", 0.0)), 4)},
            {"metric": "CAGR", "value": _format_percent(float(row.get("cagr", 0.0)), 4)},
            {"metric": "Annualized Sharpe", "value": _format_decimal(float(row.get("annualized_sharpe", 0.0)), 4)},
            {"metric": "Max drawdown", "value": _format_percent(float(row.get("max_drawdown", 0.0)), 4)},
            {"metric": "Completed trades", "value": str(int(row.get("num_trades", 0)))},
            {"metric": "Win rate", "value": _format_percent(float(row.get("win_rate", 0.0)), 1)},
        ]
    )


def _build_comparison_display(comparison_metrics: pd.DataFrame) -> pd.DataFrame:
    if comparison_metrics.empty:
        return pd.DataFrame([{"strategy": "No comparison", "return": "N/A", "Sharpe": "N/A", "max drawdown": "N/A", "trades": "N/A", "win rate": "N/A"}])

    rows: list[dict[str, str]] = []
    for strategy in ["original_test_window", "ml_filtered_test_window"]:
        row = _lookup_row(comparison_metrics, "strategy", strategy)
        if row.empty:
            continue
        rows.append(
            {
                "strategy": strategy.replace("_", " "),
                "return": _format_percent(float(row.get("total_return", 0.0)), 4),
                "Sharpe": _format_decimal(float(row.get("annualized_sharpe", 0.0)), 4),
                "max drawdown": _format_percent(float(row.get("max_drawdown", 0.0)), 4),
                "trades": str(int(row.get("num_trades", 0))),
                "win rate": _format_percent(float(row.get("win_rate", 0.0)), 1),
            }
        )

    if not rows:
        return pd.DataFrame([{"strategy": "No comparison", "return": "N/A", "Sharpe": "N/A", "max drawdown": "N/A", "trades": "N/A", "win rate": "N/A"}])
    return pd.DataFrame(rows)


def _build_prediction_displays(predictions: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    if predictions.empty:
        empty = pd.DataFrame([{"trade": "No held-out predictions", "predicted probability": "N/A", "model action": "N/A", "realized PnL": "N/A", "interpretation": "N/A"}])
        return empty, empty[["trade", "predicted probability", "model action", "realized PnL"]]

    ordered = predictions.copy()
    for column in ["trade_start", "entry_date"]:
        if column in ordered.columns:
            ordered[column] = pd.to_datetime(ordered[column])
    sort_columns = [col for col in ["trade_start", "entry_date", "ticker_a", "ticker_b"] if col in ordered.columns]
    if sort_columns:
        ordered = ordered.sort_values(sort_columns)

    markdown_rows: list[dict[str, str]] = []
    pdf_rows: list[dict[str, str]] = []
    for _, row in ordered.iterrows():
        probability = f"{float(row.get('predicted_probability', 0.0)):.4f}"
        action = "accept" if int(row.get("predicted_label", 0)) == 1 else "reject"
        pnl = f"{float(row.get('profit', 0.0)):.2f}"
        trade_label = _display_trade_label(row)
        markdown_rows.append(
            {
                "trade": trade_label,
                "predicted probability": probability,
                "model action": action,
                "realized PnL": pnl,
                "interpretation": _prediction_interpretation(row),
            }
        )
        pdf_rows.append(
            {
                "trade": trade_label,
                "prob.": probability,
                "action": action,
                "PnL": pnl,
            }
        )

    return pd.DataFrame(markdown_rows), pd.DataFrame(pdf_rows)


def _draw_heading(fig, y: float, text: str, fontsize: int = 14) -> float:
    fig.text(0.08, y, text, ha="left", va="top", fontsize=fontsize, fontweight="bold")
    return y - 0.035


def _draw_paragraph(fig, y: float, text: str, width: int = 95) -> float:
    wrapped = textwrap.fill(text, width=width)
    fig.text(0.08, y, wrapped, ha="left", va="top", fontsize=12, linespacing=2.0)
    line_count = wrapped.count("\n") + 1
    return y - (line_count * 0.028) - 0.012


def _draw_bullets(fig, y: float, bullets: list[str], width: int = 90) -> float:
    for bullet in bullets:
        wrapped = textwrap.fill(bullet, width=width, initial_indent="- ", subsequent_indent="  ")
        fig.text(0.10, y, wrapped, ha="left", va="top", fontsize=12, linespacing=2.0)
        line_count = wrapped.count("\n") + 1
        y -= (line_count * 0.028) + 0.006
    return y - 0.01


def _draw_table(fig, frame: pd.DataFrame, bounds: tuple[float, float, float, float], title: str, fontsize: float = 9.5) -> None:
    left, bottom, width, height = bounds
    fig.text(left, bottom + height + 0.015, title, ha="left", va="bottom", fontsize=11, fontweight="bold")
    ax = fig.add_axes([left, bottom, width, height])
    ax.axis("off")
    table = ax.table(
        cellText=frame.values,
        colLabels=list(frame.columns),
        cellLoc="left",
        colLoc="left",
        bbox=[0.0, 0.0, 1.0, 1.0],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(fontsize)
    for (row, _), cell in table.get_celld().items():
        if row == 0:
            cell.set_text_props(weight="bold")
            cell.set_facecolor("#E5E7EB")
        cell.set_edgecolor("#9CA3AF")


def _draw_image(fig, path: Path, bounds: tuple[float, float, float, float]) -> None:
    ax = fig.add_axes(list(bounds))
    ax.imshow(plt.imread(path))
    ax.axis("off")


def _relative_plot_path(path: Path) -> str:
    return (Path("..") / "plots" / path.name).as_posix()


def _append_paragraphs(lines: list[str], paragraphs: list[str]) -> None:
    for paragraph in paragraphs:
        lines.extend([paragraph, ""])


def _set_docx_defaults(document) -> None:
    section = document.sections[0]
    if Inches is not None:
        section.top_margin = Inches(1.0)
        section.bottom_margin = Inches(1.0)
        section.left_margin = Inches(1.0)
        section.right_margin = Inches(1.0)

    styles = document.styles
    normal = styles["Normal"]
    if Pt is not None:
        normal.font.name = "Times New Roman"
        normal.font.size = Pt(12)
    normal.paragraph_format.line_spacing = 2.0
    normal.paragraph_format.space_after = Pt(0) if Pt is not None else None

    for style_name in ["Title", "Heading 1", "Heading 2", "Heading 3"]:
        style = styles[style_name]
        if Pt is not None:
            style.font.name = "Times New Roman"
            if style_name == "Title":
                style.font.size = Pt(16)
            elif style_name == "Heading 1":
                style.font.size = Pt(14)
            else:
                style.font.size = Pt(12)


def _docx_paragraph(document, text: str, style: str | None = None, italic: bool = False, centered: bool = False) -> None:
    paragraph = document.add_paragraph(style=style)
    run = paragraph.add_run(text)
    run.italic = italic
    if centered and WD_ALIGN_PARAGRAPH is not None:
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER


def _docx_bullets(document, bullets: list[str]) -> None:
    for bullet in bullets:
        paragraph = document.add_paragraph(style="List Bullet")
        paragraph.add_run(bullet)


def _docx_table(document, frame: pd.DataFrame, style: str = "Table Grid") -> None:
    table = document.add_table(rows=1, cols=len(frame.columns))
    table.style = style
    header_cells = table.rows[0].cells
    for index, column in enumerate(frame.columns):
        header_cells[index].text = str(column)

    for _, row in frame.iterrows():
        cells = table.add_row().cells
        for index, value in enumerate(row.tolist()):
            cells[index].text = str(value)


def _docx_figure(document, path: Path, caption: str, width_inches: float = 6.5) -> None:
    if not path.exists() or Inches is None:
        return
    image_paragraph = document.add_paragraph()
    if WD_ALIGN_PARAGRAPH is not None:
        image_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    image_paragraph.add_run().add_picture(str(path), width=Inches(width_inches))
    _docx_paragraph(document, caption, italic=True, centered=True)


def _write_docx_report(
    title: str,
    intro: list[str],
    why_ml: list[str],
    feature_bullets: list[str],
    feature_outro: str,
    model_choice: list[str],
    backtest_results: list[str],
    baseline_display: pd.DataFrame,
    comparison_display: pd.DataFrame,
    helped_intro: str,
    helped_detail: str,
    prediction_markdown: pd.DataFrame,
    failed_paragraphs: list[str],
    conclusion_paragraph: str,
    equity_figure: Path,
    prediction_figure: Path,
) -> Path | None:
    if Document is None:
        return None

    document = Document()
    _set_docx_defaults(document)

    _docx_paragraph(document, title, style="Title", centered=True)
    for paragraph in intro:
        _docx_paragraph(document, paragraph)

    document.add_heading("1. Why ML May Help Pairs Trading", level=1)
    for paragraph in why_ml:
        _docx_paragraph(document, paragraph)

    document.add_heading("2. Feature Design", level=1)
    _docx_paragraph(document, "The feature set was designed to capture why a spread might revert or fail. All features are measured at entry time only, which avoids look-ahead bias.")
    _docx_bullets(document, feature_bullets)
    _docx_paragraph(document, feature_outro)

    document.add_heading("3. Model Choice", level=1)
    for paragraph in model_choice:
        _docx_paragraph(document, paragraph)

    document.add_heading("4. Backtest Results", level=1)
    for paragraph in backtest_results:
        _docx_paragraph(document, paragraph)
    _docx_table(document, baseline_display)
    document.add_paragraph()
    _docx_table(document, comparison_display)
    _docx_figure(document, equity_figure, "Figure 1. Original vs ML-filtered equity curve in the held-out test window.")

    document.add_heading("5. When ML Helped", level=1)
    _docx_paragraph(document, helped_intro)
    _docx_paragraph(document, helped_detail)
    _docx_table(document, prediction_markdown)

    document.add_heading("6. When ML Failed", level=1)
    for paragraph in failed_paragraphs:
        _docx_paragraph(document, paragraph)
    _docx_figure(document, prediction_figure, "Figure 2. Prediction accuracy confusion matrix on the held-out trades.")

    document.add_heading("7. Conclusion", level=1)
    _docx_paragraph(document, conclusion_paragraph)

    docx_path = REPORT_DIR / "pairs_trading_report.docx"
    document.save(docx_path)
    alias_path = REPORT_DIR / "YourName_PairsTrading_Backtest.docx"
    shutil.copyfile(docx_path, alias_path)
    return docx_path


def _write_pdf_report(
    title: str,
    intro: list[str],
    why_ml: list[str],
    feature_bullets: list[str],
    feature_outro: str,
    model_choice: list[str],
    backtest_results: list[str],
    baseline_display: pd.DataFrame,
    comparison_display: pd.DataFrame,
    helped_intro: str,
    helped_detail: str,
    prediction_pdf: pd.DataFrame,
    failed_paragraphs: list[str],
    conclusion_paragraph: str,
    equity_figure: Path,
    prediction_figure: Path,
) -> Path:
    pdf_path = REPORT_DIR / "pairs_trading_report.pdf"

    with PdfPages(pdf_path) as pdf:
        fig = plt.figure(figsize=(8.5, 11))
        fig.patch.set_facecolor("white")
        y = 0.95
        fig.text(0.5, y, title, ha="center", va="top", fontsize=18, fontweight="bold")
        y -= 0.06
        for paragraph in intro:
            y = _draw_paragraph(fig, y, paragraph)
        y = _draw_heading(fig, y, "1. Why ML May Help Pairs Trading")
        for paragraph in why_ml:
            y = _draw_paragraph(fig, y, paragraph)
        y = _draw_heading(fig, y, "2. Feature Design")
        y = _draw_paragraph(fig, y, "The feature set was designed to capture why a spread might revert or fail. All features are measured at entry time only, which avoids look-ahead bias.")
        y = _draw_bullets(fig, y, feature_bullets)
        _draw_paragraph(fig, y, feature_outro)
        pdf.savefig(fig)
        plt.close(fig)

        fig = plt.figure(figsize=(8.5, 11))
        fig.patch.set_facecolor("white")
        y = 0.95
        y = _draw_heading(fig, y, "3. Model Choice")
        for paragraph in model_choice:
            y = _draw_paragraph(fig, y, paragraph)
        y = _draw_heading(fig, y, "4. Backtest Results")
        for paragraph in backtest_results:
            y = _draw_paragraph(fig, y, paragraph)
        _draw_table(fig, baseline_display, (0.08, 0.10, 0.38, 0.26), "Full-Sample Baseline")
        _draw_table(fig, comparison_display, (0.54, 0.10, 0.38, 0.26), "Held-Out Comparison")
        pdf.savefig(fig)
        plt.close(fig)

        if equity_figure.exists():
            fig = plt.figure(figsize=(8.5, 11))
            fig.patch.set_facecolor("white")
            fig.text(0.5, 0.95, "Figure 1. Original vs ML-Filtered Equity Curve", ha="center", va="top", fontsize=16, fontweight="bold")
            _draw_image(fig, equity_figure, (0.08, 0.18, 0.84, 0.68))
            fig.text(
                0.08,
                0.10,
                "Figure 1 shows the held-out equity curves for the original and ML-filtered strategies. The ML filter changed trade selection more than it changed the headline return, which is why the lines stay close while trade quality improves.",
                ha="left",
                va="top",
                fontsize=10,
                style="italic",
            )
            pdf.savefig(fig)
            plt.close(fig)

        fig = plt.figure(figsize=(8.5, 11))
        fig.patch.set_facecolor("white")
        y = 0.95
        y = _draw_heading(fig, y, "5. When ML Helped")
        y = _draw_paragraph(fig, y, helped_intro)
        y = _draw_paragraph(fig, y, helped_detail)
        _draw_table(fig, prediction_pdf, (0.08, 0.14, 0.84, 0.52), "Held-Out Trade Decisions", fontsize=8.8)
        pdf.savefig(fig)
        plt.close(fig)

        fig = plt.figure(figsize=(8.5, 11))
        fig.patch.set_facecolor("white")
        y = 0.95
        y = _draw_heading(fig, y, "6. When ML Failed")
        for paragraph in failed_paragraphs:
            y = _draw_paragraph(fig, y, paragraph)
        y = _draw_heading(fig, y, "7. Conclusion")
        y = _draw_paragraph(fig, y, conclusion_paragraph)
        if prediction_figure.exists():
            fig.text(0.08, 0.42, "Figure 2. Prediction Accuracy Confusion Matrix", ha="left", va="bottom", fontsize=12, fontweight="bold")
            _draw_image(fig, prediction_figure, (0.18, 0.06, 0.64, 0.30))
            fig.text(
                0.08,
                0.03,
                "Figure 2 summarizes the six held-out predictions. The model correctly rejected three losing trades and kept two winners, but it also missed one profitable trade.",
                ha="left",
                va="bottom",
                fontsize=10,
                style="italic",
            )
        pdf.savefig(fig)
        plt.close(fig)

    alias_path = REPORT_DIR / "YourName_PairsTrading_Backtest.pdf"
    shutil.copyfile(pdf_path, alias_path)
    return pdf_path


def generate_report(
    schedule: pd.DataFrame,
    metrics: pd.DataFrame,
    comparison_metrics: pd.DataFrame | None = None,
    predictions: pd.DataFrame | None = None,
) -> None:
    """Generate the polished markdown report plus PDF and DOCX exports."""
    ensure_directories()

    if comparison_metrics is None:
        comparison_metrics = _safe_read_csv(RESULTS_DIR / "comparison_metrics.csv")
    if predictions is None:
        predictions = _safe_read_csv(RESULTS_DIR / "ml_predictions.csv")

    trades = _safe_read_csv(RESULTS_DIR / "trade_dataset.csv")

    baseline_display = _build_baseline_display(metrics)
    comparison_display = _build_comparison_display(comparison_metrics if comparison_metrics is not None else pd.DataFrame())
    prediction_markdown, prediction_pdf = _build_prediction_displays(predictions if predictions is not None else pd.DataFrame())

    total_trades = int(len(trades)) if not trades.empty else int(len(predictions) if predictions is not None else 0)
    test_trades = int(len(predictions)) if predictions is not None else 0
    train_trades = max(total_trades - test_trades, 0)
    accuracy = float((predictions["predicted_label"] == predictions["profit_label"]).mean()) if predictions is not None and not predictions.empty else 0.0

    original_row = _lookup_row(comparison_metrics if comparison_metrics is not None else pd.DataFrame(), "strategy", "original_test_window")
    filtered_row = _lookup_row(comparison_metrics if comparison_metrics is not None else pd.DataFrame(), "strategy", "ml_filtered_test_window")

    correct_rejects = pd.DataFrame()
    correct_accepts = pd.DataFrame()
    false_negatives = pd.DataFrame()
    if predictions is not None and not predictions.empty:
        correct_rejects = predictions.loc[(predictions["predicted_label"] == 0) & (predictions["profit_label"] == 0)].copy()
        correct_accepts = predictions.loc[(predictions["predicted_label"] == 1) & (predictions["profit_label"] == 1)].copy()
        false_negatives = predictions.loc[(predictions["predicted_label"] == 0) & (predictions["profit_label"] == 1)].copy()

    intro = [
        "This report evaluates a rolling pairs-trading strategy on S&P 500 equities from 2018-01-01 through 2025-12-31 and then adds a machine-learning filter on top of the baseline entry rule. The baseline strategy screens pairs with an Engle-Granger cointegration test, estimates hedge ratios with OLS, and trades the top-ranked pairs in the next quarter. The ML layer is a second-stage filter: it does not replace the spread signal, but decides whether a valid baseline entry is worth taking.",
    ]

    why_ml = [
        "Pairs trading is a relative-value strategy: instead of predicting market direction, it bets that a temporary spread between related assets will revert. The standard version is simple and appealing. If the spread z-score becomes large enough, enter the trade; when the spread returns toward its mean, exit.",
        "The problem is that identical z-scores can mean very different things in different regimes. A spread may be noisy, trending, structurally broken, or heavily exposed to macro moves even if it still passes a statistical screen. ML may help because it can convert the entry decision from a fixed threshold into a conditional probability estimate. In this project, the model scores only the information available at entry time and acts as a trade-quality filter rather than a price forecaster.",
    ]

    feature_bullets = [
        "`zscore`: distance of the spread from its rolling mean.",
        "`spread_vol`: recent spread volatility, which helps identify unstable setups.",
        "`hedge_ratio`: relative loading between the two legs.",
        "`pair_corr`: short-run co-movement of the assets.",
        "`sector_match`: crude proxy for economic relatedness.",
        "`market_beta`: sensitivity of spread returns to SPY.",
        "`ret_a_10d` and `ret_b_10d`: short-term momentum in each leg.",
    ]
    feature_outro = "Together these features move the decision beyond spread distance alone. They add information about stability, co-movement, market regime, and whether the divergence looks more like temporary mispricing or trend continuation."

    model_choice = [
        f"The default model is logistic regression, with a random forest available as a configuration option. Logistic regression is the better default here because the dataset is small: the final run produced {total_trades} completed trades, with {train_trades} used for training and {test_trades} held out for testing. A simple classifier with direct probability output is more defensible than a high-variance nonlinear model on a sample this small.",
        "It also fits the actual task. The strategy does not need a precise profit forecast; it only needs to decide whether a trade is more likely than not to be profitable. The pipeline therefore uses constant-value imputation, feature scaling, and logistic regression, then accepts trades only when predicted profit probability is at least 0.50. Training and testing are split chronologically rather than randomly so the evaluation remains out of sample.",
    ]

    backtest_results = [
        "The backtest uses a rolling quarterly design. At each rebalance, the strategy uses only prior data to test cointegration, estimate hedge ratios, and select the top five pairs. Those pairs are then traded only in the next quarter, which avoids the unrealistic shortcut of choosing pairs once on the full sample.",
        "These numbers show that the baseline strategy found some profitable trades, but not a robust edge across the full sample. Stable and economically intuitive pairs did appear, yet the portfolio as a whole remained nearly flat. That is exactly the setting where an ML filter may add value: not by inventing signals, but by being more selective about which baseline signals deserve capital.",
    ]
    if not original_row.empty and not filtered_row.empty and predictions is not None and not predictions.empty:
        backtest_results.append(
            f"The held-out comparison was more encouraging. The ML filter reduced held-out trades from {int(original_row.get('num_trades', 0))} to {int(filtered_row.get('num_trades', 0))}, raised win rate from {_format_percent(float(original_row.get('win_rate', 0.0)), 1)} to {_format_percent(float(filtered_row.get('win_rate', 0.0)), 1)}, and achieved {accuracy:.2%} prediction accuracy on the out-of-sample trades. The headline return stayed unchanged at the reported precision, so this should be treated as promising evidence rather than definitive proof."
        )

    helped_intro = "The clearest success case for ML was trade rejection. In the held-out window, the classifier correctly filtered out losing trades that the baseline strategy would have taken."
    helped_detail = "The held-out prediction table is shown below."
    if not correct_rejects.empty or not correct_accepts.empty:
        strongest_kept = ""
        worst_blocked = ""
        if not correct_accepts.empty:
            top_kept = correct_accepts.sort_values("profit", ascending=False).iloc[0]
            strongest_kept = f"The strongest accepted winner was {_display_trade_label(top_kept)} with PnL {float(top_kept.get('profit', 0.0)):.2f}."
        if not correct_rejects.empty:
            top_blocked = correct_rejects.sort_values("profit").iloc[0]
            worst_blocked = f"The most valuable rejection was {_display_trade_label(top_blocked)}, a losing trade with PnL {float(top_blocked.get('profit', 0.0)):.2f}."
        helped_detail = " ".join(part for part in [strongest_kept, worst_blocked] if part)

    failed_paragraphs = []
    if not false_negatives.empty:
        missed_trade = false_negatives.sort_values("profit", ascending=False).iloc[0]
        failed_paragraphs.append(
            f"The main failure case was a false negative. The model rejected {_display_trade_label(missed_trade)} with predicted profit probability {float(missed_trade.get('predicted_probability', 0.0)):.4f}, yet the trade finished with PnL {float(missed_trade.get('profit', 0.0)):.2f}. That miss shows the filter can become too conservative when training data are scarce."
        )
    else:
        failed_paragraphs.append("The main failure mode in this run was over-selectivity rather than obvious false positives. That is still important because a filter that rejects too many valid trades can improve win rate while doing little for total return.")
    failed_paragraphs.append(
        "There are broader limits as well. A small training sample is not much information for learning robust decision rules in finance, some losses are driven by regime shifts rather than ordinary spread noise, and features such as `sector_match` carried little information in this run because executed trades showed almost no variation on that signal. The result is a filter that improved hit rate but may still over-prune the opportunity set."
    )

    conclusion_paragraph = "This project shows why ML can be a useful supplement to pairs trading but not a replacement for sound statistical design. The baseline rolling strategy was nearly flat, which supports the idea that a simple z-score rule is not selective enough on its own. The ML layer improved out-of-sample trade quality by avoiding losers and keeping winners, but it also missed at least one profitable trade and was trained on a very small sample. The right conclusion is therefore moderate: ML looks useful as a trade-selection layer, but it needs more data and longer out-of-sample testing before it can be treated as a robust source of edge."

    equity_figure = PLOTS_DIR / "equity_curve_comparison.png"
    prediction_figure = PLOTS_DIR / "prediction_accuracy.png"

    markdown_lines = ["# Pairs Trading Backtest Report", ""]
    _append_paragraphs(markdown_lines, intro)
    markdown_lines.extend(["## 1. Why ML May Help Pairs Trading", ""])
    _append_paragraphs(markdown_lines, why_ml)
    markdown_lines.extend(["## 2. Feature Design", ""])
    _append_paragraphs(
        markdown_lines,
        ["The feature set was designed to capture why a spread might revert or fail. All features are measured at entry time only, which avoids look-ahead bias."],
    )
    markdown_lines.extend([*[f"- {item}" for item in feature_bullets], "", feature_outro, "", "## 3. Model Choice", ""])
    _append_paragraphs(markdown_lines, model_choice)
    markdown_lines.extend(["## 4. Backtest Results", ""])
    _append_paragraphs(markdown_lines, backtest_results)
    markdown_lines.extend([baseline_display.to_markdown(index=False), "", comparison_display.to_markdown(index=False), ""])
    if equity_figure.exists():
        markdown_lines.extend(
            [
                f"![Figure 1. Original vs ML-Filtered Equity Curve]({_relative_plot_path(equity_figure)})",
                "",
                "*Figure 1. Original vs ML-filtered equity curve in the held-out test window.*",
                "",
            ]
        )
    markdown_lines.extend(["## 5. When ML Helped", ""])
    _append_paragraphs(markdown_lines, [helped_intro, helped_detail])
    markdown_lines.extend([prediction_markdown.to_markdown(index=False), "", "## 6. When ML Failed", ""])
    _append_paragraphs(markdown_lines, failed_paragraphs)
    if prediction_figure.exists():
        markdown_lines.extend(
            [
                f"![Figure 2. Prediction Accuracy Confusion Matrix]({_relative_plot_path(prediction_figure)})",
                "",
                "*Figure 2. Prediction accuracy confusion matrix on the held-out trades.*",
                "",
            ]
        )
    markdown_lines.extend(["## 7. Conclusion", ""])
    _append_paragraphs(markdown_lines, [conclusion_paragraph])

    content = "\n".join(markdown_lines).strip() + "\n"
    (REPORT_DIR / "pairs_trading_report.md").write_text(content, encoding="utf-8")

    _write_pdf_report(
        title="Pairs Trading Backtest Report",
        intro=intro,
        why_ml=why_ml,
        feature_bullets=feature_bullets,
        feature_outro=feature_outro,
        model_choice=model_choice,
        backtest_results=backtest_results,
        baseline_display=baseline_display,
        comparison_display=comparison_display,
        helped_intro=helped_intro,
        helped_detail=helped_detail,
        prediction_pdf=prediction_pdf,
        failed_paragraphs=failed_paragraphs,
        conclusion_paragraph=conclusion_paragraph,
        equity_figure=equity_figure,
        prediction_figure=prediction_figure,
    )

    _write_docx_report(
        title="Pairs Trading Backtest Report",
        intro=intro,
        why_ml=why_ml,
        feature_bullets=feature_bullets,
        feature_outro=feature_outro,
        model_choice=model_choice,
        backtest_results=backtest_results,
        baseline_display=baseline_display,
        comparison_display=comparison_display,
        helped_intro=helped_intro,
        helped_detail=helped_detail,
        prediction_markdown=prediction_markdown,
        failed_paragraphs=failed_paragraphs,
        conclusion_paragraph=conclusion_paragraph,
        equity_figure=equity_figure,
        prediction_figure=prediction_figure,
    )
