import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import sys
import re
import json
import html as html_lib
import traceback
import numpy as np
import torch
from PyQt6.QtWidgets import (
    QApplication, QWidget, QComboBox, QTextEdit, QPushButton,
    QVBoxLayout, QHBoxLayout, QScrollArea, QLabel,
    QProgressBar, QFrame, QTabWidget,
)
from PyQt6.QtCore import QThread, pyqtSignal
from transformers import AutoTokenizer, AutoModelForSequenceClassification


def get_base_dir():
    if getattr(sys, "frozen", False):
        return os.path.dirname(sys.executable)
    return os.path.dirname(os.path.abspath(__file__))


IS_FROZEN = getattr(sys, "frozen", False)
if IS_FROZEN:
    MODEL_DIR = os.path.join(get_base_dir(), "model")
else:
    MODEL_DIR = os.path.join(get_base_dir(), "propaganda_classifier", "final")

MAX_LENGTH = 256
EXPLAIN_BATCH_SIZE = 16
WORD_MIN_STRENGTH = 0.25   # слова з внеском менше 25% від найсильнішого не підсвічуються

LABEL_DISPLAY_NAMES = {
    "straw_man": "Солом'яне опудало",
    "appeal_to_fear": "Апеляція до страху",
    "fud": "FUD (страх, невпевненість, сумнів)",
    "bandwagon": "Ефект приєднання",
    "whataboutism": "Whataboutism",
    "loaded_language": "Навантажена мова",
    "glittering_generalities": "Блискучі узагальнення",
    "euphoria": "Ейфорія",
    "cherry_picking": "Виборчі факти",
    "cliche": "Кліше",
}

LABEL_COLORS = {
    "straw_man": "#f38ba8",
    "appeal_to_fear": "#fab387",
    "fud": "#f9e2af",
    "bandwagon": "#a6e3a1",
    "whataboutism": "#94e2d5",
    "loaded_language": "#89dceb",
    "glittering_generalities": "#89b4fa",
    "euphoria": "#cba6f7",
    "cherry_picking": "#f5c2e7",
    "cliche": "#eba0ac",
}
DEFAULT_COLOR = "#6c7086"


def split_words(text):
    """Список (start, end, слово) для кожного непробільного фрагмента тексту."""
    return [(m.start(), m.end(), m.group()) for m in re.finditer(r"\S+", text)]


def split_sentences(text):
    """Список (start, end, речення) без крайових пробілів."""
    spans = []
    for m in re.finditer(r"[^.!?…]+[.!?…]*", text):
        s, e = m.start(), m.end()
        chunk = text[s:e]
        s += len(chunk) - len(chunk.lstrip())
        e -= len(chunk) - len(chunk.rstrip())
        if e > s:
            spans.append((s, e, text[s:e]))
    return spans


def build_variant_text(text, start, end):
    """Текст з видаленим фрагментом — без подвійного пробілу на місці видалення."""
    left = text[:start].rstrip(" ")
    right = text[end:].lstrip(" ")
    if left and right:
        return left + " " + right
    return left + right


class AnalysisWorker(QThread):
    finished = pyqtSignal(dict)
    error = pyqtSignal(str)

    def __init__(self, text, model, tokenizer, label_columns, thresholds):
        super().__init__()
        self.text = text
        self.model = model
        self.tokenizer = tokenizer
        self.label_columns = label_columns
        self.thresholds = thresholds

    def run(self):
        try:
            spans = split_sentences(self.text)
            words = split_words(self.text)
            # один прогін: оригінал, потім варіанти без кожного речення, потім без кожного слова
            variant_texts = [build_variant_text(self.text, s, e) for s, e, _ in spans + words]
            all_texts = [self.text] + variant_texts

            all_logits = []
            for i in range(0, len(all_texts), EXPLAIN_BATCH_SIZE):
                batch = all_texts[i:i + EXPLAIN_BATCH_SIZE]
                inputs = self.tokenizer(
                    batch, truncation=True, max_length=MAX_LENGTH,
                    padding=True, return_tensors="pt"
                )
                with torch.no_grad():
                    logits = self.model(**inputs).logits
                all_logits.append(logits.float().numpy())
            all_logits = np.concatenate(all_logits, axis=0)

            baseline_logits = all_logits[0]
            span_logits = all_logits[1:1 + len(spans)]
            word_logits = all_logits[1 + len(spans):]
            baseline_probs = 1 / (1 + np.exp(-baseline_logits))

            label_results = []
            detected_label_indices = []
            for i, name in enumerate(self.label_columns):
                prob = float(baseline_probs[i])
                detected = prob > self.thresholds[name]
                label_results.append((name, prob, detected))
                if detected:
                    detected_label_indices.append(i)
            label_results.sort(key=lambda r: r[1], reverse=True)

            importance = baseline_logits - span_logits        # [речення, класи]
            word_importance = baseline_logits - word_logits   # [слова, класи]

            # Діагностика: числа в консоль
            for idx in detected_label_indices:
                drops = ", ".join(f"{v:+.2f}" for v in importance[:, idx])
                print(f"{self.label_columns[idx]} "
                      f"(p={baseline_probs[idx]:.2f}): падіння логіту по реченнях: {drops}")

            class_importance = {
                self.label_columns[idx]: [float(v) for v in importance[:, idx]]
                for idx in detected_label_indices
            }
            word_class_importance = {
                self.label_columns[idx]: [float(v) for v in word_importance[:, idx]]
                for idx in detected_label_indices
            }

            self.finished.emit({
                "text": self.text,
                "label_results": label_results,
                "spans": [(s, e) for s, e, _ in spans],
                "class_importance": class_importance,
                "word_spans": [(s, e) for s, e, _ in words],
                "word_class_importance": word_class_importance,
            })
        except Exception as e:
            self.error.emit(str(e))


class ManipulationCard(QFrame):
    def __init__(self, name, probability, detected):
        super().__init__()
        self.setObjectName("card_detected" if detected else "card_normal")
        self.setFrameShape(QFrame.Shape.StyledPanel)

        display_name = LABEL_DISPLAY_NAMES.get(name, name)

        layout = QHBoxLayout()
        layout.setContentsMargins(14, 10, 14, 10)

        icon_label = QLabel("⚠️" if detected else "✅")
        icon_label.setFixedWidth(28)
        icon_label.setStyleSheet("font-size: 16px; background: transparent;")

        text_layout = QVBoxLayout()
        name_label = QLabel(display_name)
        name_label.setObjectName("card_title")

        bar = QProgressBar()
        bar.setRange(0, 100)
        bar.setValue(int(probability * 100))
        bar.setTextVisible(True)
        bar.setFormat(f"{probability * 100:.0f}%")
        bar.setObjectName("bar_detected" if detected else "bar_normal")
        bar.setFixedHeight(16)

        text_layout.addWidget(name_label)
        text_layout.addWidget(bar)

        layout.addWidget(icon_label)
        layout.addLayout(text_layout)

        self.setLayout(layout)


class MainWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Детектор маніпуляцій")
        self.resize(1280, 720)
        self._apply_styles()
        self._last_result = None

        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
        self.model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
        self.model.eval()

        with open(f"{MODEL_DIR}/label_columns.json", encoding="utf-8") as f:
            self.label_columns = json.load(f)
        with open(f"{MODEL_DIR}/thresholds.json", encoding="utf-8") as f:
            self.thresholds = json.load(f)

        self._build_ui()

    # -- UI -----------------------------------------------------------------

    def _build_ui(self):
        root_layout = QVBoxLayout()
        root_layout.setContentsMargins(20, 20, 20, 20)
        root_layout.setSpacing(14)

        title = QLabel("Детектор маніпуляцій в тексті")
        title.setObjectName("title")

        self.text_input = QTextEdit()
        self.text_input.setPlaceholderText("Введіть текст для аналізу")
        self.text_input.setFixedHeight(160)

        self.analyze_button = QPushButton("Аналізувати")
        self.analyze_button.clicked.connect(self.on_analyze_clicked)

        self.status_label = QLabel("")
        self.status_label.setObjectName("status")

        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_cards_tab(), "Оцінка по класам")
        self.tabs.addTab(self._build_highlights_tab(), "Підсвітка тексту")

        root_layout.addWidget(title)
        root_layout.addWidget(self.text_input)
        root_layout.addWidget(self.analyze_button)
        root_layout.addWidget(self.status_label)
        root_layout.addWidget(self.tabs)

        self.setLayout(root_layout)

    def _build_cards_tab(self):
        self.results_container = QWidget()
        self.results_layout = QVBoxLayout()
        self.results_layout.setSpacing(8)
        self.results_layout.addStretch()
        self.results_container.setLayout(self.results_layout)

        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setWidget(self.results_container)
        return scroll_area

    def _build_highlights_tab(self):
        tab = QWidget()
        layout = QVBoxLayout()

        row = QHBoxLayout()
        row.addWidget(QLabel("Показати внесок у клас:"))
        self.class_combo = QComboBox()
        self.class_combo.currentIndexChanged.connect(self._on_class_selected)
        row.addWidget(self.class_combo, 1)

        row.addWidget(QLabel("Рівень:"))
        self.level_combo = QComboBox()
        self.level_combo.addItem("Слова", "words")
        self.level_combo.addItem("Речення", "sentences")
        self.level_combo.currentIndexChanged.connect(self._on_class_selected)
        row.addWidget(self.level_combo)

        self.highlight_display = QTextEdit()
        self.highlight_display.setReadOnly(True)

        layout.addLayout(row)
        layout.addWidget(self.highlight_display)
        tab.setLayout(layout)
        return tab

    def _apply_styles(self):
        self.setStyleSheet("""
            QWidget {
                background-color: #1e1e2e;
                color: #cdd6f4;
                font-family: "Segoe UI", "Noto Sans", "DejaVu Sans", sans-serif;
                font-size: 14px;
            }
            QLabel#title {
                font-size: 20px;
                font-weight: bold;
                padding-bottom: 4px;
            }
            QLabel#status {
                color: #a6adc8;
                font-style: italic;
            }
            QTextEdit {
                background-color: #313244;
                border: 1px solid #45475a;
                border-radius: 8px;
                padding: 8px;
            }
            QPushButton {
                background-color: #89b4fa;
                color: #1e1e2e;
                border-radius: 8px;
                padding: 10px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #74a8f7;
            }
            QPushButton:disabled {
                background-color: #45475a;
                color: #7f849c;
            }
            QScrollArea {
                border: none;
            }
            QTabWidget::pane {
                border: 1px solid #45475a;
                border-radius: 8px;
                top: -1px;
            }
            QTabBar::tab {
                background: #313244;
                color: #cdd6f4;
                padding: 8px 16px;
                border-top-left-radius: 6px;
                border-top-right-radius: 6px;
            }
            QTabBar::tab:selected {
                background: #45475a;
                font-weight: bold;
            }
            QFrame#card_normal {
                background-color: #313244;
                border: 1px solid #45475a;
                border-radius: 8px;
            }
            QFrame#card_detected {
                background-color: #313244;
                border: 1px solid #f38ba8;
                border-radius: 8px;
            }
            QLabel#card_title {
                font-weight: bold;
                background: transparent;
            }
            QProgressBar#bar_normal {
                background-color: #45475a;
                border-radius: 6px;
                text-align: center;
                color: #cdd6f4;
            }
            QProgressBar#bar_normal::chunk {
                background-color: #89b4fa;
                border-radius: 6px;
            }
            QProgressBar#bar_detected {
                background-color: #45475a;
                border-radius: 6px;
                text-align: center;
                color: #1e1e2e;
            }
            QProgressBar#bar_detected::chunk {
                background-color: #f38ba8;
                border-radius: 6px;
            }
        """)

    # -- Логіка -------------------------------------------------------------

    def on_analyze_clicked(self):
        entered_text = self.text_input.toPlainText()
        if entered_text.strip() == "":
            self.status_label.setText("Введіть текст для аналізу")
            return

        self._clear_outputs()
        self.analyze_button.setEnabled(False)
        self.status_label.setText("Аналізую...")

        self.worker = AnalysisWorker(
            entered_text, self.model, self.tokenizer, self.label_columns, self.thresholds
        )
        self.worker.finished.connect(self.on_analysis_finished)
        self.worker.error.connect(self.on_analysis_error)
        self.worker.start()

    def on_analysis_finished(self, result):
        self.analyze_button.setEnabled(True)

        label_results = result["label_results"]
        detected_count = sum(1 for _, _, detected in label_results if detected)
        if detected_count == 0:
            self.status_label.setText("Явних ознак маніпуляції не виявлено")
        else:
            self.status_label.setText(f"Виявлено ознак маніпуляції: {detected_count}")

        self._populate_cards(label_results)
        self._setup_highlight_view(result)

    def on_analysis_error(self, message):
        self.analyze_button.setEnabled(True)
        self.status_label.setText(f"Помилка аналізу: {message}")

    def _populate_cards(self, label_results):
        for name, probability, detected in label_results:
            card = ManipulationCard(name, probability, detected)
            self.results_layout.insertWidget(self.results_layout.count() - 1, card)

    def _setup_highlight_view(self, result):
        self._last_result = result
        self.class_combo.blockSignals(True)
        self.class_combo.clear()
        for name, prob, detected in result["label_results"]:   # вже за спаданням імовірності
            if detected:
                self.class_combo.addItem(
                    f"{LABEL_DISPLAY_NAMES.get(name, name)} ({prob * 100:.0f}%)", name
                )
        self.class_combo.blockSignals(False)
        self._on_class_selected()

    def _on_class_selected(self):
        result = self._last_result
        if result is None:
            return
        label = self.class_combo.currentData()
        if label is None:
            self.highlight_display.setPlainText(result["text"])
            return
        if self.level_combo.currentData() == "words":
            self._populate_highlighted_text(
                result["text"], result["word_spans"],
                result["word_class_importance"][label], label,
                min_parts=1, min_strength=WORD_MIN_STRENGTH,
            )
        else:
            self._populate_highlighted_text(
                result["text"], result["spans"],
                result["class_importance"][label], label,
                min_parts=2, min_strength=0.0,
            )

    @staticmethod
    def _blend(color_hex, strength, base="#313244"):
        c = [int(color_hex[i:i + 2], 16) for i in (1, 3, 5)]
        b = [int(base[i:i + 2], 16) for i in (1, 3, 5)]
        a = 0.2 + 0.8 * strength
        return "#%02x%02x%02x" % tuple(int(b[i] + (c[i] - b[i]) * a) for i in range(3))

    def _populate_highlighted_text(self, text, spans, values, label,
                                   min_parts=2, min_strength=0.0):
        """Підсвічує фрагменти кольором класу; яскравість = внесок / найбільший внесок.

        Фрагменти зі слабким внеском (strength < min_strength) не фарбуються,
        щоб шум не перетворював підсвітку на суцільну заливку.
        """
        color = LABEL_COLORS.get(label, DEFAULT_COLOR)
        display_name = LABEL_DISPLAY_NAMES.get(label, label)
        max_value = max(values) if values else 0.0
        highlight_on = len(spans) >= min_parts and max_value > 0

        parts, cursor = [], 0
        for (start, end), value in zip(spans, values):
            parts.append(html_lib.escape(text[cursor:start]))
            piece = html_lib.escape(text[start:end])
            strength = value / max_value if highlight_on else 0.0
            if highlight_on and value > 0 and strength >= min_strength:
                bg = self._blend(color, strength)
                fg = "#1e1e2e" if strength > 0.5 else "#cdd6f4"
                parts.append(
                    f'<span style="background-color:{bg}; color:{fg};" '
                    f'title="{display_name}: Δ{value:.2f}">{piece}</span>'
                )
            else:
                parts.append(piece)
            cursor = end
        parts.append(html_lib.escape(text[cursor:]))

        body = "".join(parts).replace("\n", "<br>")
        self.highlight_display.setHtml(f'<div style="white-space:pre-wrap;">{body}</div>')

    def _clear_outputs(self):
        while self.results_layout.count() > 1:
            item = self.results_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        self.highlight_display.clear()
        self.class_combo.blockSignals(True)
        self.class_combo.clear()
        self.class_combo.blockSignals(False)
        self._last_result = None


if __name__ == "__main__":
    sys.excepthook = lambda t, v, tb: traceback.print_exception(t, v, tb)

    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())