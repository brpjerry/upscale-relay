"""Main window: file browser + server bar + player."""

from __future__ import annotations

import asyncio
import ipaddress
import platform
import time
from pathlib import Path

from PySide6.QtCore import (
    QDir,
    QEasingCurve,
    QEvent,
    QPoint,
    QRect,
    QStandardPaths,
    Qt,
    QTimer,
    QVariantAnimation,
    Signal,
)
from PySide6.QtGui import (
    QColor,
    QCursor,
    QFont,
    QPalette,
    QStandardItem,
    QStandardItemModel,
)
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDoubleSpinBox,
    QFileSystemModel,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QScrollArea,
    QGroupBox,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QSplitter,
    QStatusBar,
    QStyle,
    QTabWidget,
    QTreeView,
    QVBoxLayout,
    QWidget,
)
from qasync import asyncSlot

from relay_client_core import (
    CredentialStore,
    PairingError,
    RelayClient,
    SessionConfig,
    TeardownNotConfirmedError,
    VideoTrack,
    pair,
)
from relay_media.hdr import HDR_TRANSFERS

from .chapters import (
    Chapter,
    chapter_index,
    normalize_chapters,
    slider_fractions,
    step_target,
)
from . import hdr_output, theme
from .settings import CACHE_CHOICES_MIB, CACHE_DEFAULT_MIB, AppSettings, format_cache_size, format_skip
from .theme import Icons
from .widgets import (
    AutoHideButton,
    ControlBar,
    ElideLabel,
    FlatSlider,
    FlatSwitch,
    IconButton,
    IdleHint,
    Logo,
    PlayerOverlay,
    FrameAnimation,
    Reveal,
    SidePanel,
    SlideSlot,
    Spinner,
    StatusDot,
    VideoNotice,
    VolumeSlider,
    WheelGuard,
    WrapText,
    emphasized,
    SliderTip,
    tabular,
)
from .downloads import Download
from .downloads_panel import DownloadsPanel
from .features import DesktopFeatures
from .browser_state import PROGRESS_ROLE, BrowserTree, LocalLibraryProxy, restore_server_tree
from .history import server_identity
from .keep_up import KeepUpMonitor
from .options import DesktopOptions

try:
    from .mpv_view import MpvPlayerView as PlayerView
    PLAYER_BACKEND = "mpv"
except (ImportError, OSError):
    from .player_view import VideoPreviewView as PlayerView
    PLAYER_BACKEND = "preview (video-only; libmpv not found)"

VIDEO_EXTENSIONS = ["*.mkv", "*.mp4", "*.m4v", "*.avi", "*.mov", "*.ts", "*.webm"]
_SERVER_TYPE_ROLE = Qt.UserRole + 1
_SERVER_LOADED_ROLE = Qt.UserRole + 2
_SERVER_CURSOR_ROLE = Qt.UserRole + 3
_SERVER_PAGE_SIZE = 100
_RECONNECT_DELAYS_S = (0.0, 2.0, 5.0)
_RELEASE_WAIT_NOTE = "Waiting for the server to release the previous session…"
_RECONNECTING_NOTE = "Connection to the server was lost; reconnecting…"
_RESUMING_NOTE = "Lost the connection to the server; reconnecting while the buffer plays…"
_REATTACHING_NOTE = "Lost the video connection. Reconnecting…"
# A replacement usually takes a moment: no message over the video before this.
_REATTACHING_NOTICE_S = 1.0
# The reconnect after a teardown the server never acknowledged runs inside the
# uninterruptible teardown: bound each attempt like one /status request.
_UNCONFIRMED_RECONNECT_TIMEOUT_S = 10.0
# How long a live session may outlast its control connection before it is
# ended: long enough for the downlink to end by itself and say why.
_CONTROL_LOSS_GRACE_S = 3.0
_SIDEBAR_MIN_WIDTH = 220
# Chrome slides for theme.SLOW ms; give the compositor's own fullscreen motion
# and the last repaints a moment more before handing frame timing back to mpv.
_FULLSCREEN_SETTLE_MS = 900
_TOP_BAR_HEIGHT = 64


def _format_time(seconds: float) -> str:
    return f"{int(seconds // 60):02d}:{int(seconds % 60):02d}"


def _mapping_rows(mapping: dict | None) -> list[tuple[str, str]]:
    """The info card's line for a stream the server mapped for this display
    (PROTOCOL §3.6): which dynamic metadata it applied. None applied (Dolby
    Vision 8 or HDR10+ for an HDR display, which stream as they are): no
    line."""
    if not isinstance(mapping, dict):
        return []
    names = {"dolby_vision": "Dolby Vision", "hdr10plus": "HDR10+"}
    applied = [names.get(item, str(item)) for item in mapping.get("applied") or []]
    if not applied:
        return []
    return [("Dynamic HDR", f"{' and '.join(applied)}, applied by the server for this display")]


def _probe_file(path: str) -> tuple[float | None, list[dict], bool]:
    """A local video's duration, chapters, and whether it is PQ or HLG. On a
    worker thread, which opens and closes the file itself."""
    track = VideoTrack(path)
    try:
        return track.duration_seconds(), track.chapters(), track.color_tags[3] in HDR_TRANSFERS
    finally:
        track.close()


def _source_is_hdr(session) -> bool:
    """SessionInfo.hdr_source: an HDR downlink, or a display-mapped session,
    whose epoch may be SDR (PROTOCOL §3.6). A session without the property
    (a test double) is read the same way from its fields."""
    known = getattr(session, "hdr_source", None)
    if known is not None:
        return bool(known)
    return bool(getattr(session, "downlink_hdr", False)
                or getattr(session, "downlink_mapping", None) is not None)


def _pairing_required(error: Exception) -> bool:
    return getattr(error, "code", None) == "pairing_required"


def _server_address(host: str, port: int) -> str:
    return f"[{host}]:{port}" if ":" in host else f"{host}:{port}"


def _parse_server_address(address: str) -> tuple[str, int]:
    text = address.strip()
    if not text or any(char.isspace() for char in text) or any(c in text for c in "/?#"):
        raise ValueError("Enter a hostname or IP address, such as server.local:8590.")
    port_text = None
    if text.startswith("["):
        end = text.find("]")
        if end < 0:
            raise ValueError("Close the IPv6 address with ], for example [::1]:8590.")
        host = text[1:end]
        try:
            ipaddress.IPv6Address(host)
        except ValueError as err:
            raise ValueError("Enter a valid IPv6 address inside the brackets.") from err
        suffix = text[end + 1:]
        if suffix and not suffix.startswith(":"):
            raise ValueError("Use [IPv6]:port, for example [::1]:8590.")
        port_text = suffix[1:] if suffix else None
    elif text.count(":") > 1:
        try:
            ipaddress.IPv6Address(text)
        except ValueError as err:
            raise ValueError("Use [IPv6]:port, for example [::1]:8590.") from err
        host = text  # an unbracketed IPv6 address uses the default port
    else:
        host, separator, port = text.partition(":")
        port_text = port if separator else None
        if not host or "[" in host or "]" in host:
            raise ValueError("Enter a server hostname or IP address before the port.")
    if port_text is not None and (not port_text.isascii() or not port_text.isdecimal()):
        raise ValueError("The control port must be a number from 1 to 65534.")
    port = int(port_text) if port_text is not None else 8590
    if not 1 <= port <= 65534:
        raise ValueError("The control port must be from 1 to 65534; media uses the next port.")
    return host, port


class SeekSlider(FlatSlider):
    """Seek bar: a press anywhere on it jumps there and drags from there.

    It handles press, drag and release itself. Stock QSlider took a groove
    press as a page step, and its drag placed the handle by the style's own
    pixel mapping, not the one the bar is painted with, so the dot slid away
    from the pointer. The hit area is 30% taller than the other sliders', so a
    press just above or below the track counts.

    Chapter starts (as 0..1 fractions) are painted as tick marks over the
    groove so chapter boundaries are visible while scrubbing, and the time
    under the pointer is shown beside it (SliderTip).
    """

    cancelled = Signal()

    def __init__(self, *args) -> None:
        super().__init__(*args)
        self.setFixedHeight(26)
        self._cancelled = False
        self._chapter_fractions: list[float] = []
        self._hover_text = None
        self._tip: SliderTip | None = None

    def set_chapter_marks(self, fractions: list[float]) -> None:
        self._chapter_fractions = fractions
        self._marks = fractions
        self.update()

    def set_hover_text(self, formatter) -> None:
        """``formatter(fraction) -> str | None`` labels the pointer position."""
        self._hover_text = formatter

    def _drag_to(self, x: float) -> None:
        self.setSliderPosition(QStyle.sliderValueFromPosition(
            self.minimum(), self.maximum(), round(x), self.width()))

    def _show_tip(self, x: float) -> None:
        if self._hover_text is None or not self.isEnabled() or self.width() <= 0:
            return
        text = self._hover_text(max(0.0, min(1.0, x / self.width())))
        if not text:
            self._hide_tip()
            return
        if self._tip is None or self._tip.parentWidget() is not self.window():
            self._tip = SliderTip(self.window())
        self._tip.show_at(self, max(0.0, min(float(self.width()), x)), text)

    def _hide_tip(self) -> None:
        if self._tip is not None:
            self._tip.hide()

    def mousePressEvent(self, event) -> None:
        if event.button() != Qt.LeftButton or not self.isEnabled():
            super().mousePressEvent(event)
            return
        self._cancelled = False
        self.setSliderDown(True)
        self._drag_to(event.position().x())
        self.sliderMoved.emit(self.sliderPosition())
        event.accept()

    def mouseMoveEvent(self, event) -> None:
        x = event.position().x()
        if self.isSliderDown():
            self._drag_to(x)
        self._show_tip(x)
        event.accept()

    def leaveEvent(self, event) -> None:
        if not self.isSliderDown():
            self._hide_tip()
        super().leaveEvent(event)

    def hideEvent(self, event) -> None:
        self._hide_tip()
        super().hideEvent(event)

    def changeEvent(self, event) -> None:
        if event.type() == QEvent.EnabledChange and not self.isEnabled():
            self._hide_tip()
        super().changeEvent(event)

    def _cancel_drag(self):
        self._cancelled = True
        self.blockSignals(True)
        self.setSliderDown(False)
        self.blockSignals(False)
        self.cancelled.emit()

    def focusOutEvent(self, event):
        if self.isSliderDown():
            self._cancel_drag()
        super().focusOutEvent(event)

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key_Escape and self.isSliderDown():
            self._cancel_drag()
            event.accept()
            return
        super().keyPressEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if self._cancelled:
            self._cancelled = False
            event.accept()
            return
        if event.button() == Qt.LeftButton and self.isSliderDown():
            self.setSliderDown(False)  # sliderReleased: the seek
            if not self.rect().contains(event.position().toPoint()):
                self._hide_tip()
            event.accept()
            return
        super().mouseReleaseEvent(event)


def _styled(widget: QWidget, name: str) -> QWidget:
    """Name a plain container so the theme's style sheet paints its background."""
    widget.setObjectName(name)
    widget.setAttribute(Qt.WA_StyledBackground, True)
    return widget


def _hint_label(text: str, role: str = "faint") -> QLabel:
    label = QLabel(text)
    label.setProperty("role", role)
    return label


class MainWindow(DesktopFeatures, QMainWindow):
    def __init__(self, options: DesktopOptions | None = None):
        options = options or DesktopOptions()
        settings = AppSettings(options.settings_scope)
        # Before any widget exists, so the window is born with the themed palette.
        app = QApplication.instance()
        theme.apply_theme(
            app, settings.theme_mode,
            theme.DEFAULT_ACCENT if settings.accent == "auto" else settings.accent,
        )
        super().__init__()
        self.options = options
        self.settings = settings
        self.setWindowTitle("Upscale Relay")
        self.resize(1280, 780)
        if hasattr(app.styleHints(), "colorSchemeChanged"):
            app.styleHints().colorSchemeChanged.connect(self._on_color_scheme_changed)
        self.client: RelayClient | None = None
        # (session id, host, port) of a session whose teardown the server never
        # acknowledged; no session opens until /status reports it released
        # (_confirm_previous_release). In memory only, one at a time.
        self._unreleased_session: tuple[str, str, int] | None = None
        # Its resume token, when the session was resumable (PROTOCOL §1.2):
        # the next connection then takes it over and tears it down.
        self._unreleased_resume_token: str | None = None
        self._unreleased_server_id: str | None = None  # the token's issuer
        self._server_caps: dict = {}
        # The connected server predates buffer targets (PROTOCOL §5): a
        # session it opened confirmed none. Kept through the reconnect that
        # follows each session, cleared by any other connection.
        self._server_fixed_buffer = False
        self._init_feature_state()

        # -- top bar: heading + server connection -----------------------------
        bar = QWidget()
        self._toolbar = bar  # hidden in fullscreen
        self.browser_toggle = IconButton(Icons.menu)
        self.browser_toggle.setCheckable(True)
        self.browser_toggle.setChecked(self.settings.browser_visible)
        self.browser_toggle.setToolTip("Show/hide the file browser")
        self.heading = ElideLabel("Nothing playing")
        self.heading.setObjectName("heading")
        # The status bar itself stays hidden; its current message is the
        # subheading, so every showMessage() call site keeps working.
        self.subheading = ElideLabel()
        self.subheading.setProperty("role", "faint")
        headings = QVBoxLayout()
        headings.setContentsMargins(0, 0, 0, 0)
        headings.setSpacing(2)
        headings.addStretch(1)
        headings.addWidget(self.heading)
        headings.addWidget(self.subheading)
        headings.addStretch(1)
        self.host_edit = QLineEdit(_server_address(
            self.settings.server_host, self.settings.server_port,
        ))
        self.host_edit.setProperty("pill", True)
        self.host_edit.setMinimumWidth(150)
        self.host_edit.setMaximumWidth(280)
        self.host_edit.setPlaceholderText("Server host:port")
        self.host_edit.setToolTip("Upscale server address")
        # Shown only while the server at that address asks for a pairing code.
        self.pair_code_edit = QLineEdit()
        self.pair_code_edit.setProperty("pill", True)
        self.pair_code_edit.setFixedWidth(130)
        self.pair_code_edit.setPlaceholderText("Pairing code")
        self.pair_code_edit.setToolTip("The code that the server shows")
        self.pair_code_edit.setMaxLength(16)
        self.pair_code_edit.hide()
        self.credentials = CredentialStore()
        self.connect_btn = QPushButton("Connect")
        self.autoconnect_check = FlatSwitch("Connect automatically on launch")
        self.autoconnect_check.setToolTip("Connect to this server automatically on launch")
        self.autoconnect_check.setChecked(self.settings.auto_connect)
        self.model_combo = QComboBox()
        self.model_combo.addItem(self.settings.model)
        self.ten_bit_video_check = FlatSwitch("Use 10 bit video")
        self.ten_bit_video_check.setToolTip(
            "HDR videos always stream with 10-bit color. On, every other video does too: "
            "smoother gradients and a smaller stream, for a little more power to decode."
        )
        self.ten_bit_video_check.setChecked(self.settings.ten_bit_video)
        self.tier_combo = QComboBox()
        self.tier_combo.addItem(self.settings.quality_tier, self.settings.quality_tier)
        # mpv's cache; the server keeps it filled (PROTOCOL §5).
        self.cache_size_combo = QComboBox()
        for mib in CACHE_CHOICES_MIB:
            label = format_cache_size(mib)
            if mib == CACHE_DEFAULT_MIB:
                label += " (default)"
            self.cache_size_combo.addItem(label, mib)
        self.cache_size_combo.setCurrentIndex(
            max(0, self.cache_size_combo.findData(self.settings.cache_mib)))
        self.cache_size_hint = QLabel()
        self.cache_size_hint.setWordWrap(True)
        self.cache_size_hint.setProperty("role", "faint")
        # "Fit to screen" letterboxes inside the display; "Crop" requests a
        # frame sized to cover the display and pans/scans off the overflow, so
        # a fullscreen fill shows native (server-upscaled) pixels edge to edge.
        self.fit_combo = QComboBox()
        self.fit_combo.addItem("Fit to screen", "fit")
        self.fit_combo.addItem("Crop", "cover")
        fit_idx = self.fit_combo.findData(self.settings.fit_mode)
        self.fit_combo.setCurrentIndex(fit_idx if fit_idx >= 0 else 0)
        self.resize_combo = QComboBox()
        self.resize_combo.addItem("Server default", None)
        if self.settings.resize_algorithm:
            self.resize_combo.addItem(self.settings.resize_algorithm, self.settings.resize_algorithm)
            self.resize_combo.setCurrentIndex(1)
        self.deband_check = FlatSwitch("Reduce color banding")
        self.deband_check.setToolTip(
            "Smooth visible color steps in gradients during playback."
        )
        self.deband_check.setChecked(self.settings.deband_enabled)
        self.hdr_output_check = FlatSwitch("Show HDR videos in HDR")
        self.hdr_output_check.setToolTip(
            "Play HDR videos as HDR on a display that is in HDR mode. Off, or on an SDR "
            "display, they are tone-mapped to SDR."
        )
        self.hdr_output_check.setChecked(self.settings.hdr_output)
        self.hdr_output_hint = QLabel()
        self.hdr_output_hint.setWordWrap(True)
        self.hdr_output_hint.setProperty("role", "faint")
        self.conn_dot = StatusDot()
        self.conn_label = ElideLabel("disconnected")
        self.conn_label.setProperty("role", "dim")
        self.playback_settings_toggle = IconButton(Icons.settings)
        self.playback_settings_toggle.setCheckable(True)
        self.playback_settings_toggle.setToolTip("Playback settings")
        self.nearby_btn = IconButton(Icons.nearby)
        self.nearby_btn.setToolTip("Nearby servers")
        self.nearby_menu = QMenu(self.nearby_btn)
        theme.style_menu(self.nearby_menu)
        self.nearby_btn.clicked.connect(self._show_nearby_menu)
        self._nearby_changed({})
        # Busy ring for session open — visible while the server prepares the
        # pipeline (a first-use TensorRT engine build can run for minutes;
        # session_progress messages narrate it in the subheading).
        self.open_progress = Spinner(18)
        self.open_progress.setVisible(False)
        bar_layout = QHBoxLayout(bar)
        bar_layout.setContentsMargins(14, 0, 16, 0)
        bar_layout.setSpacing(8)
        bar_layout.addWidget(self.browser_toggle)
        bar_layout.addSpacing(4)
        bar_layout.addLayout(headings, stretch=1)
        bar_layout.addWidget(self.open_progress)
        bar_layout.addSpacing(4)
        bar_layout.addWidget(self.host_edit)
        bar_layout.addWidget(self.nearby_btn)
        bar_layout.addWidget(self.pair_code_edit)
        # Stop ends the session, so it sits with the connection controls
        # rather than among the transport buttons; shown only while it applies.
        self.stop_btn = AutoHideButton("Stop")
        self.stop_btn.setIcon(theme.icon(Icons.stop, theme.current().text, 16))
        self.stop_btn.setToolTip("Stop playback")
        self.stop_btn.setEnabled(False)
        bar_layout.addWidget(self.stop_btn)
        bar_layout.addWidget(self.connect_btn)
        bar_layout.addWidget(self.playback_settings_toggle)

        self.playback_settings = SidePanel()
        self.playback_settings.setObjectName("settingsPanel")
        settings_title = QWidget()
        title_row = QHBoxLayout(settings_title)
        title_row.setContentsMargins(22, 14, 12, 6)
        title_label = QLabel("Playback settings")
        title_label.setObjectName("panelTitle")
        settings_close = IconButton(Icons.close)
        settings_close.setToolTip("Close")
        settings_close.clicked.connect(lambda: self._set_settings_visible(False))
        title_row.addWidget(title_label, stretch=1)
        title_row.addWidget(settings_close)
        settings_page = _styled(QWidget(), "settingsPage")
        settings_layout = QVBoxLayout(settings_page)
        settings_layout.setContentsMargins(22, 0, 22, 22)
        explanation = QLabel(
            "Streaming settings apply at the current playback position. "
            "Changing them restarts an active stream."
        )
        explanation.setWordWrap(True)
        explanation.setProperty("role", "faint")
        connection_group = QGroupBox("Connection")
        connection_layout = QVBoxLayout(connection_group)
        connection_layout.addWidget(self.autoconnect_check)
        settings_layout.addWidget(connection_group)
        streaming_group = QGroupBox("Streaming")
        streaming_layout = QVBoxLayout(streaming_group)
        settings_layout.addWidget(streaming_group)
        streaming_layout.addWidget(explanation)
        form = QFormLayout()
        form.setRowWrapPolicy(QFormLayout.WrapAllRows)
        for label, combo, help_text in (
            ("Upscale model", self.model_combo, "Choose a model available on the server."),
            ("Stream quality", self.tier_combo, "Higher quality can require more network bandwidth."),
            ("Cache size", self.cache_size_combo,
             "How much video is held in memory ahead of playback. The server keeps it "
             "filled, so lower-bitrate video is buffered further ahead and rides out "
             "longer network dropouts."),
            ("Framing", self.fit_combo, "Fit keeps the whole image; Crop fills the display."),
            ("Resize filter", self.resize_combo, "Choose how the upscaled image is fitted to the display."),
        ):
            self._bound_settings_combo(combo)
            combo.setToolTip(help_text)
            form.addRow(label, combo)
        form.insertRow(2, self.ten_bit_video_check)  # qualifies the stream quality
        form.insertRow(4, self.cache_size_hint)  # below the cache size
        self._show_cache_size_hint()
        streaming_layout.addLayout(form)
        streaming_layout.addWidget(self.deband_check)
        streaming_layout.addWidget(self.hdr_output_check)
        streaming_layout.addWidget(self.hdr_output_hint)
        settings_scroll = QScrollArea()
        settings_scroll.setWidgetResizable(True)
        settings_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        settings_scroll.setWidget(settings_page)
        # Always as wide as the sheet shows, whatever a row asks for: in a wide
        # font a long label is shortened, rather than every row's end cut off.
        settings_page.setMinimumWidth(1)
        panel_layout = QVBoxLayout(self.playback_settings)
        panel_layout.setContentsMargins(1, 0, 0, 0)
        panel_layout.setSpacing(0)
        panel_layout.addWidget(settings_title)
        panel_layout.addWidget(settings_scroll, stretch=1)
        self.playback_settings.visibilityChanged.connect(self._on_settings_visibility)
        self._settings_visible_before_fullscreen = False

        # -- sidebar: file browser ---------------------------------------------
        self.fs_model = QFileSystemModel()
        self.fs_model.setRootPath(QDir.rootPath())
        self.fs_model.setNameFilters(VIDEO_EXTENSIONS)
        self.fs_model.setNameFilterDisables(False)
        self.tree = BrowserTree()
        self.local_proxy = LocalLibraryProxy(self.history, self)
        self.local_proxy.simplify_names = self.settings.simplify_names
        self.local_proxy.setSourceModel(self.fs_model)
        self.local_proxy.set_order(self.settings.browser_sort)
        self.tree.setModel(self.local_proxy)
        start_dir = self.settings.browse_dir or QDir.homePath()
        if not Path(start_dir).is_dir():
            start_dir = QDir.homePath()
        self.tree.setRootIndex(self.local_proxy.mapFromSource(self.fs_model.index(start_dir)))
        for col in range(1, 4):
            self.tree.hideColumn(col)
        self.tree.setHeaderHidden(True)

        self.up_btn = IconButton(Icons.arrow_up, size=30, icon_size=18)
        self.up_btn.setToolTip("Up one directory")
        self.home_btn = IconButton(Icons.home, size=30, icon_size=18)
        self.home_btn.setToolTip("Home directory")
        self.path_edit = QLineEdit(start_dir)
        self.path_edit.setPlaceholderText("directory path")
        nav = QHBoxLayout()
        nav.setContentsMargins(8, 0, 12, 0)
        nav.setSpacing(2)
        nav.addWidget(self.up_btn)
        nav.addWidget(self.home_btn)
        nav.addSpacing(4)
        nav.addWidget(self.path_edit)
        self.local_browser_panel = QWidget()
        bv = QVBoxLayout(self.local_browser_panel)
        bv.setContentsMargins(0, 0, 0, 0)
        bv.setSpacing(8)
        self.sort_combo = QComboBox()
        self.sort_combo.addItem("Name", "name")
        self.sort_combo.addItem("Newest", "mtime")
        self.sort_combo.setCurrentIndex(self.sort_combo.findData(self.settings.browser_sort))
        self.sort_combo.setToolTip("Sort the libraries and finished downloads; directories stay first")
        self.sort_combo.activated.connect(self.on_sort_changed)
        tree_box = QVBoxLayout()
        tree_box.setContentsMargins(8, 0, 4, 0)
        tree_box.addWidget(self.tree)
        bv.addLayout(nav)
        bv.addLayout(tree_box)

        # Downloads play without a server, so their tab is always there. A
        # Server tab comes between the two only while connected to a server
        # advertising the library capability.
        self.browser_panel = QTabWidget()
        self.browser_panel.addTab(self.local_browser_panel, "Local")
        self.downloads_panel = DownloadsPanel()
        self.browser_panel.addTab(self.downloads_panel, "Downloads")
        self.browser_panel.tabBar().setDrawBase(False)
        self.browser_panel.tabBar().setCursor(Qt.PointingHandCursor)
        self.browser_container = _styled(QWidget(), "sidebar")
        browser_layout = QVBoxLayout(self.browser_container)
        browser_layout.setContentsMargins(0, 0, 0, 0)
        browser_layout.setSpacing(0)
        wordmark = QLabel("Upscale Relay")
        wordmark.setObjectName("wordmark")
        header = QWidget()
        header.setFixedHeight(64)
        header_row = QHBoxLayout(header)
        header_row.setContentsMargins(20, 0, 12, 0)
        header_row.setSpacing(12)
        header_row.addWidget(Logo())
        header_row.addWidget(wordmark, stretch=1)
        sort_row = QHBoxLayout()
        sort_row.setContentsMargins(20, 0, 12, 10)
        sort_row.addWidget(_hint_label("Sort", "dim"))
        sort_row.addStretch(1)
        sort_row.addWidget(self.sort_combo)
        footer = _styled(QWidget(), "sidebarFooter")
        footer.setFixedHeight(50)
        footer_row = QHBoxLayout(footer)
        footer_row.setContentsMargins(20, 0, 16, 0)
        footer_row.setSpacing(10)
        footer_row.addWidget(self.conn_dot)
        footer_row.addWidget(self.conn_label, stretch=1)
        browser_layout.addWidget(header)
        browser_layout.addLayout(sort_row)
        browser_layout.addWidget(self.browser_panel, stretch=1)
        browser_layout.addWidget(footer)
        self.server_browser_panel: QWidget | None = None
        self.server_tree: QTreeView | None = None
        self.server_model: QStandardItemModel | None = None
        self.server_placeholder: QLabel | None = None
        self.server_refresh_btn: IconButton | None = None

        # -- player -------------------------------------------------------------
        self.player = PlayerView(options=self.options)
        self.idle_hint = IdleHint(self.player)
        self.idle_hint.setObjectName("idleGuidance")
        self.video_overlay = PlayerOverlay(self.player)
        if hasattr(self.player, "set_deband"):
            self.player.set_deband(self.settings.deband_enabled)
        if hasattr(self.player, "set_cache_size"):
            self.player.set_cache_size(self.settings.cache_mib)
        if hasattr(self.player, "set_hdr_output_enabled"):
            self.player.set_hdr_output_enabled(self.settings.hdr_output)
            self.player.set_auto_hdr_refusals(self.settings.hdr_auto_refused)
        # Display pacing follows a policy (settings x fullscreen state); the
        # fullscreen transition settles before the policy is re-evaluated.
        self._fullscreen_settled = False
        self._pacing_timer = QTimer(self)
        self._pacing_timer.setSingleShot(True)
        self._pacing_timer.setInterval(_FULLSCREEN_SETTLE_MS)
        self._pacing_timer.timeout.connect(self._on_fullscreen_settled)
        self._apply_display_pacing()
        self.play_btn = IconButton(Icons.play, size=40, icon_size=24, filled=True)
        self.play_btn.setToolTip("Play (Space)")
        self.play_btn.setEnabled(False)
        self.chapter_prev_btn = IconButton(Icons.previous, icon_size=24)
        self.chapter_prev_btn.setToolTip("Previous chapter (PgDn)")
        self.chapter_next_btn = IconButton(Icons.next, icon_size=24)
        self.chapter_next_btn.setToolTip("Next chapter (PgUp)")
        self.chapter_combo = QComboBox()
        self.chapter_combo.setSizeAdjustPolicy(
            QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.chapter_combo.setMinimumContentsLength(12)
        self.chapter_combo.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.chapter_combo.setToolTip("Jump to a chapter")
        self.chapter_label = _hint_label("Chapter", "dim")
        # Hidden until a session with chapters starts (_set_chapters).
        for w in (self.chapter_prev_btn, self.chapter_label, self.chapter_combo,
                  self.chapter_next_btn):
            w.setVisible(False)
        self.fullscreen_btn = IconButton(Icons.fullscreen, icon_size=22)
        self.fullscreen_btn.setToolTip("Fullscreen — F or double-click the video; Esc exits")
        # The top bar's settings button is out of reach in fullscreen: this one
        # stands in for it, and shows only there.
        self.fullscreen_settings_btn = IconButton(Icons.settings, icon_size=22)
        self.fullscreen_settings_btn.setCheckable(True)
        self.fullscreen_settings_btn.setToolTip("Playback settings")
        self.fullscreen_settings_btn.setVisible(False)
        self.fallback_btn = QPushButton("Play locally")
        self.fallback_btn.setEnabled(False)
        self.fallback_btn.setVisible(False)  # offered only while a local file streams
        self.fallback_btn.setToolTip("Drop the upscaler and play the original file directly")
        # Now playing. These labels elide: live telemetry can be much wider
        # than the window, and a label whose minimum size hint included the
        # complete text used to resize the top-level window and squeeze the
        # browser as soon as the first stats sample arrived.
        self.now_title = ElideLabel()
        self.now_title.setObjectName("nowTitle")
        self.now_detail = ElideLabel(dim=0.62)
        self.player_status = ElideLabel(dim=0.45)
        status_font = tabular(self.player_status.font())
        status_font.setPixelSize(11)
        self.player_status.setFont(status_font)

        self.seek_slider = SeekSlider(Qt.Horizontal)
        self.seek_slider.setRange(0, 1000)
        self.seek_slider.setEnabled(False)
        self.seek_slider.set_hover_text(
            lambda fraction: _format_time(fraction * self._duration_s) if self._duration_s else None
        )
        self.pos_label = ElideLabel("--:-- / --:--", dim=0.62)
        self.pos_label.setFont(tabular(self.pos_label.font()))
        self.pos_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        # One width for every text it shows: while scrubbing it reads e.g.
        # "05:23 (-12.3s)", and growing with that squeezed the seek bar
        # beside it, so the dot jumped under the pointer.
        metrics = self.pos_label.fontMetrics()
        self.pos_label.setFixedWidth(max(
            metrics.horizontalAdvance(sample) for sample in ("000:00 / 000:00", "000:00 (-0000.0s)")) + 4)
        seek_row = QHBoxLayout()
        seek_row.setSpacing(12)
        seek_row.addWidget(self.seek_slider, stretch=1)
        seek_row.addWidget(self.pos_label)

        self.sub_combo = QComboBox()
        self.sub_combo.addItem("no subs", None)
        self.sub_combo.setEnabled(False)
        self._bound_track_combo(self.sub_combo)
        self.sub_delay = QDoubleSpinBox()
        self.sub_delay.setRange(-30.0, 30.0)
        self.sub_delay.setSingleStep(0.1)
        self.sub_delay.setSuffix(" s")
        self.sub_delay.setEnabled(False)
        self.sub_delay.setToolTip(
            "Subtitle delay: positive values show subtitles later; negative values show them earlier."
        )
        self.sub_delay.setAccessibleName("Subtitle delay")

        self.audio_combo = QComboBox()
        self.audio_combo.addItem("no audio", None)
        self.audio_combo.setEnabled(False)
        self._bound_track_combo(self.audio_combo)
        self.audio_delay = QDoubleSpinBox()
        self.audio_delay.setRange(-30.0, 30.0)
        self.audio_delay.setSingleStep(0.1)
        self.audio_delay.setSuffix(" s")
        self.audio_delay.setEnabled(False)
        self.audio_delay.setToolTip(
            "Audio delay: positive values play audio later; negative values play it earlier."
        )
        self.audio_delay.setAccessibleName("Audio delay")

        volume, muted = (
            self.player.audio_output_state()
            if hasattr(self.player, "audio_output_state") else (100, False)
        )
        self.mute_btn = IconButton(Icons.volume_high, accent_checked=False)
        self.mute_btn.setCheckable(True)
        self.volume_slider = VolumeSlider(Qt.Horizontal)
        self.volume_slider.setRange(0, max(100, volume))
        self.volume_slider.setFixedWidth(92)
        self.volume_slider.setAccessibleName("Volume")
        self._show_audio_output(volume, muted)
        self.tracks_btn = IconButton(Icons.subtitles, icon_size=22)
        self.tracks_btn.setCheckable(True)
        self.tracks_btn.setToolTip("Audio, subtitles and chapters")

        transport = QHBoxLayout()
        transport.setSpacing(10)
        transport.addStretch(1)
        # Play/pause sits in the middle. The skip buttons beside it step by
        # the configured fast-forward amount; the chapter buttons outside
        # those stay hidden for files without chapters.
        self.seek_back_btn = IconButton(Icons.fast_rewind, icon_size=24)
        self.seek_forward_btn = IconButton(Icons.fast_forward, icon_size=24)
        self.seek_back_btn.clicked.connect(lambda: self.on_skip(-1))
        self.seek_forward_btn.clicked.connect(lambda: self.on_skip(1))
        self._show_skip_amount(self.settings.fast_forward_s)
        transport.addWidget(self.chapter_prev_btn)
        transport.addWidget(self.seek_back_btn)
        transport.addWidget(self.play_btn)
        transport.addWidget(self.seek_forward_btn)
        transport.addWidget(self.chapter_next_btn)
        transport.addStretch(1)
        center = QWidget()
        center.setMinimumWidth(320)
        center.setMaximumWidth(760)
        center_layout = QVBoxLayout(center)
        center_layout.setContentsMargins(0, 8, 0, 8)
        center_layout.setSpacing(2)
        center_layout.addLayout(seek_row)
        center_layout.addLayout(transport)
        now_playing = QWidget()
        now_layout = QVBoxLayout(now_playing)
        now_layout.setContentsMargins(0, 0, 0, 0)
        now_layout.setSpacing(3)
        now_layout.addStretch(1)
        now_layout.addWidget(self.now_title)
        now_layout.addWidget(self.now_detail)
        now_layout.addWidget(self.player_status)
        now_layout.addStretch(1)
        self._now_playing = now_playing  # a click opens the info card (_toggle_info_panel)
        self._now_info: tuple[str, list[tuple[str, str]]] | None = None
        self._now_raw: tuple = (None, "", None)
        tools = QWidget()
        tools_layout = QHBoxLayout(tools)
        tools_layout.setContentsMargins(0, 0, 0, 0)
        tools_layout.setSpacing(6)
        tools_layout.addStretch(1)
        tools_layout.addWidget(self.fallback_btn)
        tools_layout.addSpacing(4)
        tools_layout.addWidget(self.tracks_btn)
        tools_layout.addWidget(self.mute_btn)
        tools_layout.addWidget(self.volume_slider)
        tools_layout.addSpacing(4)
        tools_layout.addWidget(self.fullscreen_settings_btn)
        tools_layout.addWidget(self.fullscreen_btn)
        # Transport bar shared by every view: now playing, transport + seek,
        # then tracks, volume and fullscreen. It lives in one hideable panel
        # so fullscreen is just the video.
        self.controls_panel = ControlBar()
        self.controls_panel.setObjectName("overlayControls")
        self.controls_panel.setFixedHeight(88)
        cv = QHBoxLayout(self.controls_panel)
        cv.setContentsMargins(*self._CONTROL_MARGINS)
        cv.setSpacing(16)
        cv.addWidget(now_playing, stretch=1)
        cv.addWidget(center, stretch=2)
        cv.addWidget(tools, stretch=1)

        # Track selectors used to share the transport row with chapters and
        # telemetry.  Once a video populated all of them, that single row had
        # an ~900 px minimum and Qt enlarged the window (or stole width from
        # the browser) to satisfy it.  They live in a card that floats above
        # the bar instead, so metadata updates are geometry-neutral.
        self.track_panel = QFrame()
        self.track_panel.setObjectName("trackPanel")
        self.track_panel.setCursor(Qt.ArrowCursor)
        tracks = QGridLayout(self.track_panel)
        tracks.setContentsMargins(18, 16, 18, 16)
        tracks.setHorizontalSpacing(10)
        tracks.setVerticalSpacing(10)
        tracks.addWidget(_hint_label("Audio", "dim"), 0, 0)
        tracks.addWidget(self.audio_combo, 0, 1)
        tracks.addWidget(self.audio_delay, 0, 2)
        tracks.addWidget(_hint_label("Subtitles", "dim"), 1, 0)
        tracks.addWidget(self.sub_combo, 1, 1)
        tracks.addWidget(self.sub_delay, 1, 2)
        tracks.addWidget(self.chapter_label, 2, 0)
        tracks.addWidget(self.chapter_combo, 2, 1, 1, 2)
        tracks.setColumnStretch(1, 1)

        # The now-playing corner elides its lines; a click there opens them in
        # full in a card above it, as MV Player does.
        self.info_panel = QFrame()
        self.info_panel.setObjectName("infoPanel")
        self.info_panel.setCursor(Qt.ArrowCursor)
        info = QVBoxLayout(self.info_panel)
        info.setContentsMargins(18, 14, 18, 16)
        info.setSpacing(12)
        self.info_title = WrapText()
        title_font = QFont(self.info_title.font())
        title_font.setPixelSize(14)
        title_font.setWeight(QFont.DemiBold)
        self.info_title.setFont(title_font)
        self.info_rows = QFormLayout()
        self.info_rows.setHorizontalSpacing(14)
        self.info_rows.setVerticalSpacing(8)
        self.info_rows.setLabelAlignment(Qt.AlignLeft | Qt.AlignTop)
        info.addWidget(self.info_title)
        info.addLayout(self.info_rows)

        main_page = QWidget()
        pv = QVBoxLayout(main_page)
        pv.setContentsMargins(0, 0, 0, 0)
        pv.setSpacing(0)
        self._toolbar_slot = SlideSlot(bar, Qt.Vertical)
        self._toolbar_slot.setFixedHeight(_TOP_BAR_HEIGHT)
        pv.addWidget(self._toolbar_slot)
        pv.addWidget(self.player, stretch=1)
        self._player_layout = pv

        self.controls_panel.setCursor(Qt.ArrowCursor)
        self._controls_timer = QTimer(self)
        self._controls_timer.setSingleShot(True)
        self._controls_timer.setInterval(2200)
        self._controls_timer.timeout.connect(self._auto_hide_controls)
        self._cursor_timer = QTimer(self)
        self._cursor_timer.setSingleShot(True)
        self._cursor_timer.setInterval(2200)
        self._cursor_timer.timeout.connect(self._auto_hide_cursor)

        self.split = QSplitter()
        # Live resizing: every handle move resizes the video widget, which
        # re-allocates its framebuffer and has mpv render at the new size.
        # That costs ~1 ms (a few for a 4K source) now that mpv hands frames
        # over at their display time (video_timing_offset in mpv_view.py).
        # It cost ~80 ms while render() waited out each frame on this thread,
        # which is why this used to be rubber-banded. Display sync drops a
        # few frames per drag: mpv counts every extra render as a vsync.
        self.split.setOpaqueResize(True)
        self.split.setHandleWidth(1)
        # The sidebar and the top bar sit in slots so they can slide away
        # (sidebar toggle, fullscreen) instead of being squeezed or cut.
        self._sidebar_slot = SlideSlot(self.browser_container, Qt.Horizontal)
        self._sidebar_slot.setMinimumWidth(_SIDEBAR_MIN_WIDTH)
        self._slides: dict[str, FrameAnimation] = {}
        self.split.addWidget(self._sidebar_slot)
        self.split.addWidget(main_page)
        self.split.setStretchFactor(1, 1)
        self.split.setCollapsible(1, False)
        self.split.setSizes([300, 980])
        self._browser_sizes = [300, 980]  # restored when the browser is re-shown
        # In fullscreen the control bar is re-parented onto the video as a
        # bottom overlay, hidden until the pointer nears the bottom edge.
        self._root = QWidget()
        root_layout = QVBoxLayout(self._root)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)
        root_layout.addWidget(self.split, stretch=1)
        root_layout.addWidget(self.controls_panel)
        # Stands in for the control bar while it slides between the layout and
        # its fullscreen overlay, so the video grows into (or yields) its space
        # a step at a time. The bar rides on top of it.
        self._controls_dock = QWidget()
        self._controls_dock.hide()
        root_layout.addWidget(self._controls_dock)
        self._controls_dock_h: int | None = None  # set while it slides
        self._controls_dock_floor = 0  # the bar stays this far up meanwhile
        self._controls_layout = root_layout
        self._controls_overlay = False
        self.track_panel.setParent(self._root)
        self.track_panel.hide()
        self.info_panel.setParent(self._root)
        self.info_panel.hide()
        self.playback_settings.setParent(self._root)
        self.playback_settings.hide()
        # Motion: the track and info cards rise and fade in, the settings sheet
        # slides in from the edge, the fullscreen bar slides up from below.
        # All of them step on the video's presented frames (FrameAnimation).
        self._track_reveal = Reveal(self.track_panel, offset=QPoint(0, 12), frames=self._frame_clock)
        self._info_reveal = Reveal(self.info_panel, offset=QPoint(0, 12), frames=self._frame_clock)
        self._settings_reveal = Reveal(self.playback_settings, offset=QPoint(48, 0), frames=self._frame_clock)
        self._controls_reveal = Reveal(
            self.controls_panel, offset=QPoint(0, self.controls_panel.height()), fade=False,
            show_ms=theme.NORMAL, easing=QEasingCurve(QEasingCurve.OutCubic), frames=self._frame_clock)
        self.video_notice = VideoNotice(self._root, self.player, frames=self._frame_clock)
        self._keep_up = KeepUpMonitor()
        self._keep_up_told: set[str] = set()  # history keys of the videos it spoke for
        # Installed only now: eventFilter reads the widgets created above, and
        # an exception raised inside a Qt virtual is a native crash.
        self.player.installEventFilter(self)  # reposition overlay on resize
        self._root.installEventFilter(self)  # keep the track card anchored
        self._now_playing.installEventFilter(self)  # hover and click open the info card
        self.setCentralWidget(self._root)
        status_bar = QStatusBar()
        status_bar.setSizeGripEnabled(False)
        self.setStatusBar(status_bar)
        status_bar.hide()
        status_bar.messageChanged.connect(self._on_status_message)
        self._show_connection("disconnected", connected=False)
        self._show_now_playing(None)
        self.statusBar().showMessage("Connect to a server to start streaming.")

        # -- signals ---------------------------------------------------------------
        self.connect_btn.clicked.connect(self.on_connect)
        self.host_edit.returnPressed.connect(self._on_host_entered)
        self.host_edit.textChanged.connect(lambda: self._show_pairing(False))
        self.pair_code_edit.returnPressed.connect(self._on_host_entered)
        self.browser_toggle.toggled.connect(self._on_browser_toggled)
        self.autoconnect_check.toggled.connect(
            lambda v: setattr(self.settings, "auto_connect", v))
        self.tracks_btn.toggled.connect(self._set_track_panel_visible)
        self.tree.doubleClicked.connect(self.on_file_activated)
        self.up_btn.clicked.connect(self.on_up_dir)
        self.home_btn.clicked.connect(lambda: self._set_browse_root(QDir.homePath()))
        self.path_edit.returnPressed.connect(
            lambda: self._set_browse_root(self.path_edit.text())
        )
        self.fit_combo.currentIndexChanged.connect(self.on_fit_mode_changed)
        self.resize_combo.currentIndexChanged.connect(self.on_resize_algorithm_changed)
        # activated fires only for a user choice, avoiding a restart while
        # capability refreshes repopulate these menus.
        self.model_combo.activated.connect(self.on_model_changed)
        self.ten_bit_video_check.toggled.connect(self.on_ten_bit_video_changed)
        self.tier_combo.activated.connect(self.on_quality_tier_changed)
        self.cache_size_combo.activated.connect(self.on_cache_size_changed)
        self.deband_check.toggled.connect(self.on_deband_changed)
        self.hdr_output_check.toggled.connect(self.on_hdr_output_changed)
        if hasattr(self.player, "hdr_surface_stale"):
            self.player.hdr_surface_stale.connect(self._reload_for_hdr_surface)
            self.player.hdr_output_changed.connect(self._on_hdr_output_shown)
            self.player.auto_hdr_refused.connect(self._remember_auto_hdr_refusal)
        self.playback_settings_toggle.toggled.connect(self._set_settings_visible)
        self.fullscreen_settings_btn.toggled.connect(self._set_settings_visible)
        self.fullscreen_btn.clicked.connect(self.toggle_fullscreen)
        if hasattr(self.player, "fullscreen_toggled"):
            self.player.fullscreen_toggled.connect(self.toggle_fullscreen)
        self.play_btn.clicked.connect(self.on_play_pause)
        if hasattr(self.player, "pause_requested"):
            self.player.pause_requested.connect(self.on_play_pause)
        if hasattr(self.player, "paused_changed"):
            self.player.paused_changed.connect(self._on_player_paused)
        self.stop_btn.clicked.connect(self.on_stop)
        self.fallback_btn.clicked.connect(self.on_fallback)
        self.seek_slider.sliderReleased.connect(self.on_seek)
        self.chapter_prev_btn.clicked.connect(lambda: self.on_chapter_step(-1))
        self.chapter_next_btn.clicked.connect(lambda: self.on_chapter_step(1))
        # activated (not currentIndexChanged): fires only on user choice, so
        # the position-driven combo updates below never trigger seeks.
        self.chapter_combo.activated.connect(self.on_chapter_selected)
        if hasattr(self.player, "chapter_step_requested"):
            self.player.chapter_step_requested.connect(self.on_chapter_step)
        self.sub_combo.currentIndexChanged.connect(self.on_sub_selected)
        self.sub_delay.valueChanged.connect(lambda v: self.player.set_sub_delay(v))
        self.audio_combo.currentIndexChanged.connect(self.on_audio_selected)
        self.audio_delay.valueChanged.connect(lambda v: self.player.set_audio_delay(v))
        self.volume_slider.valueChanged.connect(self._on_volume_requested)
        self.mute_btn.toggled.connect(self._on_mute_requested)
        if hasattr(self.player, "volume_changed"):
            self.player.volume_changed.connect(self._show_audio_output)
        self.player.stats_changed.connect(self.player_status.setText)
        self.player.position_changed.connect(self._on_position)
        self.player.track_list_changed.connect(self._on_tracks)
        if hasattr(self.player, "audio_track_list_changed"):
            self.player.audio_track_list_changed.connect(self._on_audio_tracks)
        self.player.rebuffering.connect(self._on_rebuffering)
        if hasattr(self.player, "seek_requested"):
            self.player.seek_requested.connect(self.on_seek_relative)
        if hasattr(self.player, "mouse_moved"):
            self.player.mouse_moved.connect(self._on_player_mouse_moved)
        self.player.finished.connect(lambda: self._end_session("end of stream"))
        self.player.failed.connect(self._on_player_failed)

        self._paused = False
        self._awaiting_first_frame = False
        self._buffering = False
        self._was_maximized = False
        self._chapters: list[Chapter] = []
        self._duration_s: float | None = None
        self._position_s = 0.0
        self._slider_down = False
        self._pending_seek_s: float | None = None
        self._pending_seek_t = 0.0
        self._seek_generation = 0
        self._session_source: str | None = None
        self._session_path: str | None = None
        self._playing_download: Download | None = None  # the "local" file is this one's
        self._session_time_base = None
        self.seek_slider.sliderPressed.connect(lambda: setattr(self, "_slider_down", True))

        self._init_accent()
        self._init_feature_controls(settings_layout)
        # After every control exists: the wheel scrolls the sheet, never a
        # value that happens to be under the pointer.
        self._wheel_guards = (
            WheelGuard(settings_page, settings_scroll.viewport()),
            WheelGuard(self.track_panel),
        )
        self._apply_browser_visible(self.settings.browser_visible)
        self._update_idle_guidance()
        self._show_hdr_output_hint()
        self.player.setFocus()
        if self.settings.auto_connect:
            # Fire once the qasync loop starts (on_connect is a coroutine slot).
            QTimer.singleShot(0, self.on_connect)

    # -- helpers ------------------------------------------------------------------

    _CONTROL_MARGINS = (20, 0, 16, 0)

    def _show_connection(self, text: str, *, connected: bool, warn: bool = False) -> None:
        """Reflect the control connection in the sidebar footer and the Connect button."""
        self._show_cache_size_hint()  # it speaks for the connected server
        self.conn_label.setText(text)
        self.conn_dot.set_state("warn" if warn else "good" if connected else "text_faint")
        self.connect_btn.setText("Disconnect" if connected else "Connect")
        # The address matters only until connected; afterwards the heading
        # gets the room and the sidebar footer names the server.
        self.host_edit.setVisible(not connected)
        self.nearby_btn.setVisible(not connected)
        self.pair_code_edit.hide()
        # Connecting is the primary action only until it has happened.
        self.connect_btn.setProperty("primary", not connected)
        self.connect_btn.style().unpolish(self.connect_btn)
        self.connect_btn.style().polish(self.connect_btn)

    def _show_now_playing(self, title: str | None, detail: str = "",
                          info: list[tuple[str, str]] | None = None) -> None:
        """``info`` rows (label, value) fill the card the corner opens. ``title``
        is a file name, shown simplified when that setting is on."""
        self._now_raw = (title, detail, info)
        title = self._shown_name(title) if title else title
        self.heading.setText(title or "Nothing playing")
        self.now_title.setText(title or "")
        self.now_detail.setText(detail if title else "")
        self.setWindowTitle(f"{title} — Upscale Relay" if title else "Upscale Relay")
        self._now_info = (title, info or []) if title else None
        if self._now_info is None:
            self._now_playing.unsetCursor()
            self._hide_info_panel(now=True)
        else:
            self._now_playing.setCursor(Qt.PointingHandCursor)
            if self._info_reveal.shown:
                self._fill_info_panel()
                self._info_reveal.retarget(self._info_geometry())

    # -- info card ---------------------------------------------------------------

    def _fill_info_panel(self) -> None:
        title, rows = self._now_info
        self.info_title.setText(title)
        while self.info_rows.rowCount():
            self.info_rows.removeRow(0)
        if self.player_status.isVisible() and self.player_status.text():
            rows = [*rows, ("Status", self.player_status.text())]
        for label, value in rows:
            self.info_rows.addRow(_hint_label(label, "dim"), WrapText(value))

    def _info_geometry(self) -> QRect:
        """The info card floats above the left end of the control bar."""
        left = self._CONTROL_MARGINS[0]
        width = max(0, min(440, self._root.width() - 2 * left))
        height = max(self.info_panel.minimumSizeHint().height(), self.info_panel.heightForWidth(width))
        return QRect(left, max(8, self._controls_top() - height - 10), width, height)

    def _toggle_info_panel(self) -> None:
        if self._info_reveal.shown:
            self._hide_info_panel()
        elif self._now_info is not None:
            self.tracks_btn.setChecked(False)
            self._fill_info_panel()
            self._info_reveal.show(self._info_geometry())
            self.now_title.set_highlighted(True)

    def _hide_info_panel(self, now: bool = False) -> None:
        if now:
            self._info_reveal.hide_now()
        else:
            self._info_reveal.hide()
        self.now_title.set_highlighted(self._now_playing.underMouse() and self._now_info is not None)

    def _on_status_message(self, message: str) -> None:
        if not message:
            message = (
                "" if self._session_source is not None
                else "Not connected" if self.client is None
                else "Choose a video from the file browser."
            )
        self.subheading.setText(message)

    def _show_pairing(self, needed: bool) -> None:
        """Ask for a pairing code next to the address, or stop asking."""
        if needed == (not self.pair_code_edit.isHidden()):
            return
        self.pair_code_edit.clear()
        self.pair_code_edit.setVisible(needed)
        self.connect_btn.setText("Pair" if needed else "Connect")
        self._update_idle_guidance()

    def _ask_to_pair(self) -> None:
        # Not an error to dismiss: the field and the text over the video say
        # what is needed.
        self._show_pairing(True)
        self.pair_code_edit.setFocus()
        self.statusBar().showMessage("This server only lets in paired devices.", 10_000)

    def _new_client(self, host: str, port: int) -> RelayClient:
        client = RelayClient(host, port)
        client.credential = self.credentials.get(host, port)
        return client

    def _on_host_entered(self) -> None:
        if self.client is None:
            self.connect_btn.click()

    def _show_nearby_menu(self) -> None:
        # popup(), never exec(): a nested event loop re-enters asyncio tasks.
        self.nearby_menu.popup(self.nearby_btn.mapToGlobal(QPoint(0, self.nearby_btn.height() + 6)))

    # -- accent colour -----------------------------------------------------------
    # Either the colour chosen in settings, or ("auto") one that follows the
    # picture of the playing video, changing slowly.

    def _init_accent(self) -> None:
        self._accent_average: tuple[float, float, float] | None = None
        self._accent_step_t = 0.0
        self._accent_sample_due = True
        self._restart_accent = True
        self._accent_glide = QVariantAnimation(self)
        self._accent_glide.setEasingCurve(QEasingCurve(QEasingCurve.InOutSine))
        self._accent_glide.valueChanged.connect(self._on_accent_step)
        self._accent_glide.finished.connect(self._on_accent_landed)
        self._sample_timer = QTimer(self)
        self._sample_timer.setInterval(1000)  # waits for a restart to land; see below
        self._sample_timer.timeout.connect(self._request_accent_sample)
        if hasattr(self.player, "frame_sampled"):
            self.player.frame_sampled.connect(self._on_frame_sampled)

    def _glide_accent(self, color, duration: int) -> None:
        target = QColor(color)
        self._accent_glide.stop()
        if target == theme.accent_source():
            return
        if not self.isVisible():
            theme.set_accent(QApplication.instance(), target)
            return
        self._accent_glide.setDuration(duration)
        self._accent_glide.setStartValue(theme.accent_source())
        self._accent_glide.setEndValue(target)
        self._accent_glide.start()

    def _on_accent_step(self, color) -> None:
        # Each step repaints the whole window (every widget follows the
        # palette), so take about twenty a second rather than one per refresh:
        # the video shares this thread and must keep hitting its frame times.
        now = time.monotonic()
        if now - self._accent_step_t < 0.05:
            return
        self._accent_step_t = now
        theme.set_accent(QApplication.instance(), color)
        self.update()  # custom-painted widgets read the theme as they repaint

    def _on_accent_landed(self) -> None:
        theme.set_accent(QApplication.instance(), self._accent_glide.endValue())

    def _accent_setting_changed(self) -> None:
        choice = self.settings.accent
        self._sync_accent_sampling()
        if choice != "auto":
            self._glide_accent(choice, theme.ACCENT_FADE)
        elif self._accent_average is None:
            self._glide_accent(theme.DEFAULT_ACCENT, theme.ACCENT_FADE)

    def _sync_accent_sampling(self) -> None:
        """Sample the picture only while it can change what is shown."""
        run = (
            self.settings.accent == "auto" and self._session_source is not None
            and not self._paused and hasattr(self.player, "request_frame_sample")
        )
        if run and not self._sample_timer.isActive():
            self._sample_timer.start()
        elif not run:
            self._sample_timer.stop()
        if self._session_source is None:
            self._accent_average = None
            if self.settings.accent == "auto":
                self._glide_accent(theme.DEFAULT_ACCENT, theme.ACCENT_FADE)

    def _request_accent_sample(self) -> None:
        # The picture is sampled once as playback (re)starts after opening or
        # seeking, and when paused (on_play_pause), never periodically. A raw
        # screenshot of the full frame holds mpv's frame delivery up: sampling
        # every 2 s put 13-14% of frames a refresh or more off schedule in
        # fullscreen relay playback (2026-10-07; ~1% without it), and the old
        # blocking render 22%, though mpv counted no dropped frames.
        if (not self._accent_sample_due or self._awaiting_first_frame
                or self._pending_seek_s is not None):
            return
        self._accent_sample_due = False
        self.player.request_frame_sample()

    def _on_frame_sampled(self, image) -> None:
        if self.settings.accent != "auto" or self._session_source is None:
            return
        sample = theme.accent_from_frame(image)
        if sample.hslSaturationF() < 0.1:
            # One sample stands until the next seek or pause; a colourless
            # frame (a logo, a fade) should not leave the interface grey for
            # that long.
            sample = QColor(theme.DEFAULT_ACCENT)
        # Blend with the previous samples so quick cuts do not make the UI
        # flicker, but lean on the newest one so it still keeps up.
        keep = 0.0 if self._restart_accent or self._accent_average is None else 0.3
        previous = self._accent_average or (0.0, 0.0, 0.0)
        self._accent_average = tuple(
            keep * old + (1 - keep) * new
            for old, new in zip(previous, (sample.redF(), sample.greenF(), sample.blueF()))
        )
        self._restart_accent = False
        color = QColor.fromRgbF(*self._accent_average, 1.0)
        target = self._accent_glide.endValue() if self._accent_glide.state() == QVariantAnimation.Running \
            else theme.accent_source()
        target = QColor(target)
        if abs(color.red() - target.red()) + abs(color.green() - target.green()) \
                + abs(color.blue() - target.blue()) < 10:
            return
        self._glide_accent(color, theme.ACCENT_FADE_AUTO)

    def _on_color_scheme_changed(self, *_args) -> None:
        self._apply_theme_mode(self.settings.theme_mode)

    def _apply_theme_mode(self, mode: str) -> None:
        theme.apply_theme(QApplication.instance(), mode)

    def _controls_top(self) -> int:
        """Top of the control bar's resting place, in root coordinates."""
        if self._controls_overlay or self._controls_dock_h is not None:  # or on its way back
            return self._root.height() - self.controls_panel.height()
        return self.controls_panel.y()

    def _set_settings_visible(self, visible: bool) -> None:
        if self._controls_overlay:
            # Opened or closed in fullscreen: leaving it keeps the sheet that way.
            self._settings_visible_before_fullscreen = visible
        if visible:
            self.tracks_btn.setChecked(False)  # the sheet would cover the track card
            self._settings_reveal.show(self._settings_geometry())
            if self._controls_overlay:
                self._reveal_controls()  # the button can be pressed while the bar slides away
        else:
            self._settings_reveal.hide()
            if self._controls_overlay:
                self.player.setFocus()  # keys (Space/F/arrows) go to the video again
                self._controls_timer.start()  # the bar stayed up with the sheet

    def _on_settings_visibility(self, visible: bool) -> None:
        self.playback_settings_toggle.setChecked(visible)
        self.fullscreen_settings_btn.setChecked(visible)
        if visible and not self._settings_reveal.shown:
            # Shown directly (not through the toggle): place it without motion.
            self.playback_settings.setGeometry(self._settings_geometry())
            self.playback_settings.raise_()

    def _settings_geometry(self) -> QRect:
        """Sheet over the right edge, from the top down to the control bar."""
        width = min(400, self._root.width())
        return QRect(self._root.width() - width, 0, width, self._controls_top())

    def _position_settings_panel(self) -> None:
        if self._settings_reveal.shown:
            self._settings_reveal.retarget(self._settings_geometry())
        else:
            self.playback_settings.setGeometry(self._settings_geometry())

    def _set_track_panel_visible(self, visible: bool) -> None:
        if visible:
            if self._info_reveal.shown:
                self._hide_info_panel()
            self._track_reveal.show(self._track_geometry())
        else:
            self._track_reveal.hide()

    def _track_geometry(self) -> QRect:
        """The track card floats above the right end of the control bar."""
        size = self.track_panel.sizeHint()
        width = min(max(size.width(), 420), max(0, self._root.width() - 32))
        return QRect(
            self._root.width() - width - 16, max(8, self._controls_top() - size.height() - 10),
            width, size.height(),
        )

    def _position_track_panel(self) -> None:
        self._track_reveal.retarget(self._track_geometry())

    def _refresh_action_icons(self) -> None:
        """Re-tint item-view icons after a light/dark change; the custom
        widgets read the theme whenever they paint."""
        if hasattr(self, "local_proxy"):
            self.local_proxy.invalidate()
        if hasattr(self, "stop_btn"):
            self.stop_btn.setIcon(theme.icon(Icons.stop, theme.current().text, 16))
        model = getattr(self, "server_model", None)
        if model is None:
            return
        def visit(parent):
            for row in range(parent.rowCount()):
                item = parent.child(row)
                kind = item.data(_SERVER_TYPE_ROLE)
                if kind in ("directory", "file"):
                    item.setIcon(theme.icon(Icons.folder if kind == "directory" else Icons.movie))
                visit(item)
        visit(model.invisibleRootItem())

    def changeEvent(self, event) -> None:
        super().changeEvent(event)
        if event.type() in (
            QEvent.PaletteChange,
            QEvent.ApplicationPaletteChange,
            QEvent.StyleChange,
        ):
            # Item-view icons are tinted for dark or light, not for the accent,
            # which changes the palette often while it follows the video.
            if getattr(self, "_icons_dark", None) != theme.current().dark:
                self._icons_dark = theme.current().dark
                self._refresh_action_icons()
            if getattr(self, "_controls_overlay", False):
                self._apply_overlay_palette()
        elif (event.type() == QEvent.WindowStateChange and hasattr(self, "_pacing_timer")
              and bool(event.oldState() & Qt.WindowFullScreen) != self.isFullScreen()):
            # Fullscreen from the compositor too (a Hyprland binding), not only
            # toggle_fullscreen: it settles the same way, and on leaving the
            # player hears at once (a second notice from toggle_fullscreen is
            # a no-op).
            self._fullscreen_settled = False
            self._pacing_timer.stop()
            self._apply_display_pacing()
            if self.isFullScreen():
                self._pacing_timer.start()
            else:
                self._fullscreen_hdr()

    @staticmethod
    def _bound_settings_combo(combo: QComboBox) -> None:
        """Keep a long entry from making the settings sheet wider than it shows.
        The opened list still grows to its longest entry."""
        combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        combo.setMinimumContentsLength(24)
        combo.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    @staticmethod
    def _bound_track_combo(combo: QComboBox) -> None:
        """Keep metadata labels from changing the transport's minimum width."""
        combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        combo.setMinimumContentsLength(10)
        combo.setMaximumWidth(220)
        combo.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)

    def _set_browse_root(self, path: str) -> None:
        p = Path(path).expanduser()
        if not p.is_dir():
            self.statusBar().showMessage(f"not a directory: {p}", 5000)
            return
        self.tree.setRootIndex(self.local_proxy.mapFromSource(self.fs_model.index(str(p))))
        self.path_edit.setText(str(p))
        self.settings.browse_dir = str(p)

    def on_up_dir(self) -> None:
        current = self.fs_model.filePath(self.local_proxy.mapToSource(self.tree.rootIndex())) or QDir.rootPath()
        self._set_browse_root(str(Path(current).parent))

    def _on_browser_toggled(self, visible: bool) -> None:
        self.settings.browser_visible = visible
        self._slide_browser(visible)

    def _apply_browser_visible(self, visible: bool) -> None:
        """Collapse/expand the file browser at once, remembering its width so
        it comes back to the same size. Fullscreen hides it too, without
        disturbing the toggle's remembered state."""
        self._stop_slide("sidebar")
        slot = self._sidebar_slot
        slot.hold(None)
        slot.setMinimumWidth(_SIDEBAR_MIN_WIDTH)
        if visible:
            slot.setVisible(True)
            self.split.setSizes(self._browser_sizes)
        else:
            sizes = self.split.sizes()
            if slot.isVisible() and sizes and sizes[0] >= _SIDEBAR_MIN_WIDTH:
                self._browser_sizes = sizes  # never a collapsed or mid-slide width
            slot.setVisible(False)

    # -- sliding chrome ---------------------------------------------------------
    # The sidebar, top bar and (around fullscreen) control bar slide rather
    # than pop, one step per presented frame (FrameAnimation), resizing the
    # video widget at each step, the same way in both directions. (Pinning
    # the video at its final size instead made the picture jump to that size
    # in one frame; while the pane resizes, MpvPlayerView draws the last
    # picture scaled.)

    def _stop_slide(self, key: str) -> None:
        running = self._slides.pop(key, None)
        if running is not None:
            running.stop()
            running.deleteLater()

    def _frame_paced(self) -> bool:
        """Whether animations can step on the video widget's presented frames.
        Offscreen/headless runs, the preview player and a window that is not
        on screen present none; those keep Qt's animation timer."""
        handle = self.windowHandle()
        return (not self.options.headless and hasattr(self.player, "frameSwapped")
                and self.player.isVisible() and handle is not None and handle.isExposed())

    def _frame_clock(self):
        """The presented-frame signal animations step on, or None (FrameAnimation).
        Asked as an animation starts, which can be inside a Qt virtual (an event
        filter): an exception there is a native crash, so a player already
        deleted at shutdown simply has no frames."""
        try:
            return self.player.frameSwapped if self._frame_paced() else None
        except RuntimeError:
            return None

    def _slide(self, key: str, start: int, end: int, apply, done, nudge: QWidget) -> None:
        self._stop_slide(key)
        animation = FrameAnimation(self, frames=self._frame_clock, nudge=nudge)
        animation.setDuration(theme.SLOW)
        animation.setEasingCurve(emphasized())
        animation.setStartValue(start)
        animation.setEndValue(end)
        applied = [None]

        def step(value: float) -> None:
            value = round(value)
            if value != applied[0]:  # each one is a layout pass
                applied[0] = value
                apply(value)
        animation.valueChanged.connect(step)

        def finished() -> None:
            if self._slides.get(key) is animation:
                del self._slides[key]
            animation.deleteLater()
            done()
        animation.finished.connect(finished)
        self._slides[key] = animation
        animation.start()

    def _slide_browser(self, visible: bool) -> None:
        slot = self._sidebar_slot
        if not self.isVisible():
            self._apply_browser_visible(visible)
            return
        sizes = self.split.sizes()
        current = sizes[0] if slot.isVisible() else 0
        if visible:
            target = self._browser_sizes[0]
        else:
            target = 0
            if current >= _SIDEBAR_MIN_WIDTH and "sidebar" not in self._slides:
                self._browser_sizes = sizes
        if current == target:
            self._apply_browser_visible(visible)
            return

        def apply(width: int) -> None:
            total = sum(self.split.sizes())  # live: the window may be resizing too
            width = max(1, min(width, total - 1))  # 0 would collapse the pane
            self.split.setSizes([width, total - width])

        self._stop_slide("sidebar")
        slot.hold(max(current, self._browser_sizes[0]))
        slot.setMinimumWidth(0)
        slot.setVisible(True)
        apply(max(1, current))
        self._slide("sidebar", current, target, apply, lambda: self._apply_browser_visible(visible), slot)

    def _apply_toolbar_visible(self, visible: bool) -> None:
        self._stop_slide("toolbar")
        self._toolbar_slot.hold(None)
        self._toolbar_slot.setFixedHeight(_TOP_BAR_HEIGHT)
        self._toolbar_slot.setVisible(visible)

    def _slide_toolbar(self, visible: bool) -> None:
        slot = self._toolbar_slot
        if not self.isVisible():
            self._apply_toolbar_visible(visible)
            return
        current = slot.height() if slot.isVisible() else 0
        target = _TOP_BAR_HEIGHT if visible else 0
        if current == target:
            self._apply_toolbar_visible(visible)
            return
        self._stop_slide("toolbar")
        slot.hold(_TOP_BAR_HEIGHT)
        slot.setFixedHeight(max(1, current))
        slot.setVisible(True)
        self._slide("toolbar", current, target, lambda height: slot.setFixedHeight(max(1, height)),
                    lambda: self._apply_toolbar_visible(visible), slot)

    # -- display pacing policy ----------------------------------------------------
    # With the setting on, the display paces video while the window is not
    # fullscreen and through fullscreen transitions; settled in fullscreen,
    # mpv keeps its own (audio) timing. Measured on battery (2026-10-07):
    # display pacing renders every refresh and costs ~3 W, and with gpu-hq
    # scalers (from mpv.conf, then read) mpv could not render every 120 Hz
    # refresh at fullscreen size
    # (~17% missed: ~360 mistimed frames a minute). Audio timing already lands
    # 24 fps on a 120 Hz cadence 99.6% of the time. mpv switches within
    # ~0.2 s either way without dropping a frame.

    def _apply_display_pacing(self) -> None:
        if not hasattr(self.player, "set_display_rate_reporting"):
            return
        self.player.set_display_rate_reporting(self.settings.display_sync and not self._fullscreen_settled)

    @property
    def fullscreen_settled(self) -> bool:
        """Fullscreen, and its slides have ended (the player reloads onto the
        HDR surface for the compositor's switch only then)."""
        return self._fullscreen_settled

    def _on_fullscreen_settled(self) -> None:
        if self.isFullScreen():
            self._fullscreen_settled = True
            self._apply_display_pacing()
            self._fullscreen_hdr()  # after the slides: a reload mid-transition would hitch

    def _fullscreen_hdr(self) -> None:
        # On a screen the compositor switches to HDR for a fullscreen HDR
        # surface (Hyprland), an HDR video moves to the surface or back.
        if hasattr(self.player, "fullscreen_changed"):
            self.player.fullscreen_changed()

    def toggle_fullscreen(self) -> None:
        entering = not self.isFullScreen()
        self._pacing_timer.stop()
        self._fullscreen_settled = False
        self._apply_display_pacing()  # leaving: paced by the display again
        if entering:
            self._pacing_timer.start()  # entering: hand timing back once settled
        self.tracks_btn.setChecked(False)
        self._track_reveal.hide_now()  # the bar they hang from is about to move
        self._hide_info_panel(now=True)
        self.fullscreen_btn.set_icon(Icons.fullscreen_exit if entering else Icons.fullscreen)
        # The video follows the chrome at every step rather than being pinned
        # at its final size: pinning made it jump to that size in one frame
        # (28% in scale and 144 px entering, 22% leaving). Each step resizes
        # it, ~1 ms now that mpv renders at frame time (~80 ms before).
        if entering:
            self._settings_visible_before_fullscreen = self._settings_reveal.shown \
                or self.playback_settings.isVisible()
            self._settings_reveal.hide_now()
            self._was_maximized = self.isMaximized()
            # The transport bar becomes a pointer-revealed overlay in
            # fullscreen rather than just vanishing; everything else slides away.
            self._slide_toolbar(False)
            self._slide_browser(False)
            self._enter_overlay_controls()
            self.showFullScreen()
            self._show_player_cursor()
            self.player.setFocus()  # keys (Space/F/arrows) go to the video
        else:
            self._exit_overlay_controls()
            self.playback_settings.setVisible(self._settings_visible_before_fullscreen)
            if self._was_maximized:
                self.showMaximized()
            else:
                self.showNormal()
            self._slide_toolbar(True)
            self._slide_browser(self.browser_toggle.isChecked())
            # At once: the compositor puts the screen back in SDR ~1 s after
            # fullscreen ends, and the HDR surface would clip there.
            self._fullscreen_hdr()

    def keyPressEvent(self, event) -> None:
        # Unhandled keys from the player view propagate up to here.
        if event.key() == Qt.Key_Escape:
            # Innermost first: the track card, the info card, the settings sheet,
            # fullscreen.
            if self.tracks_btn.isChecked():
                self.tracks_btn.setChecked(False)
                return
            if self._info_reveal.shown:
                self._hide_info_panel()
                return
            if self._settings_reveal.shown:
                self._set_settings_visible(False)
                return
            if self.isFullScreen():
                self.toggle_fullscreen()
                return
        super().keyPressEvent(event)

    # -- fullscreen control overlay ---------------------------------------------

    def _enter_overlay_controls(self) -> None:
        """Float the transport bar over the bottom of the video, hidden until
        the pointer nears the bottom edge (see _on_player_mouse_moved)."""
        if self._controls_overlay:
            return
        self._controls_overlay = True
        self.fullscreen_settings_btn.setVisible(True)
        # Taken out of the layout but left a child of the root, floating over
        # the video like the track card. Re-parenting it onto the QOpenGLWidget
        # left it visible to Qt yet missing from the composited frame.
        sliding = self._controls_dock_h  # reversing a transition midway
        self._controls_layout.removeWidget(self.controls_panel)
        self.controls_panel.overlay = True
        self._apply_overlay_palette()
        if self.isVisible():
            # Slides off the bottom from where it was docked as the video
            # grows into its place.
            self._controls_reveal.show_now(self._overlay_geometry())
            start = self.controls_panel.height() if sliding is None else sliding
            self._slide_controls_dock(start, 0, 0, self._controls_slid_away)
        else:
            self._controls_reveal.hide_now()
            self._position_overlay()
            self.controls_panel.raise_()

    def _apply_overlay_palette(self) -> None:
        # Keep foreground, disabled text, control surfaces and focus colors in
        # the same palette. A fixed dark background made a light theme's black
        # labels disappear in fullscreen.
        palette = QPalette(self.palette())
        backdrop = palette.color(QPalette.Window)
        backdrop.setAlpha(240)
        palette.setColor(QPalette.Window, backdrop)
        self.controls_panel.setPalette(palette)

    def _exit_overlay_controls(self) -> None:
        if not self._controls_overlay:
            return
        self._controls_overlay = False
        self.fullscreen_settings_btn.setVisible(False)
        self._controls_timer.stop()
        self._cursor_timer.stop()
        self.player.unsetCursor()
        height = self.controls_panel.height()
        sliding = self._controls_dock_h  # reversing a transition midway
        self.controls_panel.overlay = False
        self.controls_panel.setPalette(QPalette())
        if self.isVisible():
            # Rises from the bottom (or, already revealed, stays put) as the
            # video yields its space, then docks exactly where it is.
            revealed = self._controls_reveal.shown and (sliding is None or self._controls_dock_floor)
            floor = height if revealed else 0
            self._controls_reveal.show_now(self._overlay_geometry())
            self._slide_controls_dock(sliding or 0, height, floor, self._dock_controls)
        else:
            self._dock_controls()

    def _dock_controls(self) -> None:
        self._controls_reveal.hide_now()
        self._controls_layout.insertWidget(1, self.controls_panel)  # below the video
        self.controls_panel.show()

    def _controls_slid_away(self) -> None:
        if self._controls_dock_floor:  # the pointer called it back meanwhile
            self._controls_reveal.retarget(self._overlay_geometry())
            return
        # Hidden in its overlay place until the pointer nears the bottom.
        self._controls_reveal.hide_now()
        self._controls_reveal.retarget(self._overlay_geometry())

    def _slide_controls_dock(self, start: int, end: int, floor: int, done) -> None:
        dock = self._controls_dock

        def apply(height: int) -> None:
            self._controls_dock_h = height
            dock.setFixedHeight(max(1, height))  # 1, not 0: it keeps presenting frames
            self._controls_reveal.retarget(self._overlay_geometry())

        def landed() -> None:
            self._controls_dock_h = None
            dock.hide()
            done()

        self._stop_slide("controls")
        self._controls_dock_floor = floor
        dock.show()
        apply(start)
        self._slide("controls", start, end, apply, landed, dock)

    def _position_overlay(self) -> None:
        geometry = self._overlay_geometry()
        if self._controls_reveal.shown:
            self._controls_reveal.retarget(geometry)
        else:
            self.controls_panel.setGeometry(geometry)

    def _overlay_geometry(self) -> QRect:
        h = self.controls_panel.height()  # fixed; the layout's hint is shorter
        shown = h if self._controls_dock_h is None else max(self._controls_dock_h, self._controls_dock_floor)
        return QRect(0, self._root.height() - shown, self._root.width(), h)

    def _on_player_mouse_moved(self, x: int, y: int) -> None:
        if not (self._controls_overlay and self.isFullScreen()):
            return
        self._show_player_cursor()
        reveal_zone = self.controls_panel.height() + 48
        if y >= self.player.height() - reveal_zone:
            self._reveal_controls()

    def _show_player_cursor(self) -> None:
        self.player.unsetCursor()
        if self._controls_overlay:
            self._cursor_timer.start()

    def _pointer_over_controls(self) -> bool:
        for panel in (self.controls_panel, self.track_panel):
            if panel.isVisible() and panel.rect().contains(panel.mapFromGlobal(QCursor.pos())):
                return True
        return False

    def _auto_hide_cursor(self) -> None:
        if not self._controls_overlay:
            return
        if self._slider_down or self._settings_reveal.shown or self._pointer_over_controls():
            self._cursor_timer.start()
            return
        self.player.setCursor(Qt.BlankCursor)

    def _reveal_controls(self) -> None:
        if self._controls_dock_h is not None and not self._controls_dock_floor:
            # Called back while it slides off: it rises from where it is, over
            # the video that keeps growing beneath. (The pointer often rests
            # there, having just pressed the fullscreen button.)
            self._controls_dock_floor = self.controls_panel.height()
            self._controls_reveal.reanchor(self._overlay_geometry())
            self._controls_reveal.show(self._overlay_geometry())
        elif not self._controls_reveal.shown:
            self._controls_reveal.show(self._overlay_geometry())  # slides up
        self._controls_timer.start()

    def _auto_hide_controls(self) -> None:
        if not self._controls_overlay:
            return
        # Keep the bar up while the pointer rests on it or is dragging the seek
        # slider — the player sees no motion there to keep the timer alive —
        # and while the settings sheet, which its button opened, is out.
        if self._slider_down or self._settings_reveal.shown or self._pointer_over_controls():
            self._controls_timer.start()
            return
        self.tracks_btn.setChecked(False)
        self._controls_reveal.hide()  # slides back down

    def eventFilter(self, obj, event) -> bool:
        if obj is self.player and event.type() == QEvent.Enter:
            self._show_player_cursor()
        elif obj is self.player and event.type() == QEvent.Leave:
            self._cursor_timer.stop()
            self.player.unsetCursor()
        if obj is self.player and event.type() == QEvent.MouseButtonPress:
            self.tracks_btn.setChecked(False)
            if self._info_reveal.shown:
                self._hide_info_panel()
        if obj is self._now_playing:
            kind = event.type()
            if kind == QEvent.Enter:
                self.now_title.set_highlighted(self._now_info is not None)
            elif kind == QEvent.Leave:
                self.now_title.set_highlighted(self._info_reveal.shown)
            elif kind == QEvent.MouseButtonRelease and event.button() == Qt.LeftButton:
                self._toggle_info_panel()
        if obj is self.player and event.type() == QEvent.Resize:
            self._position_idle_guidance()
            self.video_notice.reposition()
        if obj is self._root and event.type() == QEvent.Resize:
            if self._controls_overlay or self._controls_dock_h is not None:
                self._position_overlay()
            if self._track_reveal.shown:
                self._position_track_panel()
            if self._info_reveal.shown:
                self._info_reveal.retarget(self._info_geometry())
            if self.playback_settings.isVisible():
                self._position_settings_panel()
        return super().eventFilter(obj, event)

    def _position_idle_guidance(self) -> None:
        self.idle_hint.setGeometry(self.player.rect())
        self.video_overlay.setGeometry(self.player.rect())

    def _update_idle_guidance(self) -> None:
        if self._session_source is not None:
            self.idle_hint.hide()
            return
        if self.client is None and not self.pair_code_edit.isHidden():
            text = ("Pair with your server\n\nIt only lets in paired devices. Have it show a code "
                    "(relay-server --pair), then enter that above.")
        elif self.client is None:
            text = "Connect to your server\n\nEnter its address above, then choose a video from the file browser."
        else:
            location = "Local or Server" if self._server_caps.get("library") else "the file browser"
            text = f"Choose a video\n\nDouble-click a file in {location} to start streaming."
        self.idle_hint.setText(text)
        self._position_idle_guidance()
        self.idle_hint.show()

    def _show_audio_output(self, volume: int, muted: bool) -> None:
        self.volume_slider.blockSignals(True)
        self.volume_slider.setMaximum(max(self.volume_slider.maximum(), volume))
        self.volume_slider.setValue(volume)
        self.volume_slider.blockSignals(False)
        self.volume_slider.setToolTip(f"Volume: {volume}%")
        self.mute_btn.blockSignals(True)
        self.mute_btn.setChecked(muted)
        self.mute_btn.blockSignals(False)
        self.mute_btn.set_icon(
            Icons.volume_off if muted or volume <= 0
            else Icons.volume_low if volume < 50 else Icons.volume_high)
        self.mute_btn.setToolTip("Unmute (M)" if muted else "Mute (M)")
        self.mute_btn.setAccessibleName("Unmute" if muted else "Mute")

    def _on_volume_requested(self, volume: int) -> None:
        self.player.set_volume(volume)
        self._show_audio_output(volume, self.mute_btn.isChecked())

    def _on_mute_requested(self, muted: bool) -> None:
        self.player.set_muted(muted)
        self._show_audio_output(self.volume_slider.value(), muted)

    def _host_port(self) -> tuple[str, int]:
        return _parse_server_address(self.host_edit.text())

    def _set_opening(self, active: bool, text: str = "") -> None:
        """Show/hide the indeterminate busy bar while a session opens."""
        self.open_progress.setVisible(active)
        self.idle_hint.set_busy(active)
        if active and text:
            self.statusBar().showMessage(text)
            self.idle_hint.setText(f"Preparing playback…\n\n{text}")
            self.idle_hint.show()
        self._update_loading()

    def _update_loading(self) -> None:
        """Busy ring over the video while a frame the user asked for is still
        on its way: the first frame of a session, a seek, or a rebuffer. While
        the guidance card is up, its own ring covers session opening."""
        self.video_overlay.set_busy(
            self._session_source is not None and self.idle_hint.isHidden()
            and (self._awaiting_first_frame or self._pending_seek_s is not None or self._buffering)
        )

    def _on_open_progress(self, msg: dict) -> None:
        """session_progress from the server (e.g. TensorRT engine build)."""
        message = msg.get("message") or "preparing session…"
        elapsed = msg.get("elapsed_s")
        if isinstance(elapsed, (int, float)):
            message = f"{message} ({elapsed:.0f} s)"
        self._set_opening(True, message)

    def _on_seek_progress(self, msg: dict) -> None:
        """seek_progress from the server: the new epoch has produced nothing
        yet. Keep the status bar honest instead of letting the "seeking to X"
        message time out into silence while the server decodes."""
        elapsed = msg.get("elapsed_s")
        discarded = msg.get("frames_discarded")
        text = "seeking…"
        if msg.get("stage") == "subtitle_index":
            text = "Indexing subtitles for this seek…"
            indexed_s = msg.get("subtitle_indexed_s")
            if isinstance(indexed_s, (int, float)):
                text += f" read through {_format_time(indexed_s)}"
        elif isinstance(discarded, int) and discarded:
            text = f"seeking… (server decoded past {discarded} frames)"
        if isinstance(elapsed, (int, float)):
            text = f"{text} {elapsed:.1f} s"
        self.statusBar().showMessage(text, 3000)

    def _error(self, title: str, message: str) -> None:
        self.client_log.record("error", title=title, message=message)
        self.statusBar().showMessage(message, 10_000)
        # Non-modal on purpose: a modal dialog spins the Qt event loop inside
        # whatever coroutine raised the error, and qasync then re-enters
        # asyncio tasks reentrantly ("Cannot enter into task ...").
        box = QMessageBox(QMessageBox.Warning, title, message, QMessageBox.Ok, self)
        box.setAttribute(Qt.WA_DeleteOnClose)
        box.setModal(False)
        box.show()

    async def _adopt_connected_client(
        self, client: RelayClient, caps: dict, *, after_session: bool = False,
    ) -> None:
        """Install a connected control client and reflect its capabilities.
        ``after_session``: the reconnect that follows a confirmed teardown."""
        self._capture_browser()
        endpoint = server_identity(client.host, client.port, caps.get("server_id"))
        if not after_session or endpoint != self._browser_endpoint:
            self._server_fixed_buffer = False
        self._browser_endpoint = endpoint
        self.client = client
        self._server_caps = dict(caps)
        client.on_progress = self._on_open_progress
        client.on_seek_progress = self._on_seek_progress
        client.on_disconnected = lambda: self._on_control_lost(client)
        client.on_reconnecting = lambda: self._on_control_resuming(client)
        client.on_reconnected = lambda: self._on_control_resumed(client)
        client.on_media_lost = lambda: self._on_media_lost(client)
        client.on_media_reattached = lambda: self._on_media_reattached(client)
        self.settings.server_host, self.settings.server_port = client.host, client.port
        if self.downloads is not None:
            self.downloads.server_seen(client.host, client.port, caps.get("server_id"))
        # Keep the saved model only once one was chosen; a fresh install
        # takes the server's first entry (Auto when it offers one), as does a
        # saved model the server no longer lists.
        current = self.settings.model if self.settings.model_chosen else ""
        self.model_combo.clear()
        self.model_combo.addItems([m["name"] for m in caps["models"]])
        if current:
            self.model_combo.setCurrentText(current)
        selected_tier = self.settings.quality_tier
        quality_options = caps.get("quality_options") or [
            {"id": tier, "label": tier} for tier in caps.get("quality_tiers", [])
        ]
        self.tier_combo.blockSignals(True)
        self.tier_combo.clear()
        for option in quality_options:
            self.tier_combo.addItem(option.get("label", option["id"]), option["id"])
        tier_index = self.tier_combo.findData(selected_tier)
        if tier_index < 0 and self.tier_combo.count():
            tier_index = 0
        self.tier_combo.setCurrentIndex(tier_index)
        self.tier_combo.blockSignals(False)
        selected_resize = self.settings.resize_algorithm or None
        self.resize_combo.blockSignals(True)
        self.resize_combo.clear()
        default_resize = caps.get("default_resize_algorithm", "lanczos")
        self.resize_combo.addItem(f"Server default ({default_resize})", None)
        for algorithm in caps.get("resize_algorithms", ["lanczos"]):
            self.resize_combo.addItem(algorithm, algorithm)
        resize_index = self.resize_combo.findData(selected_resize)
        self.resize_combo.setCurrentIndex(resize_index if resize_index >= 0 else 0)
        self.resize_combo.blockSignals(False)
        self._show_connection(f"connected: {caps['server_name']}", connected=True)
        self._update_idle_guidance()
        if self._session_source is None:
            self.statusBar().showMessage("Choose a video from the file browser.")
        elif self.statusBar().currentMessage() == _RECONNECTING_NOTE:
            self.statusBar().showMessage("Reconnected to the server", 4000)
        if caps.get("library"):
            self._ensure_server_tab()
            # Connecting runs as a playback transition, which starting a video
            # cancels. The listing is the browser's, not the transition's: let
            # it finish (shielded, as its own task) rather than strand the
            # Server tab on its loading placeholder.
            await asyncio.shield(self._refresh_server_library())
        else:
            self._remove_server_tab()

    def _ensure_server_tab(self) -> None:
        if self.server_browser_panel is not None:
            return
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        refresh = IconButton(Icons.refresh, size=30, icon_size=18)
        refresh.setToolTip("Refresh the server library")
        row = QHBoxLayout()
        row.setContentsMargins(20, 0, 12, 0)
        row.addWidget(_hint_label("Server library", "dim"))
        row.addStretch(1)
        row.addWidget(refresh)
        placeholder = _hint_label("Loading server library…")
        placeholder.setAlignment(Qt.AlignCenter)
        placeholder.setWordWrap(True)
        tree = BrowserTree()
        model = QStandardItemModel(tree)
        tree.setModel(model)
        tree.setHeaderHidden(True)
        tree.setVisible(False)
        layout.addLayout(row)
        layout.addWidget(placeholder)
        tree_box = QVBoxLayout()
        tree_box.setContentsMargins(8, 0, 4, 0)
        tree_box.addWidget(tree)
        layout.addLayout(tree_box, stretch=1)

        self.server_browser_panel = panel
        self.server_tree = tree
        self.server_model = model
        self.server_placeholder = placeholder
        self.server_refresh_btn = refresh
        refresh.clicked.connect(self.on_refresh_server_library)
        tree.doubleClicked.connect(self.on_server_file_activated)
        tree.expanded.connect(self.on_server_directory_expanded)
        tree.setContextMenuPolicy(Qt.CustomContextMenu)
        tree.customContextMenuRequested.connect(self._server_history_menu)
        tree.expanded.connect(lambda _: self._browser_save_timer.start())
        tree.collapsed.connect(lambda _: self._browser_save_timer.start())
        tree.selectionModel().currentChanged.connect(lambda *_: self._browser_save_timer.start())
        tree.verticalScrollBar().valueChanged.connect(lambda _: self._browser_save_timer.start())
        self.browser_panel.insertTab(1, panel, "Server")

    def _remove_server_tab(self) -> None:
        self._capture_browser()
        self._listing_generation += 1
        self._restoring_browser = False
        panel = self.server_browser_panel
        if panel is not None:
            index = self.browser_panel.indexOf(panel)
            if index >= 0:
                # Signals off: "Server" stays the saved tab for the next connection.
                self.browser_panel.blockSignals(True)
                if self.browser_panel.currentIndex() == index:
                    self.browser_panel.setCurrentWidget(self.local_browser_panel)
                self.browser_panel.removeTab(index)
                self.browser_panel.blockSignals(False)
            panel.deleteLater()
        self.server_browser_panel = None
        self.server_tree = None
        self.server_model = None
        self._listing_endpoint = None
        self.server_placeholder = None
        self.server_refresh_btn = None

    def _append_server_node(self, parent: QStandardItem, node: dict) -> None:
        is_dir = node.get("type") == "directory"
        icon = theme.icon(Icons.folder if is_dir else Icons.movie)
        label = node.get("name", "")
        item = QStandardItem(icon, label if is_dir else self._shown_name(label))
        if not is_dir:
            entry = self.history.entries.get(self._key_for("server_file", node.get("path", "")))
            item.setToolTip(f"{label}  —  {entry.description}" if entry else label)
            if entry:
                item.setData(entry.progress, PROGRESS_ROLE)
        item.setEditable(False)
        item.setData(node.get("path", ""), Qt.UserRole)
        item.setData(node.get("type"), _SERVER_TYPE_ROLE)
        parent.appendRow(item)
        if is_dir:
            item.setData(False, _SERVER_LOADED_ROLE)
            placeholder = QStandardItem("Loading…")
            placeholder.setEditable(False)
            placeholder.setData("placeholder", _SERVER_TYPE_ROLE)
            item.appendRow(placeholder)

    def _append_server_more(
        self, parent: QStandardItem, path: str, cursor: str,
    ) -> None:
        item = QStandardItem("Load more…")
        item.setEditable(False)
        item.setData(path, Qt.UserRole)
        item.setData("more", _SERVER_TYPE_ROLE)
        item.setData(cursor, _SERVER_CURSOR_ROLE)
        parent.appendRow(item)

    async def _load_server_page(
        self, parent: QStandardItem, path: str, *, cursor: str | None = None,
        reset: bool = False,
    ) -> None:
        client = self.client
        if client is None or self.server_model is None:
            return
        generation = self._listing_generation
        if reset:
            parent.removeRows(0, parent.rowCount())
        page = await client.fetch_library_page(
            path, cursor=cursor, limit=_SERVER_PAGE_SIZE, **self._server_sort_kwargs(),
        )
        if client is not self.client or self.server_model is None or generation != self._listing_generation:
            return
        root = page["tree"]
        for node in root.get("children", []):
            self._append_server_node(parent, node)
        if page["next_cursor"] is not None:
            self._append_server_more(parent, path, page["next_cursor"])
        parent.setData(True, _SERVER_LOADED_ROLE)

    @asyncSlot("QModelIndex")
    async def on_server_directory_expanded(self, index) -> None:
        if index.data(_SERVER_TYPE_ROLE) != "directory":
            return
        item = self.server_model.itemFromIndex(index) if self.server_model is not None else None
        if item is None or item.data(_SERVER_LOADED_ROLE):
            return
        item.setData(True, _SERVER_LOADED_ROLE)
        generation = self._listing_generation
        try:
            await self._load_server_page(item, item.data(Qt.UserRole), reset=True)
        except Exception as err:
            if generation != self._listing_generation:
                return
            item.removeRows(0, item.rowCount())
            error = QStandardItem(f"Could not load folder: {err}")
            error.setEditable(False)
            error.setData("error", _SERVER_TYPE_ROLE)
            item.appendRow(error)

    @asyncSlot()
    async def on_refresh_server_library(self) -> None:
        await self._refresh_server_library()

    async def _refresh_server_library(self) -> None:
        """The slot above for code that waits for it: calling a slot returns
        its task only up to qasync 0.28, and None from 0.29 on."""
        client = self.client
        if client is None or self.server_browser_panel is None:
            return
        assert self.server_placeholder is not None
        assert self.server_tree is not None
        assert self.server_model is not None
        self._capture_browser()
        self._listing_generation += 1
        generation = self._listing_generation
        context = self.browser_state.context(self._browser_endpoint)
        self._restoring_browser = True
        self.server_placeholder.setText("Loading server library…")
        self.server_placeholder.setVisible(True)
        self.server_tree.setVisible(False)
        try:
            page = await client.fetch_library_page(limit=_SERVER_PAGE_SIZE, **self._server_sort_kwargs())
        except asyncio.CancelledError:
            # CancelledError is no Exception: without this the tab kept saying
            # it was loading and browser state was never saved again.
            if generation == self._listing_generation:
                if self.server_placeholder is not None:
                    self.server_placeholder.setText("Server library not loaded. Refresh to load it.")
                self._restoring_browser = False
            raise
        except Exception as err:
            if client is self.client and self.server_placeholder is not None and generation == self._listing_generation:
                self.server_placeholder.setText(f"Could not load server library:\n{err}")
                self._restoring_browser = False
            return
        if client is not self.client or self.server_model is None or generation != self._listing_generation:
            return
        self.server_model.clear()
        self._listing_endpoint = self._browser_endpoint
        invisible = self.server_model.invisibleRootItem()
        root = page["tree"]
        for node in root.get("children", []):
            self._append_server_node(invisible, node)
        if page["next_cursor"] is not None:
            self._append_server_more(invisible, "", page["next_cursor"])
        if self.server_model.rowCount() == 0:
            self.server_placeholder.setText("Server library is empty.")
            self._restoring_browser = False
            return
        self.server_placeholder.setVisible(False)
        self.server_tree.setVisible(True)
        try:
            await restore_server_tree(context, self.server_tree, self.server_model,
                self._load_server_page,
                lambda: client is self.client and generation == self._listing_generation,
                type_role=_SERVER_TYPE_ROLE, loaded_role=_SERVER_LOADED_ROLE, cursor_role=_SERVER_CURSOR_ROLE)
            if generation == self._listing_generation and self.browser_state.tab == "Server":
                self.browser_panel.setCurrentWidget(self.server_browser_panel)
        except Exception as err:
            if generation == self._listing_generation:
                self.statusBar().showMessage(f"Could not restore library position: {err}", 5000)
        finally:
            if generation == self._listing_generation:
                self._restoring_browser = False

    def _server_sort_kwargs(self):
        supported = self._server_caps.get("library_sort", [])
        sort = self.settings.browser_sort
        self.sort_combo.setToolTip("Directories first. Server uses name order if the selected sort is unsupported."
                                   if sort not in supported else "Sort the libraries and finished downloads; directories stay first")
        return {"sort": sort} if sort in supported else {}

    @asyncSlot(int)
    async def on_sort_changed(self, _index):
        self.settings.browser_sort = self.sort_combo.currentData()
        self.local_proxy.set_order(self.settings.browser_sort)
        self._show_downloads()
        if self.server_browser_panel is not None:
            await self._refresh_server_library()

    # -- slots -----------------------------------------------------------------------

    @asyncSlot()
    async def on_connect(self) -> None:
        await self._run_transition(self._connect, playback=self._playing_download is None)

    def _on_control_lost(self, lost) -> None:
        """The control connection ended on its own (server restart, suspend,
        network drop). With nothing playing, or a download, which needs no
        server, replace it quietly so the next play does not fail on a
        connection that only looked alive. A live session normally fails by
        itself, because its downlink ends too."""
        if lost is not self.client or self._closing:
            return
        if self._session_source not in (None, "local"):
            # The session could not be resumed (or was not resumable), and the
            # server ends it with its control connection. After a suspend or a
            # silent network drop the media sockets can stay half-open
            # instead, and playback would buffer forever.
            asyncio.get_running_loop().call_later(
                _CONTROL_LOSS_GRACE_S, self._fail_orphaned_session, lost)
            return
        if self._transitioning or (self._session_source is not None and self._playing_download is None):
            return
        self.client_log.record("control_lost", host=lost.host, port=lost.port)
        asyncio.ensure_future(self._run_transition(
            lambda: self._replace_lost_client(lost), playback=self._playing_download is None))

    def _on_control_resuming(self, client) -> None:
        """The control connection of a resumable session was lost: the
        client is resuming it (PROTOCOL §1.2) while playback goes on from
        what is buffered."""
        if client is not self.client or self._closing:
            return
        session = getattr(client, "session", None)
        self.client_log.record(
            "control_resuming", host=client.host, port=client.port,
            session=getattr(session, "session_id", None))
        self._keep_up.restart()  # what stalls now is not a slow stream
        self.statusBar().showMessage(_RESUMING_NOTE)

    def _on_control_resumed(self, client) -> None:
        if client is not self.client or self._closing:
            return
        session = getattr(client, "session", None)
        self.client_log.record(
            "control_resumed", host=client.host, port=client.port,
            session=getattr(session, "session_id", None))
        if self.statusBar().currentMessage() == _RESUMING_NOTE:
            self.statusBar().showMessage("Reconnected to the server", 4000)

    def _on_media_lost(self, client) -> None:
        """A connection that carries this playback's video was lost: the
        client is replacing it (PROTOCOL §1.3) while the buffer plays."""
        if client is not self.client or self._closing:
            return
        self.client_log.record(
            "media_lost", position=self._position_s, session=client.session.session_id)
        self.statusBar().showMessage(_REATTACHING_NOTE)

        def tell() -> None:
            if client is self.client and client.reattaching and not self._closing:
                self.video_notice.show_text(_REATTACHING_NOTE, stay=True)
        asyncio.get_running_loop().call_later(_REATTACHING_NOTICE_S, tell)

    def _on_media_reattached(self, client) -> None:
        """The video goes on where the viewer is, or was going to."""
        if client is not self.client or self._closing or client.session is None:
            return
        if self._transitioning:
            # Still opening it (or already leaving it, when nothing is left
            # to do then): the stream needs this seek, so ask again.
            asyncio.get_running_loop().call_later(0.25, self._on_media_reattached, client)
            return
        self._clear_media_note()

        async def go_on() -> None:
            # Read here: the viewer can seek before this task starts.
            target = self._pending_seek_s if self._pending_seek_s is not None else self._position_s
            self.client_log.record("media_reattached", position=target)
            await self._seek_to_seconds(target, announce=False, allow_cache=False)
        asyncio.ensure_future(go_on())

    def _clear_media_note(self) -> None:
        if self.statusBar().currentMessage() == _REATTACHING_NOTE:
            self.statusBar().clearMessage()
        if self.video_notice.text() == _REATTACHING_NOTE:
            self.video_notice.dismiss()

    def _fail_orphaned_session(self, lost) -> None:
        if (lost is not self.client or self._closing
                or self._session_source in (None, "local")):
            return  # it failed or was stopped by itself meanwhile
        self._on_player_failed("The connection to the server was lost")

    async def _replace_lost_client(self, lost) -> None:
        if lost is not self.client:
            return
        self.statusBar().showMessage(_RECONNECTING_NOTE)
        refused = False
        # After a resume the network can take a moment to come back.
        for delay in _RECONNECT_DELAYS_S:
            if delay:
                await asyncio.sleep(delay)
            if lost is not self.client or self._closing:
                return
            client = self._new_client(lost.host, lost.port)
            try:
                # Bounded: a silent path would otherwise hold Stop or Play
                # for the library's connection timeouts, three times over.
                caps = await asyncio.wait_for(
                    client.connect(), _UNCONFIRMED_RECONNECT_TIMEOUT_S)
            except asyncio.CancelledError:
                await client.close()
                raise
            except Exception as err:
                await client.close()
                refused = _pairing_required(err)
                if refused:
                    break
                continue
            await lost.close()
            await self._adopt_connected_client(client, caps)
            return
        if lost is self.client:
            await self._connect()  # still set: this is the disconnect branch
            if refused:
                self._ask_to_pair()
                return
            self.statusBar().showMessage(
                "Lost the connection to the server. Connect again to continue.")

    async def _connect(self) -> None:
        if self.client is not None:
            if self._playing_download is None:  # which needs no server
                await self._teardown_session()
            if self.client is not None:
                await self.client.close()
            self.client = None
            self._remove_server_tab()
            self._show_connection("disconnected", connected=False)
            self._update_idle_guidance()
            return
        try:
            host, port = self._host_port()
        except ValueError as err:
            self.host_edit.setFocus()
            self.host_edit.selectAll()
            self._error("Invalid server address", str(err))
            return
        client = self._new_client(host, port)
        address = self.host_edit.text()
        code = "" if self.pair_code_edit.isHidden() else self.pair_code_edit.text().strip()
        saved = True
        try:
            if code:
                self.connect_btn.setEnabled(False)  # a code works only once
                try:
                    client.credential = await pair(
                        client.base_url, code, f"{platform.node() or 'Desktop'} (desktop player)")
                finally:
                    self.connect_btn.setEnabled(True)
                try:
                    self.credentials.set(host, port, client.credential)
                except OSError as err:
                    saved = False
                    self.client_log.record("credential_not_saved", error=type(err).__name__)
                if self.host_edit.text() != address:
                    await client.close()  # another server was entered meanwhile
                    return
                self._show_pairing(False)
            caps = await client.connect()
        except asyncio.CancelledError:
            await client.close()
            raise
        except PairingError as err:
            await client.close()
            if self.host_edit.text() != address:
                return
            self.pair_code_edit.selectAll()
            self.pair_code_edit.setFocus()
            self.statusBar().showMessage(str(err), 10_000)
            return
        except Exception as err:
            await client.close()
            # The answer of another server than the one entered by now must not
            # ask for a code beside that one's address, or interrupt the typing.
            if self.host_edit.text() != address:
                return
            if _pairing_required(err):
                self._ask_to_pair()
                return
            self._error("Connection failed", f"Could not reach {host}:{port}\n{err}")
            return
        if self.host_edit.text() != address:
            await client.close()
            return
        await self._adopt_connected_client(client, caps)
        if not saved:
            self.statusBar().showMessage(
                "Paired until you close the player: the credential could not be saved.", 10_000)

    @asyncSlot("QModelIndex")
    async def on_file_activated(self, index) -> None:
        path = self.fs_model.filePath(self.local_proxy.mapToSource(index))
        if Path(path).is_dir():
            return
        if self.client is None:
            self._error("Not connected", "Connect to an upscale server first.")
            return
        self.settings.browse_dir = str(Path(path).parent)
        await self._start_session(path, source="uplink")

    @asyncSlot("QModelIndex")
    async def on_server_file_activated(self, index) -> None:
        node_type = index.data(_SERVER_TYPE_ROLE)
        if node_type == "more":
            if self.server_model is None:
                return
            item = self.server_model.itemFromIndex(index)
            parent = item.parent() or self.server_model.invisibleRootItem()
            path = item.data(Qt.UserRole)
            cursor = item.data(_SERVER_CURSOR_ROLE)
            parent.removeRow(item.row())
            generation = self._listing_generation
            try:
                await self._load_server_page(parent, path, cursor=cursor)
            except Exception as err:
                if generation != self._listing_generation:
                    return
                error = QStandardItem(f"Could not load more: {err}")
                error.setEditable(False)
                error.setData("error", _SERVER_TYPE_ROLE)
                parent.appendRow(error)
            return
        if node_type != "file":
            return
        path = index.data(Qt.UserRole)
        if not path:
            return
        if self.client is None:
            self._error("Not connected", "Connect to an upscale server first.")
            return
        await self._start_session(path, source="server_file")

    async def _run_transition(self, operation, *, playback: bool = True):
        """Run ``operation`` as the newest intent. ``playback=False``: it only
        concerns the connection, beside a download that plays on whatever
        becomes of it."""
        if playback:
            self._save_history()
        async def run():
            self._transitioning = playback
            try:
                return await operation()
            except asyncio.CancelledError:
                if playback:
                    await self._teardown_session()
                raise
            except Exception as err:
                self._error("Playback transition failed", str(err))
                if playback:
                    await self._teardown_session()
            finally:
                self._transitioning = False
                if self._session_source is None:
                    self.play_btn.setEnabled(False)
                    self.stop_btn.setEnabled(False)
        return await self.transitions.run(run)

    def _remember_unreleased(self, err: TeardownNotConfirmedError, host: str, port: int) -> bool:
        """Note the session an unacknowledged teardown named, if it named one."""
        session_id = getattr(err, "session_id", None)
        if session_id is None:
            return False
        self._unreleased_session = (session_id, host, port)
        self._unreleased_resume_token = getattr(err, "resume_token", None)
        self._unreleased_server_id = getattr(err, "server_id", None)
        self.client_log.record("teardown_unconfirmed", session=session_id, host=host, port=port)
        return True

    def _stop_unconfirmed(self, reason: str) -> None:
        """The hard stop: a replacement session could overlap a wedged NVENC owner."""
        self.client = None
        self._remove_server_tab()
        self._show_connection("server teardown unconfirmed", connected=False, warn=True)
        self._error("Server cleanup not confirmed", reason)

    async def _confirm_previous_release(self) -> bool:
        """The gate in front of every open_session: False if none may open.

        A server that never acknowledged a teardown may still own that
        session's encoder and inference natively, and a replacement session
        could overlap it. Its /status lists the session until the native close
        has returned, so the connection in hand asks until it is gone. The
        answer clears the question only when it comes from the server that
        held the session; another server is still asked (one machine can have
        two names), and the question stays for the first.
        """
        pending, client = self._unreleased_session, self.client
        if pending is None:
            return True
        session_id, host, port = pending
        if (self._unreleased_resume_token is not None
                and (client.host, client.port) == (host, port)
                and not getattr(client, "connected", True)):
            # A held session (PROTOCOL §1.2) is released over a control
            # connection, and outlasts the /status poll: get a live one first.
            await self._replace_lost_client(client)
            client = self.client
            if client is None:
                return False
        self.client_log.record("release_wait", session=session_id, host=client.host, port=client.port)
        self.statusBar().showMessage(_RELEASE_WAIT_NOTE)
        try:
            # The resume token is a credential for that session: it goes to
            # the server that issued it, never to another name for it.
            same_endpoint = (client.host, client.port) == (host, port)
            await client.wait_session_released(
                session_id,
                resume_token=self._unreleased_resume_token if same_endpoint else None,
                resume_server_id=self._unreleased_server_id)
        except TeardownNotConfirmedError as err:
            # Still held, restart required, or /status cannot say. A manual
            # Connect clears this stop, not the question: the next open asks again.
            if self.client is client:
                self._stop_unconfirmed(str(err))
                self._update_idle_guidance()
            await client.close()
            return False
        except asyncio.CancelledError:
            # Unanswered, so still asked before the next open.
            if self.statusBar().currentMessage() == _RELEASE_WAIT_NOTE:
                self.statusBar().clearMessage()
            raise
        except Exception as err:
            # The request failed, which is no verdict: an ordinary lost
            # connection, and the next one asks again.
            if self.client is client:
                self.client = None
                self._remove_server_tab()
                self._show_connection("disconnected", connected=False)
                self._update_idle_guidance()
                self._error("Connection failed", f"Could not reach {client.host}:{client.port}\n{err}")
            await client.close()
            return False
        if (client.host, client.port) == (host, port) and self._unreleased_session is pending:
            self._unreleased_session = None
            self._unreleased_resume_token = self._unreleased_server_id = None
        self.client_log.record("release_confirmed", session=session_id, host=client.host, port=client.port)
        if self.statusBar().currentMessage() == _RELEASE_WAIT_NOTE:
            self.statusBar().clearMessage()
        return True

    async def _stop_session(self) -> None:
        """Tear the session down and leave a connection the next play can use."""
        await self._teardown_session()
        # Ask now rather than at the next open, so the connection shown is one
        # that can be used. Only here: cleanup after a cancelled or failed
        # transition, a disconnect and closing the window must not wait.
        if self.client is None or self._closing:
            return
        if self._unreleased_session is None:
            if not getattr(self.client, "connected", True):
                # Lost while a download played; what followed may have
                # cancelled the reconnect.
                await self._replace_lost_client(self.client)
            return
        if await self._confirm_previous_release() and not getattr(self.client, "connected", True):
            # A control connection lost during a transition is not replaced
            # (_on_control_lost), and this one can last a minute.
            await self._replace_lost_client(self.client)

    async def _start_session(self, path: str, source: str = "uplink",
                             resume_s: float | None = None, snapshot=None) -> None:
        self._restart_snapshot = snapshot
        async def open_source():
            if self._closing:
                return
            await self._open_session(path, source, resume_s, snapshot)
        await self._run_transition(open_source)
        if not self._transitioning:
            self._restart_snapshot = None

    def _session_config(self, path: str, source: str, display_target) -> SessionConfig:
        """What the settings and the window's screen ask of the server now,
        for a session or a download."""
        display_w, display_h = self._display_pixels()
        return SessionConfig(
            path=path,
            # A server listing no models leaves the selector empty.
            model=self.model_combo.currentText() or self.settings.model,
            quality_tier=self._quality_tier(),
            display_w=display_w,
            display_h=display_h,
            fit_mode=self._fit_mode(),
            source=source,
            resize_algorithm=self._resize_algorithm(),
            # HDR always: mpv tone-maps it for an SDR screen from the real
            # 10-bit signal and its mastering metadata.
            high_bit_depth="all" if self.settings.ten_bit_video else "hdr",
            # Dolby Vision and HDR10+ are applied on the server for the display
            # the video is shown on (PROTOCOL §3.6); mpv's renderer cannot.
            display_target=display_target,
            # Refined from what arrives once playback starts (MpvPlayerView).
            buffer_target_ms=self._cache_target_estimate_ms(),
            aux_tracks=(
                "muxed"
                if source == "server_file" and self._server_caps.get("muxed_aux_tracks")
                else "external"
            ),
            aux_attachments=(
                "cached"
                if (
                    source == "server_file"
                    and self._server_caps.get("muxed_aux_tracks")
                    and self._server_caps.get("attachment_cache", 0) >= 1
                )
                else "embedded"
            ),
        )

    async def _open_session(self, path: str, source: str = "uplink",
                            resume_s: float | None = None, snapshot=None) -> None:
        key = self._key_for(source, path)
        if resume_s is None:
            entry = self.history.entries.get(key)
            resume_s = snapshot.position if snapshot else (entry.resume if entry else 0.0)
        self._paused = snapshot.paused if snapshot else False
        await self._teardown_session()
        if self.client is not None and self._unreleased_session is not None:
            # Before the liveness check: the wait can outlast the connection,
            # and it asks over HTTP, which a dead control socket does not stop.
            self._set_opening(True, _RELEASE_WAIT_NOTE)
            try:
                released = await self._confirm_previous_release()
            finally:
                self._set_opening(False)
            if not released:
                return
        if self.client is not None and not getattr(self.client, "connected", True):
            # Nothing was allocated on a dead idle connection; open on a fresh one.
            await self._replace_lost_client(self.client)
        if self.client is None:  # teardown lost the connection and couldn't reconnect
            if self.pair_code_edit.isHidden():
                self._error("Not connected", "Lost the connection to the upscale server.")
            return
        cfg = self._session_config(path, source, self._display_target())
        self.settings.model = cfg.model
        self.settings.quality_tier = cfg.quality_tier
        self.stop_btn.setEnabled(True)
        self.play_btn.setEnabled(True)
        self._set_opening(True, f"opening session for {Path(path).name}…")
        try:
            session = await self.client.open_session(cfg)
            self._server_fixed_buffer = getattr(session, "buffer_target_ms", None) is None
            self._show_cache_size_hint()
            attachment_root = (
                Path(QStandardPaths.writableLocation(QStandardPaths.CacheLocation))
                / "attachments"
            )
            font_dir = (
                await self.client.prepare_attachments(attachment_root)
                if hasattr(self.client, "prepare_attachments") else None
            )
            if hasattr(self.player, "set_subtitle_fonts_dir"):
                self.player.set_subtitle_fonts_dir(font_dir)
            await self.client.attach_media()
            track = self.client.track
            initial_tb = track.time_base if track is not None else session.time_base
            initial_duration = track.duration_seconds() if track is not None else session.duration_s
            if resume_s and initial_duration:
                resume_s = min(resume_s, max(0.0, initial_duration - 1.0))
            if resume_s and initial_tb is not None:
                # Seek before the first player load and before the local uplink
                # starts: every packet the player sees belongs to the target epoch.
                await self.client.seek(int(resume_s / float(initial_tb)))
            else:
                await self.client.start_uplink()
        except Exception as err:
            self._error("Session failed", str(err))
            # open_session may already have allocated a GPU pipeline before
            # fonts, media sockets, or the source pump fail. Retire that owner
            # through the same confirmed teardown barrier as an ordinary stop.
            await self._teardown_session()
            return
        except asyncio.CancelledError:
            await self._teardown_session()
            raise
        finally:
            self._set_opening(False)
        track = self.client.track
        time_base = track.time_base if track is not None else session.time_base
        avg_rate = track.average_rate if track is not None else session.avg_rate
        duration_s = track.duration_seconds() if track is not None else session.duration_s
        if not time_base:  # a local track's unset time base reads 0/1 on PyAV 19+
            self._error("Session failed", "Server did not provide the source time base.")
            await self._teardown_session()
            return
        source_has_auxiliary = (
            getattr(track, "has_auxiliary_tracks", None) if track is not None
            else getattr(session, "source_has_auxiliary", None)
        )
        source_has_audio = (
            getattr(track, "has_audio_tracks", None) if track is not None
            else getattr(session, "source_has_audio", None)
        )
        original_media = (
            None
            if (
                getattr(session, "aux_tracks", "external") == "muxed"
                or source_has_auxiliary is False
            )
            else (path if source == "uplink" else self.client.media_url(path))
        )
        self._session_source = source
        self._session_path = path
        self._history_key = key
        self._stable_position = False
        self._position_s = resume_s or 0.0
        self.client_log.record("session_start", source=source, path=path, position=resume_s, paused=self._paused)
        if hasattr(self.player, "apply_defaults"):
            try:
                self.player.apply_defaults(self.settings.mpv_defaults)
                self._pending_defaults.clear()
            except Exception as err:
                self._error("Could not apply mpv settings", str(err))
        self._session_time_base = time_base
        self.player.client = self.client
        self.player.source_credential = getattr(self.client, "credential", None)
        self.player.start(
            session,
            self.client.downlink_queue(),
            time_base,
            source_path=original_media,
            avg_rate=avg_rate,
            source_has_audio=source_has_audio is not False,
            paused=self._paused,
            remembered_tracks=snapshot.tracks if snapshot else None,
        )
        self._await_first_frame(snapshot)
        # Match Android's ordering: give mpv its per-load loopback first, then
        # release the server pipeline. Previously the server could produce into
        # the bridge while the player had not even begun opening its socket.
        await asyncio.sleep(0)
        try:
            await self.client.play()
        except Exception as err:
            self._error("Session failed", str(err))
            await self._teardown_session()
            return
        self._apply_panscan()
        self._duration_s = duration_s
        # session_opened.chapters is authoritative (server file or echo); an
        # older server without the echo still yields chapters for local files.
        raw_chapters = session.chapters
        if not raw_chapters and track is not None:
            raw_chapters = track.chapters()
        self._set_chapters(normalize_chapters(raw_chapters))
        self._pending_seek_s = None
        if resume_s:
            self._arm_pending_seek(resume_s)
        self.fallback_btn.setVisible(source == "uplink")
        self.fallback_btn.setEnabled(source == "uplink")
        self._enable_transport()
        # A paused player still needs initial packets to establish its first
        # frame. The live buffer report applies the usual server watermark.
        output = f"{session.downlink_width}×{session.downlink_height}"
        model = getattr(session, "model", None) or cfg.model
        if getattr(session, "model_skipped_by_bounds", False) and model != "passthrough":
            model = "passthrough (above max resolution)"
        self._show_now_playing(
            Path(path).name,
            f"{model} · {self.tier_combo.currentText()} · {output}",
            [
                ("File", path),
                ("Source", "Server library" if source == "server_file" else "Uploaded from this computer"),
                ("Upscale model", model),
                ("Stream quality", self.tier_combo.currentText()),
                ("Output", f"{output} {session.downlink_codec}"),
                *_mapping_rows(getattr(session, "downlink_mapping", None)),
                ("Server", _server_address(self.client.host, self.client.port)),
            ],
        )
        self.statusBar().showMessage(
            f"{Path(path).name} -> {session.downlink_codec} "
            f"{session.downlink_width}x{session.downlink_height}"
        )

    def _await_first_frame(self, snapshot=None) -> None:
        """The player has a new video to load: its delays, and the busy ring
        until it shows."""
        self._awaiting_first_frame = True
        self._buffering = False
        self._keep_up.restart()
        self._restart_accent = True
        self._accent_sample_due = True
        self.audio_delay.setValue(snapshot.audio_delay if snapshot else 0.0)
        self.sub_delay.setValue(snapshot.sub_delay if snapshot else 0.0)
        self.player.set_audio_delay(self.audio_delay.value())
        self.player.set_sub_delay(self.sub_delay.value())
        self.idle_hint.hide()
        self._update_loading()
        self._sync_accent_sampling()

    def _enable_transport(self) -> None:
        self.seek_slider.setEnabled(self._duration_s is not None)
        self.play_btn.setEnabled(True)
        self.stop_btn.setEnabled(True)
        self.sub_combo.setEnabled(True)
        self.sub_delay.setEnabled(True)
        self.audio_combo.setEnabled(True)
        self.audio_delay.setEnabled(True)
        self.play_btn.set_icon(Icons.play if self._paused else Icons.pause)
        self.play_btn.setToolTip("Play (Space)" if self._paused else "Pause (Space)")
        self.player.setFocus()  # keys (Space/F/arrows) go to the video

    @asyncSlot(str)
    async def on_download_activated(self, id_: str) -> None:
        item = self.downloads.get(id_) if self.downloads is not None else None
        if item is None or item.state != "done":
            return
        self._restart_snapshot = None
        await self._run_transition(lambda: self._open_download(item))

    async def _open_download(self, item: Download) -> None:
        """Play a finished download from disk. It needs no server: a session
        that is open ends, an idle connection stays."""
        if self._closing:
            return
        try:
            duration_s, chapters, hdr = await asyncio.to_thread(_probe_file, item.file)
        except Exception as err:  # noqa: BLE001 - PyAV's errors have no common base but this
            await self.downloads.check_files()
            self._error("Could not play the video", f"{item.file}\n{err}")
            await self._stop_session()
            return
        if item.live.missing:  # its drive is back
            item.live.missing = False
            self._show_downloads()
        await self._teardown_session()
        entry = self.history.entries.get(item.history_key)
        position = entry.resume if entry else 0.0
        if duration_s:
            position = min(position, max(0.0, duration_s - 1.0))
        self._session_source = "local"
        self._session_path = item.file
        self._playing_download = item
        self._history_key = item.history_key
        self._stable_position = False
        self._position_s, self._duration_s = position, duration_s
        self._paused = False
        self.client_log.record("download_play", path=item.path, position=position)
        if hasattr(self.player, "set_subtitle_fonts_dir"):
            self.player.set_subtitle_fonts_dir(None)  # the file has its own fonts
        if hasattr(self.player, "apply_defaults"):
            self.player.apply_defaults(self.settings.mpv_defaults)
            self._pending_defaults.clear()
        self._await_first_frame()
        self._set_chapters(normalize_chapters(chapters))
        self._show_position(position)
        self._enable_transport()
        output = f"{item.width}×{item.height}" if item.width and item.height else ""
        model = str(item.settings.get("model", ""))
        self._show_now_playing(
            item.name, " · ".join(filter(None, ("Downloaded", model, output))),
            [("File", item.file), ("Source", f"Downloaded, upscaled by {_server_address(item.host, item.port)}"),
             ("Upscale model", model), ("Quality", str(item.settings.get("quality_tier", ""))),
             *([("Output", output)] if output else []),
             *([("Note", item.message)] if item.message else [])])
        try:
            await self.player.play_local(item.file, position, paused=self._paused, hdr=hdr, new_video=True)
        except Exception as err:
            self._error("Could not play the video", str(err))
            await self._stop_session()
            return
        self._apply_panscan()
        self.statusBar().showMessage(f"playing {Path(item.file).name}", 5000)

    async def _resume_at(self, target_s: float) -> None:
        if self._duration_s:
            target_s = min(target_s, max(0.0, self._duration_s - 1.0))
        if target_s <= 0:
            return
        await self._seek_to_seconds(target_s, announce=False)

    async def _seek_to_seconds(
        self, target_s: float, announce: bool = True, *, allow_cache: bool = True,
    ) -> None:
        """Shared seek path (slider, arrow keys, chapters, resume): seeks
        inside mpv's cache when possible, otherwise starts a relay seek."""
        if self._transitioning:
            return
        self.client_log.record("seek", target=target_s)
        target_s = max(0.0, target_s)
        if self._duration_s:
            target_s = min(target_s, max(0.0, self._duration_s - 1.0))
        if self._session_source == "local":
            try:
                self.player.seek_local(target_s)
                self._arm_pending_seek(target_s)
            except Exception as err:
                self._error("Seek failed", str(err))
            return
        if self.client is None or self.client.session is None:
            return
        tb = self._session_time_base
        if tb is None:
            return
        session = self.client.session
        session_target = getattr(session, "display_target", None)
        requested_target = self._display_target() if session_target is not None else None
        display_changed = (
            session_target is not None
            and requested_target is not None
            and requested_target.transfer != session_target.transfer
        )
        self._seek_generation += 1
        seek_gen = self._seek_generation
        self._arm_pending_seek(target_s)
        if allow_cache and not display_changed and hasattr(self.player, "seek_cached_forward"):
            if await self.player.seek_cached_forward(target_s):
                if seek_gen == self._seek_generation:
                    self.client_log.record("seek_cached", target=target_s)
                return
            if (seek_gen != self._seek_generation or self._transitioning
                    or self._session_source == "local"
                    or self.client is None or self.client.session is not session):
                return
        if announce:
            self.statusBar().showMessage(f"seeking to {target_s:.1f}s", 3000)
        if hasattr(self.player, "prepare_seek"):
            self.player.prepare_seek(target_s)
        try:
            if session_target is not None:
                # Each epoch is mapped for the display it is shown on now: the
                # HDR reload after a display change is one of these seeks.
                await self.client.seek(int(target_s / float(tb)), display_target=requested_target)
                self._show_mapping(session)
            else:
                await self.client.seek(int(target_s / float(tb)))
        except Exception as err:
            if seek_gen == self._seek_generation:
                self._pending_seek_s = None
                self._update_loading()
            self._error("Seek failed", str(err))

    def _show_mapping(self, session) -> None:
        """Rebuild the info card's Dynamic HDR line after a seek: a remap
        changes what the server applied (PROTOCOL §3.6)."""
        title, detail, rows = self._now_raw
        if title is None or rows is None or getattr(self.client, "session", None) is not session:
            return
        rows = [row for row in rows if row[0] != "Dynamic HDR"]
        at = next((i + 1 for i, row in enumerate(rows) if row[0] == "Output"), len(rows))
        rows[at:at] = _mapping_rows(getattr(session, "downlink_mapping", None))
        self._show_now_playing(title, detail, rows)

    def _display_pixels(self) -> tuple[int, int]:
        """The window's screen in physical pixels.

        On Wayland, the output's current mode. Otherwise QScreen.size(),
        which is logical (a 4K panel at 150% reports 2560x1440, and we'd
        negotiate a too-small output), scaled by the window's ratio, not
        QScreen.devicePixelRatio(): on Wayland that is the output's integer
        scale (2 at 150%), and a 4K panel was sent as 5120x2880. The window's
        ratio is the fractional scale it is drawn at (1.5), but on Wayland
        that is the compositor's choice for the whole surface, which can be
        another output's scale while the window spans two; elsewhere it is
        the screen's own ratio.
        """
        screen = self.screen()
        pixels = hdr_output.wayland_output_pixels(screen)
        if pixels is not None:
            return pixels
        size = screen.size()
        dpr = self.devicePixelRatioF()
        return round(size.width() * dpr), round(size.height() * dpr)

    def _display_target(self):
        """The display a relay stream is shown on (player.display_target),
        or None for a player that cannot say."""
        target = getattr(self.player, "display_target", None)
        return target() if callable(target) else None

    def _download_display_target(self):
        """As ``_display_target``, for a file: the best this screen shows,
        since only a stream is mapped again when the window goes fullscreen."""
        target = getattr(self.player, "display_target", None)
        return target(fullscreen=True) if callable(target) else None

    def _fit_mode(self) -> str:
        return self.fit_combo.currentData() or "fit"

    def _resize_algorithm(self) -> str | None:
        return self.resize_combo.currentData()

    def _quality_tier(self) -> str:
        return self.tier_combo.currentData() or self.tier_combo.currentText()

    def _apply_panscan(self) -> None:
        # Cover is already cropped server-side. Reassert zero so a crop left by
        # a panscan key binding (input.conf) is not applied a second time.
        self.player.set_panscan(0.0)

    async def _restart_for_playback_setting(self) -> None:
        snapshot = self._restart_snapshot or self._snapshot()
        if snapshot is None or snapshot.source == "local":
            return
        self._restart_snapshot = snapshot
        self.client_log.record("settings_restart", position=snapshot.position)
        async def restart():
            # Coalesce UI changes before allocating another native pipeline.
            await asyncio.sleep(0.15)
            await self._open_session(snapshot.path, snapshot.source, snapshot.position, snapshot)
        await self._run_transition(restart)
        if not self._transitioning:
            self._restart_snapshot = None

    @asyncSlot(int)
    async def on_model_changed(self, _index: int) -> None:
        if not self._server_caps:
            # Only the placeholder is listed before a server's models arrive;
            # picking it is no choice, and would keep a fresh install off the
            # server's first entry.
            return
        self.settings.model = self.model_combo.currentText()
        await self._restart_for_playback_setting()

    @asyncSlot(bool)
    async def on_ten_bit_video_changed(self, enabled: bool) -> None:
        self.settings.ten_bit_video = enabled
        session = getattr(self.client, "session", None)
        if session is None:
            await self._restart_for_playback_setting()
            return
        # Every SDR stream changes depth; an HDR source stays 10-bit either way
        # (a display-mapped one in its SDR epochs too), and a server without
        # deep colour streams 8 bits whatever is asked.
        capabilities = getattr(self.client, "capabilities", None)
        if _source_is_hdr(session) or (
                isinstance(capabilities, dict) and not capabilities.get("high_bit_depth")):
            return
        await self._restart_for_playback_setting()

    @asyncSlot(int)
    async def on_quality_tier_changed(self, _index: int) -> None:
        self.settings.quality_tier = self._quality_tier()
        self._show_cache_size_hint()
        await self._restart_for_playback_setting()

    def on_cache_size_changed(self, _index: int) -> None:
        mib = self.cache_size_combo.currentData()
        if mib == self.settings.cache_mib:
            return
        self.settings.cache_mib = mib
        # No restart: mpv resizes as it plays, and the server's buffer target
        # follows at the next buffer report.
        if hasattr(self.player, "set_cache_size"):
            self.player.set_cache_size(mib)
        self._show_cache_size_hint()

    def _tier_mbps(self) -> float | None:
        """The chosen quality's coarse P95 bitrate; None for lossless."""
        tier = self._quality_tier()
        options = self._server_caps.get("quality_options") or []
        mbps = next((o.get("p95_mbps") for o in options if o.get("id") == tier), None)
        return mbps if isinstance(mbps, (int, float)) and mbps > 0 else None

    # Lossless qualities have no set bitrate; this is about where 4K runs.
    _LOSSLESS_MBPS_GUESS = 400

    def _cache_target_estimate_ms(self) -> int:
        """How long the cache lasts at the chosen quality, before any video
        has arrived to measure."""
        mbps = self._tier_mbps() or self._LOSSLESS_MBPS_GUESS
        return round(self.settings.cache_mib * 1024 * 1024 * 8 / (mbps * 1000))

    def _show_cache_size_hint(self) -> None:
        """How long the chosen cache holds at the chosen quality."""
        if self.client is not None and self._server_fixed_buffer:
            text = "This server keeps only 10 s buffered; update it to fill the cache."
        elif self.client is None or not self._server_caps.get("quality_options"):
            text = ""
        else:
            seconds = self._cache_target_estimate_ms() / 1000
            length = f"{seconds:.0f} s" if seconds < 90 else f"{seconds / 60:.0f} min"
            # A quality's bitrate is a coarse figure (P95 for 4K-ish animation);
            # say which, rather than promise a length.
            mbps = self._tier_mbps() or self._LOSSLESS_MBPS_GUESS
            text = f"Holds about {length} at {mbps:g} Mbps. Actual length varies with the video."
        self.cache_size_hint.setText(text)
        self.cache_size_hint.setVisible(bool(text))

    @asyncSlot()
    async def on_fit_mode_changed(self) -> None:
        self.settings.fit_mode = self._fit_mode()
        self._apply_panscan()
        # The requested resolution changes with the mode (fit vs cover), and
        # that is fixed at open_session — so a live session must be re-opened.
        # Restart at the current position; nothing to do if idle.
        await self._restart_for_playback_setting()

    @asyncSlot()
    async def on_resize_algorithm_changed(self) -> None:
        self.settings.resize_algorithm = self._resize_algorithm() or ""
        await self._restart_for_playback_setting()

    def on_deband_changed(self, enabled: bool) -> None:
        self.settings.deband_enabled = enabled
        if hasattr(self.player, "set_deband"):
            self.player.set_deband(enabled)

    def on_hdr_output_changed(self, enabled: bool) -> None:
        self.settings.hdr_output = enabled
        self.settings.hdr_auto_refused = []  # switching tries every screen again
        if hasattr(self.player, "set_hdr_output_enabled"):
            # During an HDR video this asks for the reload that switches.
            self.player.set_hdr_output_enabled(enabled)
        self._show_hdr_output_hint()

    def _remember_auto_hdr_refusal(self, source: str) -> None:
        refused = self.settings.hdr_auto_refused
        if source not in refused:
            self.settings.hdr_auto_refused = [*refused, source]
        self.client_log.record("hdr_auto_refused", display=source)

    def _on_hdr_output_shown(self, hdr: bool) -> None:
        display = getattr(self.player, "display_hdr", None)
        self.client_log.record(
            "hdr_output", hdr=hdr, peak_nits=getattr(display, "peak_nits", None),
            sdr_white_nits=getattr(display, "sdr_white_nits", None), display=getattr(display, "source", ""))
        self._show_hdr_output_hint()

    def _show_hdr_output_hint(self) -> None:
        if getattr(self.player, "hdr_output", False):
            display = self.player.display_hdr
            peak = f" (up to {display.peak_nits:.0f} nits)" if display.peak_nits else ""
            text = f"Playing in HDR{peak}."
        elif getattr(self.player, "hdr_output_failed", False):
            text = "HDR output stopped after an error. Switch it off and on to try again."
        elif not hdr_output.presentation_supported():
            text = ("HDR output needs a Wayland session with Qt 6.10.2 or later "
                    "(on Windows, the RELAY_HDR_WINDOWS=1 prototype).")
        elif hdr_output.compositor_auto_hdr():
            text = ("HDR videos play as HDR while the display is in HDR mode, "
                    "and in fullscreen, where the display switches to HDR.")
        else:
            text = "HDR videos play as HDR while the display is in HDR mode."
        self.hdr_output_hint.setText(text)

    @asyncSlot()
    async def _reload_for_hdr_surface(self) -> None:
        """The display's HDR state changed under an HDR video (or the setting
        did): reload it at the current position on the surface that fits."""
        if self._transitioning:
            if hasattr(self.player, "retry_hdr_check"):
                self.player.retry_hdr_check()  # the next check asks again
            return
        position = self._pending_seek_s if self._pending_seek_s is not None else self._position_s
        self.client_log.record("hdr_surface_reload", position=position)
        if self._session_source == "local" and self._session_path:
            # As a transition: a failed load tears the session down.
            path, hdr, paused = self._session_path, self.player.source_hdr, self._paused
            await self._run_transition(lambda: self.player.play_local(path, position, paused=paused, hdr=hdr))
            return
        await self._seek_to_seconds(position, announce=False, allow_cache=False)

    @asyncSlot()
    async def on_play_pause(self) -> None:
        await self._apply_pause(not self._paused)

    @asyncSlot(bool)
    async def _on_player_paused(self, paused: bool) -> None:
        # An input.conf binding paused or resumed mpv itself. The player has
        # already adopted it; the toolbar, server and the next session follow.
        if paused != self._paused:
            await self._apply_pause(paused, player_paused=True)

    async def _apply_pause(self, paused: bool, player_paused: bool = False) -> None:
        if self._transitioning:
            self._paused = paused
            if self._restart_snapshot:
                self._restart_snapshot.paused = self._paused
            if not player_paused:
                self.player.set_paused(self._paused)
            self.play_btn.set_icon(Icons.play if self._paused else Icons.pause)
            return
        local = self._session_source == "local"
        if not local and (self.client is None or self.client.session is None):
            return
        self._paused = paused
        if not player_paused:
            self.player.set_paused(self._paused)
        self.video_overlay.flash(Icons.pause if self._paused else Icons.play)
        self._sync_accent_sampling()
        if (self._paused and self.settings.accent == "auto"
                and hasattr(self.player, "request_frame_sample")):
            self.player.request_frame_sample()  # the frame it stopped on
        # Show the state before awaiting the server: another pause change can
        # run meanwhile, and the button must not end on this one's icon.
        self.play_btn.set_icon(Icons.play if self._paused else Icons.pause)
        self.play_btn.setToolTip("Play (Space)" if self._paused else "Pause (Space)")
        if not local:
            await (self.client.pause() if self._paused else self.client.play())

    @asyncSlot()
    async def on_stop(self) -> None:
        self._restart_snapshot = None
        await self._run_transition(self._stop_session)

    @asyncSlot()
    async def on_seek(self) -> None:
        if self.seek_slider._cancelled:
            self._cancel_scrub()
            return
        self._slider_down = False
        if self._duration_s is None:
            return
        await self._seek_to_seconds(self.seek_slider.value() / 1000 * self._duration_s)

    @asyncSlot(float)
    async def on_seek_relative(self, delta_s: float) -> None:
        """Arrow-key seek: relay-protocol seek relative to current position."""
        base = self._pending_seek_s if self._pending_seek_s is not None else self._position_s
        await self._seek_to_seconds(base + delta_s)

    def on_skip(self, direction: int) -> None:
        """Skip buttons: move by the configured amount (+1 forward, -1 back)."""
        self.on_seek_relative(direction * float(self.settings.fast_forward_s))

    def _show_skip_amount(self, seconds: int) -> None:
        amount = format_skip(seconds)
        self.seek_back_btn.setText(f"−{amount}")
        self.seek_back_btn.setToolTip(f"Skip back {amount} (set in Playback settings)")
        self.seek_forward_btn.setText(f"+{amount}")
        self.seek_forward_btn.setToolTip(f"Fast forward {amount} (set in Playback settings)")

    @asyncSlot(int)
    async def on_chapter_selected(self, index: int) -> None:
        target = self.chapter_combo.itemData(index)
        if target is not None:
            await self._seek_to_seconds(float(target))

    @asyncSlot(int)
    async def on_chapter_step(self, delta: int) -> None:
        """Prev/next chapter (buttons and PgUp/PgDn); no-op without chapters."""
        target = step_target(self._chapters, self._position_s, delta)
        if target is not None:
            await self._seek_to_seconds(target)

    @asyncSlot()
    async def on_fallback(self) -> None:
        await self._run_transition(self._fallback)

    async def _fallback(self) -> None:
        """Drop the relay session and play the original file directly."""
        if self._session_source != "uplink":
            return
        pos = self._position_s
        path = self._session_path
        self.client_log.record("local_fallback", position=pos)
        if path is None:
            return
        # The server read the file's colour: an HDR source has an HDR downlink,
        # or a display-mapped one whose epoch may be SDR. mpv may have read it
        # in the frames too (an HLG alternative-transfer SEI).
        hdr = _source_is_hdr(getattr(self.client, "session", None)) or bool(getattr(self.player, "source_hdr", False))
        # The control teardown closes the old downlink. Stop its consumer first
        # so that normal closure cannot enqueue a stale playback failure while
        # the local file is being loaded.
        self.player.stop()
        if self.client is not None:
            try:
                await self.client.teardown()
            except TeardownNotConfirmedError as err:
                # Local playback allocates no replacement GPU session. It can
                # proceed while the failed server cleanup remains visible.
                remembered = self._remember_unreleased(err, self.client.host, self.client.port)
                self._error("Server cleanup not confirmed", (
                    "The server did not confirm that it released the upscaling session. "
                    "Playback continues locally; the next upscaled session waits until "
                    "the server reports the old one released."
                ) if remembered else str(err))
            self.client = None
            self._remove_server_tab()
            self._show_connection("disconnected", connected=False)
        self._session_source = "local"
        self._session_time_base = None
        self.video_notice.dismiss()  # it spoke for the relay stream
        self._pending_seek_s = None
        self._seek_generation += 1
        self.fallback_btn.setEnabled(False)
        self.player.client = None
        try:
            await self.player.play_local(path, pos, paused=self._paused, hdr=hdr)
        except Exception as err:
            self._error("Local playback failed", str(err))
            await self._teardown_session()
            return
        if self._session_source != "local":
            return
        self._show_now_playing(Path(path).name, "Playing locally · upscaler off",
                               [("File", str(path)), ("Upscaling", "Off: playing the original file locally")])
        self.statusBar().showMessage(f"playing locally from {pos:.1f}s (upscaler off)")

    def on_sub_selected(self, index: int) -> None:
        self.player.select_subtitle(self.sub_combo.itemData(index))

    def on_audio_selected(self, index: int) -> None:
        aid = self.audio_combo.itemData(index)
        if aid is not None:
            self.player.select_audio(aid)

    def _set_chapters(self, chapters: list[Chapter]) -> None:
        self._chapters = chapters
        visible = bool(chapters)
        for widget in (self.chapter_prev_btn, self.chapter_label, self.chapter_combo,
                       self.chapter_next_btn):
            widget.setVisible(visible)
        if self._track_reveal.shown:
            self._position_track_panel()
        self.chapter_combo.blockSignals(True)
        self.chapter_combo.clear()
        for index, chapter in enumerate(chapters):
            self.chapter_combo.addItem(
                f"{index + 1:02d}  {chapter.title}  ({_format_time(chapter.start_s)})",
                chapter.start_s,
            )
        self.chapter_combo.blockSignals(False)
        self.seek_slider.set_chapter_marks(slider_fractions(chapters, self._duration_s))

    def _sync_chapter_combo(self, pos_s: float) -> None:
        if not self._chapters:
            return
        index = chapter_index(self._chapters, pos_s)
        combo_index = -1 if index is None else index
        if self.chapter_combo.currentIndex() != combo_index:
            self.chapter_combo.blockSignals(True)
            self.chapter_combo.setCurrentIndex(combo_index)
            self.chapter_combo.blockSignals(False)

    def _on_tracks(self, subs: list, selected_sid=None) -> None:
        # selected_sid reflects native defaults or a restored session choice;
        # the fallback preview view still emits just the list.
        self.sub_combo.blockSignals(True)
        self.sub_combo.clear()
        self.sub_combo.addItem("no subs", None)
        for sid, title in subs:
            self.sub_combo.addItem(title, sid)
        idx = self.sub_combo.findData(selected_sid)
        self.sub_combo.setCurrentIndex(idx if idx >= 0 else 0)
        self.sub_combo.blockSignals(False)

    def _on_audio_tracks(self, audio: list, selected_aid=None) -> None:
        self.audio_combo.blockSignals(True)
        self.audio_combo.clear()
        if not audio:
            self.audio_combo.addItem("no audio", None)
        else:
            for aid, title in audio:
                self.audio_combo.addItem(title, aid)
        idx = self.audio_combo.findData(selected_aid)
        self.audio_combo.setCurrentIndex(idx if idx >= 0 else 0)
        self.audio_combo.blockSignals(False)

    def _on_position(self, pos_s: float) -> None:
        if self._transitioning:
            return
        if self._pending_seek_s is not None:
            # While the server rebuilds the pipeline after a seek, the
            # reloading stream reports 0/stale positions — hold the bar at
            # the seek target until playback lands near it (with a timeout
            # so a failed seek doesn't freeze the bar forever).
            near_target = abs(pos_s - self._pending_seek_s) <= 5.0
            if not near_target and time.monotonic() - self._pending_seek_t < 15.0:
                return
            self._pending_seek_s = None
        if self._transitioning:
            return
        self._position_s = pos_s
        if not hasattr(self.player, "telemetry_changed"):
            self._stable_position = True
        self._awaiting_first_frame = False
        self._update_loading()
        self._show_position(pos_s)

    def _show_position(self, pos_s: float) -> None:
        if self._slider_down:
            return
        if self._duration_s and not self._slider_down:
            self.seek_slider.blockSignals(True)
            self.seek_slider.setValue(int(pos_s / self._duration_s * 1000))
            self.seek_slider.blockSignals(False)
        total = _format_time(self._duration_s) if self._duration_s else "--:--"
        self.pos_label.setText(f"{_format_time(pos_s)} / {total}")
        self._sync_chapter_combo(pos_s)

    def _arm_pending_seek(self, target_s: float) -> None:
        """Snap the UI to the seek target and ignore stale positions."""
        self._pending_seek_s = target_s
        self._pending_seek_t = time.monotonic()
        self._stable_position = False
        self._keep_up.restart()
        self._accent_sample_due = True
        self._show_position(target_s)
        self._update_loading()

    def _on_rebuffering(self, buffering: bool) -> None:
        self._buffering = buffering
        self._update_loading()
        if buffering:
            self.statusBar().showMessage(
                "Buffering local playback…" if self._session_source == "local"
                else "Buffering… waiting for the stream."
            )
        else:
            self.statusBar().clearMessage()

    def _on_player_failed(self, message: str) -> None:
        if self._closing:
            return
        # A failed read of a local/SMB source ends the downlink: name that
        # cause rather than its symptom ("downlink closed").
        message = getattr(self.client, "source_error", None) or message
        self.client_log.record("playback_failure", message=message)
        self._error("Playback failed", message)
        self.on_stop()

    def _end_session(self, reason: str) -> None:
        if self._transitioning or self._closing:
            return
        snapshot, download = self._snapshot(), self._playing_download
        if snapshot is None:
            return
        self._save_history(completed=True)
        generation = self.transitions.generation
        async def complete():
            if generation != self.transitions.generation:
                return
            async def advance():
                active = self.transitions.generation
                valid = lambda: active == self.transitions.generation and not self._closing
                next_path = None
                if self.settings.autoplay and download is not None and self.downloads is not None:
                    def watched(key):
                        entry = self.history.entries.get(key)
                        return entry is not None and entry.watched
                    following = self.downloads.next_after(download, watched)
                    if following is not None:
                        self.client_log.record("autoplay", path=following.path)
                        await self._open_download(following)
                        return
                elif self.settings.autoplay and snapshot.source != "local":
                    try:
                        next_path = await self._next_sibling(snapshot, valid)
                    except Exception as err:
                        self._error("Could not find next video", str(err))
                if not valid():
                    return
                if next_path:
                    self.client_log.record("autoplay", path=next_path)
                    await self._open_session(next_path, snapshot.source)
                else:
                    await self._stop_session()
                    self.statusBar().showMessage(reason, 5000)
            await self._run_transition(advance)
        asyncio.ensure_future(complete())

    async def _teardown_session(self) -> None:
        # Never interrupt the confirmed server barrier, even if a newer user
        # intent cancels the open/restart operation that requested this cleanup.
        task = asyncio.create_task(self._teardown_impl())
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            await task
            raise

    async def _teardown_impl(self) -> None:
        self._save_history()
        self._capture_browser()
        if self._session_path:
            self.client_log.record("session_stop", position=self._position_s)
        self.player.stop()
        self.video_notice.dismiss()
        self._pending_seek_s = None
        self._seek_generation += 1
        self._set_chapters([])
        self.play_btn.setEnabled(self._restart_snapshot is not None and not self._closing)
        self.stop_btn.setEnabled(self._transitioning and not self._closing)
        self.fallback_btn.setEnabled(False)
        self.fallback_btn.setVisible(False)
        if self._restart_snapshot is None:
            self.play_btn.set_icon(Icons.play)
            self.play_btn.setToolTip("Play (Space)")
        self.seek_slider.setEnabled(False)
        self.sub_combo.setEnabled(False)
        self.sub_delay.setEnabled(False)
        self.audio_combo.setEnabled(False)
        self.audio_delay.setEnabled(False)
        self._history_key = None
        self._stable_position = False
        self._session_source = None
        self._session_path = None
        self._playing_download = None
        self._session_time_base = None
        self._duration_s = None
        self._position_s = 0.0
        self._slider_down = False
        self.pos_label.setText("--:-- / --:--")
        self.player_status.clear()
        self.tracks_btn.setChecked(False)
        self._awaiting_first_frame = self._buffering = False
        self._update_loading()
        self._sync_accent_sampling()
        self._show_now_playing(None)
        self._on_status_message(self.statusBar().currentMessage())
        self._update_idle_guidance()
        if self.client is not None and (
            self.client.session is not None
            or getattr(self.client, "has_server_session", False)
        ):
            # Close the whole client (server tears the session down with the
            # WS) and reconnect fresh: one session per connection in v1.
            host, port = self.client.host, self.client.port
            unconfirmed = False
            try:
                await self.client.teardown()
            except TeardownNotConfirmedError as err:
                # The local sockets are already closed, but a replacement
                # session could overlap a wedged NVENC owner. Reconnect only
                # where the server can be asked about that session, which
                # _confirm_previous_release does before another one opens;
                # otherwise make the risk visible and stop.
                unconfirmed = not self._closing and self._remember_unreleased(err, host, port)
                if not unconfirmed:
                    self._stop_unconfirmed(str(err))
                    return
            if self._closing:
                self.client = None
                return
            # Whatever killed the control connection may still be in the way
            # (after a resume the network takes a moment to come back), and
            # nothing can cancel this task: retry briefly, each attempt bounded.
            refused = False
            for delay in _RECONNECT_DELAYS_S if unconfirmed else (0.0,):
                if delay:
                    await asyncio.sleep(delay)
                    if self._closing:
                        self.client = None
                        return
                client = self._new_client(host, port)
                try:
                    connecting = client.connect()
                    if unconfirmed:
                        connecting = asyncio.wait_for(connecting, _UNCONFIRMED_RECONNECT_TIMEOUT_S)
                    caps = await connecting
                    await self._adopt_connected_client(client, caps, after_session=not unconfirmed)
                    return
                except Exception as err:
                    await client.close()
                    refused = _pairing_required(err)
                    if refused:
                        break
            self.client = None
            self._remove_server_tab()
            self._show_connection("disconnected", connected=False)
            if refused:
                self._ask_to_pair()
            elif unconfirmed:
                # The dead control connection was the network's doing.
                self._update_idle_guidance()
                self.statusBar().showMessage(
                    "Lost the connection to the server. Connect again to continue.")

    def closeEvent(self, event) -> None:
        self._feature_timer.stop()
        self._browser_save_timer.stop()
        if self._close_ready:
            event.accept()
            return
        self._save_history()
        self._capture_browser()
        self.settings._qs.sync()
        self._closing = True
        self._feature_timer.stop()
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            self.player.stop()
            self.client_log.close()
            event.accept()
            return
        event.ignore()
        async def close():
            try:
                await self._close_downloads()
                await self._run_transition(self._teardown_session)
                if self.client is not None:
                    await self.client.close()
                task = getattr(self, "_discovery_task", None)
                if task:
                    await task
                await self.discovery.close()
            finally:
                self.client_log.close()
                self._close_ready = True
                self.close()
        asyncio.ensure_future(close())
