"""Desktop preferences and library lifecycle integration kept out of window layout."""
from __future__ import annotations

import asyncio
from dataclasses import asdict
import os
from pathlib import Path, PurePosixPath
import time

from PySide6.QtCore import QLockFile, QStandardPaths, Qt, QTimer, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QComboBox, QFileDialog, QFormLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit, QMenu, QMessageBox, QSpinBox,
)
from qasync import asyncSlot

from relay_client_core import settings_fields

from .browser_state import PROGRESS_ROLE, BrowserStore
from .naming import display_name
from .diagnostics import ClientLog
from .discovery import ServerDiscovery
from .downloads import DownloadManager
from .history import HistoryStore, source_key
from .playback_state import PlaybackSnapshot, Transitions
from .settings import FAST_FORWARD_MAX_S, MPV_DEFAULTS
from .theme import Icons, style_menu
from .widgets import AccentPicker, FlatSwitch, IconButton, SegmentedSwitch


class DesktopFeatures:
    def _init_feature_state(self):
        self.history = HistoryStore(self.settings._qs, self.settings.history_limit)
        self.browser_state = BrowserStore(self.settings._qs)
        self.transitions = Transitions()
        self._listing_generation = 0
        self._browser_endpoint = None
        self._listing_endpoint = None
        self._restoring_browser = False
        self._transitioning = False
        self._restart_snapshot = None
        self._history_key = None
        self._last_history_save = self._last_log_sample = 0.0
        self._stable_position = False
        self._closing = False
        self._close_ready = False
        self._pending_defaults = {}
        log_root = self.options.log_root or Path(QStandardPaths.writableLocation(QStandardPaths.DocumentsLocation))
        self.client_log = ClientLog(log_root)
        self.client_log.enable(self.settings.file_logging)
        self.client_log.record("application_start")
        self.discovery = ServerDiscovery(self._nearby_changed,
            lambda message: self.client_log.record("discovery_failure", message=message))
        # None while another player window has the downloads (_take_downloads).
        self.downloads: DownloadManager | None = None
        self._downloads_lock = None

    def _init_feature_controls(self, layout):
        def group(title):
            box = QGroupBox(title)
            form = QFormLayout(box)
            form.setRowWrapPolicy(QFormLayout.WrapAllRows)
            layout.addWidget(box)
            return form
        # Video timing: how mpv paces frames. The switch tells mpv the display's
        # refresh rate; the mode and interpolation are mpv options. Those and
        # the subtitle defaults are the player's own settings, set on mpv at
        # runtime (mpv.conf is not read).
        timing_form = group("Video timing")
        self.display_sync_check = FlatSwitch("Sync video to the display while windowed")
        self.display_sync_check.setChecked(self.settings.display_sync)
        self.display_sync_check.setToolTip(
            "Tell mpv the display's refresh rate while the window is not fullscreen. It cannot see the "
            "display from inside this player, so its Display synchronization modes, and Motion "
            "interpolation, which needs one, only take effect with this on. In fullscreen mpv keeps "
            "its own timing: pacing by the display renders every refresh and costs about 3 W more on "
            "battery.")
        self.display_sync_check.toggled.connect(self._set_display_sync)
        timing_form.addRow(self.display_sync_check)
        self.display_sync_hint = QLabel()
        self.display_sync_hint.setWordWrap(True)
        self.display_sync_hint.setProperty("role", "faint")
        subtitle_form = group("Subtitles")
        self.mpv_controls = {}
        choices = {
            "sid": [("Auto", "auto"), ("Off", "no")],
            "video-sync": [
                ("Audio (default)", "audio"),
                ("Display, resample audio to match (display-resample)", "display-resample"),
                ("Display, repeat or drop video frames (display-vdrop)", "display-vdrop"),
            ],
            "interpolation": [("Off", "no"), ("On", "yes")],
            "tscale": [(v, v) for v in ("oversample", "linear", "catmull_rom", "mitchell")],
        }
        titles = {"sid": "Default subtitle selection", "slang": "Preferred subtitle languages (in order)",
                  "video-sync": "Video synchronization", "interpolation": "Motion interpolation", "tscale": "Interpolation scaler"}
        for name in MPV_DEFAULTS:
            if name == "slang":
                widget = QLineEdit()
                widget.setPlaceholderText("e.g. en,ja")
                widget.editingFinished.connect(lambda: self._edit_mpv_default("slang", self.mpv_controls["slang"].text()))
            else:
                widget = QComboBox()
                self._bound_settings_combo(widget)
                for label, value in choices[name]:
                    widget.addItem(label, value)
                widget.activated.connect(lambda _index, key=name: self._edit_mpv_default(key, self.mpv_controls[key].currentData()))
            self.mpv_controls[name] = widget
            (subtitle_form if name in ("sid", "slang") else timing_form).addRow(titles[name], widget)
        timing_form.addRow(self.display_sync_hint)
        self._show_mpv_defaults()
        if hasattr(self.player, "apply_defaults"):
            try:
                self.player.apply_defaults(self.settings.mpv_defaults)
            except Exception as err:
                self._error("Could not apply mpv settings", str(err))
        form = group("Controls")
        self.fast_forward_spin = QSpinBox()
        self.fast_forward_spin.setRange(1, FAST_FORWARD_MAX_S)
        self.fast_forward_spin.setSuffix(" s")
        self.fast_forward_spin.setValue(self.settings.fast_forward_s)
        self.fast_forward_spin.setToolTip("How far the skip buttons move forward and back.")
        self.fast_forward_spin.valueChanged.connect(self._set_fast_forward)
        form.addRow("Skip amount", self.fast_forward_spin)
        form = group("Library")
        self.autoplay_check = FlatSwitch("Play the next video automatically")
        self.autoplay_check.setChecked(self.settings.autoplay)
        self.autoplay_check.toggled.connect(lambda value: setattr(self.settings, "autoplay", value))
        form.addRow(self.autoplay_check)
        self.history_limit_spin = QSpinBox()
        self.history_limit_spin.setRange(1, 1000)
        self.history_limit_spin.setValue(self.settings.history_limit)
        self.history_limit_spin.valueChanged.connect(self._set_history_limit)
        form.addRow("History entries", self.history_limit_spin)
        self.simplify_names_check = FlatSwitch("Simplify file names")
        self.simplify_names_check.setChecked(self.settings.simplify_names)
        self.simplify_names_check.setToolTip(
            "Show video files without the extension or the release details in brackets and "
            "parentheses, with the episode number first. The full name stays in the tooltip.")
        self.simplify_names_check.toggled.connect(self._set_simplify_names)
        form.addRow(self.simplify_names_check)
        form = group("Downloads")
        self.downloads_dir_edit = QLineEdit(self.settings.downloads_dir)
        self.downloads_dir_edit.setToolTip("Where new upscaled downloads are saved")
        self.downloads_dir_edit.editingFinished.connect(
            lambda: self._set_downloads_dir(self.downloads_dir_edit.text()))
        browse = IconButton(Icons.folder, size=32, icon_size=18)
        browse.setToolTip("Choose a folder")
        browse.clicked.connect(self._choose_downloads_dir)
        folder_row = QHBoxLayout()
        folder_row.setSpacing(4)
        folder_row.addWidget(self.downloads_dir_edit, stretch=1)
        folder_row.addWidget(browse)
        form.addRow("Folder", folder_row)
        form = group("Appearance")
        self.theme_switch = SegmentedSwitch([("Auto", "auto"), ("Dark", "dark"), ("Light", "light")])
        self.theme_switch.set_current(self.settings.theme_mode)
        self.theme_switch.selected.connect(self._set_theme_mode)
        form.addRow("Theme", self.theme_switch)
        # Accent colour: follow the video, a preset, or any hue.
        self.accent_picker = AccentPicker()
        self.accent_picker.set_value(self.settings.accent)
        self.accent_picker.picked.connect(self._set_accent)
        self.accent_hint = QLabel()
        self.accent_hint.setProperty("role", "faint")
        form.addRow("Accent colour", self.accent_picker)
        form.addRow(self.accent_hint)
        self._show_accent_hint()
        form = group("Diagnostics")
        self.diagnostics_check = FlatSwitch("Show playback diagnostics")
        self.diagnostics_check.setChecked(self.settings.diagnostics)
        self.diagnostics_check.toggled.connect(self._set_diagnostics)
        self.player_status.setVisible(self.settings.diagnostics)
        form.addRow(self.diagnostics_check)
        self.logging_check = FlatSwitch("Write client diagnostic logs")
        self.logging_check.setChecked(self.settings.file_logging)
        self.logging_check.toggled.connect(self._set_logging)
        form.addRow(self.logging_check)
        self.log_path_label = QLabel(str(self.client_log.root))
        self.log_path_label.setWordWrap(True)
        self.log_path_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        form.addRow(self.log_path_label)
        layout.addStretch(1)
        self.tree.setContextMenuPolicy(Qt.CustomContextMenu)
        self.tree.customContextMenuRequested.connect(self._local_history_menu)
        if self.browser_state.tab == "Downloads":
            self.browser_panel.setCurrentWidget(self.downloads_panel)
        self.browser_panel.currentChanged.connect(self._browser_tab_changed)
        self.downloads_panel.play_requested.connect(self.on_download_activated)
        self.downloads_panel.remove_requested.connect(self._ask_to_remove_download)
        self.downloads_panel.retry_requested.connect(self._retry_download)
        self.downloads_panel.folder_requested.connect(self.on_open_downloads_folder)
        self.downloads_panel.watched_requested.connect(self._mark_download)
        self._take_downloads()
        self.seek_slider.sliderMoved.connect(self._scrub_preview)
        self.seek_slider.cancelled.connect(self._cancel_scrub)
        self._browser_save_timer = QTimer(self)
        self._browser_save_timer.setSingleShot(True)
        self._browser_save_timer.setInterval(250)
        self._browser_save_timer.timeout.connect(self._capture_browser)
        self._feature_timer = QTimer(self)
        self._feature_timer.setInterval(1000)
        self._feature_timer.timeout.connect(self._feature_tick)
        self._feature_timer.start()
        if hasattr(self.player, "telemetry_changed"):
            self.player.telemetry_changed.connect(self._on_telemetry)
        if hasattr(self.player, "log_message"):
            self.player.log_message.connect(lambda level, prefix, message: self.client_log.record("mpv", level=level, prefix=prefix, message=message))
        QTimer.singleShot(0, self._start_feature_services)

    def _start_feature_services(self):
        if self._closing:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self.client_log.install_hooks(loop)
        self._services_started = True
        if self.downloads is not None:
            self.downloads.start()
        if self.options.discovery:
            self._discovery_task = asyncio.create_task(self.discovery.start())

    def _nearby_changed(self, servers):
        self.nearby_menu.clear()
        if not servers:
            action = self.nearby_menu.addAction("No nearby servers found")
            action.setEnabled(False)
        for server in sorted(servers.values(), key=lambda s: s.name.casefold()):
            for address in server.addresses:
                action = self.nearby_menu.addAction(f"{server.name} — {address}")
                action.triggered.connect(lambda checked=False, address=address: self.host_edit.setText(address))

    def _show_mpv_defaults(self):
        for name, value in self.settings.mpv_defaults.items():
            control = self.mpv_controls[name]
            control.blockSignals(True)
            if isinstance(control, QLineEdit):
                control.setText(value)
            else:
                control.setCurrentIndex(max(0, control.findData(value)))
            control.blockSignals(False)
        self._show_display_sync_hint()

    def _edit_mpv_default(self, name, value):
        value = str(value).strip()
        if value == self.settings.mpv_defaults[name]:
            return
        self.settings.set_mpv_default(name, value)
        self._show_mpv_defaults()
        # Applied once no stream transition is in flight (_apply_pending_defaults).
        self._pending_defaults[name] = value
        self._apply_pending_defaults()

    def _apply_pending_defaults(self):
        if self._transitioning or self._pending_seek_s is not None or getattr(self.player, "_reloading", False):
            return
        if self._session_source and not getattr(self.player, "_epoch_released", True):
            return
        if hasattr(self.player, "apply_defaults") and self._pending_defaults:
            try:
                self.player.apply_defaults(self._pending_defaults)
                self._pending_defaults.clear()
            except Exception as err:
                self._pending_defaults.clear()
                self._error("Could not apply mpv settings", str(err))

    def _set_history_limit(self, value):
        self.settings.history_limit = value
        self.history.limit = value
        self.history.flush()
        self._refresh_history_labels()

    def _set_fast_forward(self, value):
        self.settings.fast_forward_s = value
        self._show_skip_amount(self.settings.fast_forward_s)

    def _set_theme_mode(self, mode):
        self.settings.theme_mode = mode
        self._apply_theme_mode(mode)

    def _set_display_sync(self, value):
        self.settings.display_sync = value
        self._apply_display_pacing()
        self._show_display_sync_hint()

    def _show_display_sync_hint(self):
        """Say what the switch and the mode add up to; either alone does nothing."""
        defaults = self.settings.mpv_defaults
        mode = defaults["video-sync"]
        display_mode = mode.startswith("display-")
        paced_by_display = self.settings.display_sync and display_mode
        if paced_by_display:
            text = ("Video is paced by the display while the window is not fullscreen; "
                    "in fullscreen mpv keeps its own timing.")
        elif self.settings.display_sync:
            text = ("No effect yet: Video synchronization is set to audio. "
                    "Choose a Display mode to pace video by the display.")
        elif display_mode:
            text = (f"{mode} is set but inactive: mpv cannot see the display from inside this player. "
                    "Turn the switch on to let it take effect.")
        else:
            text = "Video is paced by audio, mpv's default."
        if defaults["interpolation"] == "yes":
            text += (" Motion interpolation works only while the window is not fullscreen." if paced_by_display
                     else " Motion interpolation is on but has no effect until video is paced by the display.")
        self.display_sync_hint.setText(text)

    def _set_accent(self, value):
        self.settings.accent = value
        self._show_accent_hint()
        self._accent_setting_changed()

    def _show_accent_hint(self):
        value = self.settings.accent
        self.accent_hint.setText(
            "Follows the video that is playing" if value == "auto"
            else "Custom" if self.accent_picker.custom else "")

    def _set_diagnostics(self, value):
        self.settings.diagnostics = value
        self.player_status.setVisible(value)

    def _set_logging(self, value):
        self.settings.file_logging = value
        self.client_log.enable(value)
        if value and getattr(self.player, "renderer", None):
            # Chosen at the first render context, likely before logging was on.
            self.client_log.record("mpv", level="info", prefix="relay",
                                   message=f"mpv renders with its {self.player.renderer} renderer")

    def _feature_tick(self):
        if time.monotonic() - self._last_history_save >= 5:
            self._save_history()
        self._apply_pending_defaults()
        if self.downloads is None:
            self._take_downloads()  # the other player may have closed
        elif any(item.state == "active" for item in self.downloads.items):
            self._show_downloads()
        path = self.client_log.path or self.client_log.root
        self.log_path_label.setText(f"{path}" + (f"\nLogging stopped: {self.client_log.error}" if self.client_log.error else ""))

    def _on_telemetry(self, sample):
        self._stable_position = sample.stable
        if sample.stable and self._awaiting_first_frame:
            # A session opened paused reports no position change to wait for.
            self._awaiting_first_frame = False
            self._update_loading()
        if self._duration_s is None and sample.duration:
            self._duration_s = sample.duration
        self._watch_keep_up(sample)
        if time.monotonic() - self._last_log_sample >= 10:
            self._last_log_sample = time.monotonic()
            self.client_log.record("telemetry", **asdict(sample))

    def _watch_keep_up(self, sample):
        """Say it once per video when the stream does not keep up with playback."""
        if (not sample.stable or self._paused or self._transitioning
                or self._session_source not in ("uplink", "server_file")
                or not getattr(self.client, "connected", True)
                or getattr(self.client, "resuming", False)
                or getattr(self.client, "reattaching", False)):
            self._keep_up.pause()
            return
        if (not self._keep_up.sample(
                time.monotonic(), sample.received_s, sample.starved, sample.speed)
                or self._history_key in self._keep_up_told):
            return
        handle = self.windowHandle()
        if not self.options.headless and (handle is None or not handle.isExposed()):
            return  # nobody would see it: said once the window is back
        self._keep_up_told.add(self._history_key)
        session = getattr(self.client, "session", None)
        model = getattr(session, "model", None) or self.settings.model
        self.client_log.record("not_keeping_up", model=model, quality=self.settings.quality_tier)
        remedies = []
        # Auto may have picked no model at all, which the session does not say.
        if model != "passthrough" and not getattr(session, "model_skipped_by_bounds", False):
            remedies.append("a smaller model")
        lossy = [option["id"] for option in self._server_caps.get("quality_options") or []
                 if not option.get("lossless")]
        if not lossy or self.settings.quality_tier != lossy[-1]:  # listed from best to lowest
            remedies.append("a lower stream quality")
        self.video_notice.show_text("Video arrives slower than it plays. " + (
            f"{' or '.join(remedies).capitalize()} may help." if remedies
            else "Check the connection to the server."))

    def _key_for(self, source, path):
        host = self.client.host if self.client else self.settings.server_host
        port = self.client.port if self.client else self.settings.server_port
        server_id = self._server_caps.get("server_id") if self.client else None
        return source_key(source, path, host, port, server_id)

    def _save_history(self, *, completed=False):
        if not self._history_key or (not completed and (
            not self._stable_position or self._pending_seek_s is not None or self._slider_down
            or self._transitioning or getattr(self.player, "_reloading", False)
        )):
            return
        self.history.save(self._history_key, self._position_s, self._duration_s, completed=completed)
        self._last_history_save = time.monotonic()
        self._refresh_history_labels()

    def _snapshot(self):
        if not self._session_path or not self._session_source:
            return self._restart_snapshot
        tracks = self.player.track_choices() if hasattr(self.player, "track_choices") else {}
        audio_delay, sub_delay = (self.player.delay_state() if hasattr(self.player, "delay_state")
                                  else (self.audio_delay.value(), self.sub_delay.value()))
        return PlaybackSnapshot(self._session_source, self._session_path, self._position_s,
                                self._duration_s, self._paused, tracks, audio_delay, sub_delay)

    def _set_simplify_names(self, value):
        self.settings.simplify_names = value
        self.local_proxy.simplify_names = value
        self._refresh_history_labels()
        self._show_now_playing(*self._now_raw)

    def _shown_name(self, name: str) -> str:
        return display_name(name) if self.settings.simplify_names else name

    def _refresh_history_labels(self):
        self.local_proxy.invalidate()
        self._show_downloads()
        if self.server_model is None:
            return
        def visit(parent):
            for i in range(parent.rowCount()):
                item = parent.child(i)
                path = item.data(Qt.UserRole)
                if path and item.data(Qt.UserRole + 1) == "file":
                    entry = self.history.entries.get(self._key_for("server_file", path))
                    name = PurePosixPath(path).name
                    item.setText(self._shown_name(name))
                    item.setData(entry.progress if entry else None, PROGRESS_ROLE)
                    item.setToolTip(f"{name}  —  {entry.description}" if entry else name)
                visit(item)
        visit(self.server_model.invisibleRootItem())

    def _history_menu(self, tree, point, source, path):
        if not path:
            return
        menu = QMenu(tree)
        style_menu(menu)
        if source == "server_file" and self.downloads is not None and self._server_caps.get("downloads") is True:
            menu.addAction("Download upscaled").triggered.connect(lambda: self._download_upscaled(path))
            menu.addSeparator()
        key = self._key_for(source, path)
        for label, watched in (("Mark watched", True), ("Mark unwatched", False)):
            action = menu.addAction(label)
            action.triggered.connect(lambda checked=False, value=watched: self._mark_history(key, value))
        menu.setAttribute(Qt.WA_DeleteOnClose)
        menu.popup(tree.viewport().mapToGlobal(point))

    def _mark_history(self, key, watched):
        self.history.mark(key, watched)
        self._refresh_history_labels()

    def _local_history_menu(self, point):
        index = self.local_proxy.mapToSource(self.tree.indexAt(point))
        if index.isValid() and not self.fs_model.isDir(index):
            self._history_menu(self.tree, point, "uplink", self.fs_model.filePath(index))

    def _server_history_menu(self, point):
        index = self.server_tree.indexAt(point)
        if index.data(Qt.UserRole + 1) == "file":
            self._history_menu(self.server_tree, point, "server_file", index.data(Qt.UserRole))

    def _browser_tab_changed(self, _index):
        # Also while a listing loads: it ends by showing the tab named here.
        self.browser_state.tab = self.browser_panel.tabText(self.browser_panel.currentIndex())
        self.browser_state.save()
        if self.browser_panel.currentWidget() is self.downloads_panel:
            self._show_downloads()
            self.on_downloads_shown()

    def _capture_browser(self):
        if not self._restoring_browser:
            self.browser_state.capture(self._listing_endpoint, self.server_tree, self.server_model)

    # -- downloads -----------------------------------------------------------

    def _take_downloads(self):
        """Own the downloads, unless another player window does: two of them
        would write the same files."""
        if self._closing:
            return
        root = self.options.lock_root or (
            Path(QStandardPaths.writableLocation(QStandardPaths.GenericCacheLocation)) / "upscale-relay")
        try:
            root.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass  # the lock then fails, and says so
        if self._downloads_lock is None:
            self._downloads_lock = QLockFile(str(root / "downloads.lock"))
            self._downloads_lock.setStaleLockTime(0)  # only a dead process's lock is stale
        if not self._downloads_lock.tryLock(0):
            self.downloads_panel.show_message(
                "Another open player window is looking after the downloads."
                if self._downloads_lock.error() == QLockFile.LockFailedError
                else f"Downloads are off: could not write to {root}.")
            return
        self.settings._qs.sync()  # what the other window saved
        self.downloads = DownloadManager(
            self.settings._qs, lambda host, port: self.credentials.get(host, port),
            self._show_downloads, self.client_log.record)
        if self.client is not None:
            self.downloads.server_seen(self.client.host, self.client.port, self._server_caps.get("server_id"))
        self.downloads_panel.show_message("")
        self._show_downloads()
        if getattr(self, "_services_started", False):
            self.downloads.start()

    def _show_downloads(self):
        if self.downloads is None:
            return
        # Unfinished ones first, as they were asked for; then the videos, in
        # the order chosen for the libraries (copies of one, as asked for).
        def order(item):
            if item.state != "done":
                return 0, 0, "", item.added
            newest = self.settings.browser_sort == "mtime"
            return 1, -item.ended if newest else 0, item.name.casefold(), item.added

        def watched(item):
            entry = self.history.entries.get(item.history_key)
            return entry.progress or None if entry else None

        self.downloads_panel.refresh(sorted(self.downloads.items, key=order), self._shown_name, watched)

    def _download_upscaled(self, path):
        if self.client is None or self.downloads is None:
            return
        config = self._session_config(path, "server_file", self._download_display_target())
        item, new = self.downloads.add(
            host=self.client.host, port=self.client.port, server_id=self._server_caps.get("server_id"),
            path=path, settings=settings_fields(config, self._server_caps), folder=self.settings.downloads_dir)
        self.statusBar().showMessage(
            f"Added to Downloads: {item.name}" if new else f"Already downloading {item.name}", 5000)

    def _retry_download(self, id_):
        item = self.downloads.get(id_) if self.downloads else None
        if item is not None and not self.downloads.retry(item):
            self.statusBar().showMessage(f"Already downloading {item.name}", 5000)

    def _mark_download(self, id_, watched):
        item = self.downloads.get(id_) if self.downloads else None
        if item is not None:
            self._mark_history(item.history_key, watched)

    def _ask_to_remove_download(self, id_):
        """A finished video is deleted only after asking; what is not finished
        goes at once."""
        item = self.downloads.get(id_) if self.downloads else None
        if item is None:
            return
        if item.state != "done":
            self.on_remove_download(id_)
            return
        # Never exec(): a nested event loop re-enters asyncio tasks.
        box = QMessageBox(QMessageBox.Question, "Delete download",
                          f"Delete this video from your computer?\n\n{item.file}", QMessageBox.Cancel, self)
        box.setTextFormat(Qt.PlainText)
        delete = box.addButton("Delete", QMessageBox.DestructiveRole)
        delete.clicked.connect(lambda: self.on_remove_download(id_))
        box.setAttribute(Qt.WA_DeleteOnClose)
        box.open()

    @asyncSlot(str)
    async def on_remove_download(self, id_):
        item = self.downloads.get(id_) if self.downloads else None
        if item is None:
            return
        if self._playing_download is item:
            await self._run_transition(self._stop_session)  # Windows keeps an open file
        try:
            await self.downloads.remove(item)
        except OSError as err:
            self._error("Could not delete the video", str(err))

    @asyncSlot()
    async def on_downloads_shown(self):
        if self.downloads is not None:
            await self.downloads.check_files()

    @asyncSlot(str)
    async def on_open_downloads_folder(self, id_):
        item = self.downloads.get(id_) if id_ and self.downloads else None
        folder = Path(item.file).parent if item is not None else Path(self.settings.downloads_dir)
        try:
            await asyncio.to_thread(folder.mkdir, parents=True, exist_ok=True)
        except OSError as err:
            self._error("Could not open the folder", str(err))
            return
        if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder))):
            self._error("Could not open the folder", str(folder))

    def _set_downloads_dir(self, text):
        """For new downloads; one under way stays where it began."""
        folder = Path(os.path.expanduser(text.strip())) if text.strip() else None
        if folder is not None and not folder.is_absolute():
            self.statusBar().showMessage(f"not a full path: {text}", 5000)
        elif str(folder or "") != self.settings.downloads_dir:
            self.settings.downloads_dir = str(folder or "")
        self.downloads_dir_edit.setText(self.settings.downloads_dir)

    def _choose_downloads_dir(self):
        dialog = QFileDialog(self, "Choose the downloads folder", self.settings.downloads_dir)
        dialog.setFileMode(QFileDialog.Directory)
        dialog.setOption(QFileDialog.ShowDirsOnly)
        dialog.setAttribute(Qt.WA_DeleteOnClose)
        dialog.fileSelected.connect(self._set_downloads_dir)
        dialog.open()  # never exec()

    async def _close_downloads(self):
        if self.downloads is not None:
            await self.downloads.close()
        if self._downloads_lock is not None:
            self._downloads_lock.unlock()

    def _scrub_preview(self, value):
        if self._duration_s is not None:
            self._slider_down = True
            target = value / 1000 * self._duration_s
            minutes, seconds = divmod(int(target), 60)
            self.pos_label.setText(f"{minutes:02d}:{seconds:02d} ({target - self._position_s:+.1f}s)")

    def _cancel_scrub(self):
        self._slider_down = False
        self._show_position(self._position_s)

    async def _next_sibling(self, snapshot, valid):
        # Local paths are native (a sibling found here comes back with
        # backslashes on Windows); server paths are always POSIX.
        name = (Path if snapshot.source == "uplink" else PurePosixPath)(snapshot.path).name
        current = (name.casefold(), name)
        if snapshot.source == "uplink":
            from .main_window import VIDEO_EXTENSIONS
            allowed = {p[1:] for p in VIDEO_EXTENSIONS}
            def siblings():
                return sorted((p for p in Path(snapshot.path).parent.iterdir()
                               if p.is_file() and p.suffix.casefold() in allowed), key=lambda p: (p.name.casefold(), p.name))
            for path in await asyncio.to_thread(siblings):
                if not valid():
                    return None
                if (path.name.casefold(), path.name) > current:
                    entry = self.history.entries.get(self._key_for("uplink", str(path)))
                    if not entry or not entry.watched:
                        return str(path)
            return None
        if snapshot.source != "server_file" or self.client is None:
            return None
        parent = str(PurePosixPath(snapshot.path).parent)
        parent = "" if parent == "." else parent
        cursor = None
        seen = set()
        while valid():
            kwargs = {"sort": "name"} if "name" in self._server_caps.get("library_sort", []) else {}
            page = await self.client.fetch_library_page(parent, cursor=cursor, limit=100, **kwargs)
            if not valid():
                return None
            for node in page["tree"].get("children", []):
                if node.get("type") == "file" and (node["name"].casefold(), node["name"]) > current:
                    entry = self.history.entries.get(self._key_for("server_file", node["path"]))
                    if not entry or not entry.watched:
                        return node["path"]
            cursor = page.get("next_cursor")
            if cursor is None or cursor in seen:
                return None
            seen.add(cursor)
        return None
