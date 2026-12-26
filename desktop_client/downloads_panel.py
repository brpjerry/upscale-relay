"""The Downloads tab: one row per download, over ``downloads.DownloadManager``."""
from __future__ import annotations

from typing import Callable

from PySide6.QtCore import QEvent, QRect, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QStandardItem, QStandardItemModel
from PySide6.QtWidgets import (
    QApplication, QHBoxLayout, QLabel, QMenu, QStyle, QStyledItemDelegate, QStyleOptionViewItem, QToolTip,
    QVBoxLayout, QWidget,
)

from . import theme
from .browser_state import PROGRESS_ROLE, BrowserTree
from .downloads import Download
from .naming import up_to_episode
from .theme import Icons, style_menu
from .widgets import IconButton, tabular

ID_ROLE = Qt.UserRole
STATE_ROLE = Qt.UserRole + 1
STATUS_ROLE = Qt.UserRole + 2
FRACTION_ROLE = Qt.UserRole + 3  # of an unfinished download; None: not known

_ROW_HEIGHT = 50
_ICON = 18
_ACTION = 28
# What the button at the end of a row does, by the download's state.
_ACTIONS = {"active": (Icons.close, "Cancel"), "failed": (Icons.refresh, "Try again"),
            "done": (Icons.delete, "Delete…")}


def action_rect(row: QRect) -> QRect:
    return QRect(row.right() - _ACTION - 4, row.center().y() - _ACTION // 2 + 1, _ACTION, _ACTION)


class _RowDelegate(QStyledItemDelegate):
    """A name over a line of status, with a bar while it is on its way and a
    button at the end; a finished file's shows under the pointer."""

    def sizeHint(self, _option, _index) -> QSize:
        return QSize(0, _ROW_HEIGHT)

    def helpEvent(self, event, view, option, index) -> bool:
        if (event.type() == QEvent.ToolTip and index.data(STATE_ROLE) in _ACTIONS
                and action_rect(option.rect).contains(event.pos())):
            QToolTip.showText(event.globalPos(), _ACTIONS[index.data(STATE_ROLE)][1], view)
            return True
        return super().helpEvent(event, view, option, index)

    def initStyleOption(self, option, index) -> None:
        super().initStyleOption(option, index)
        option.text = ""  # the style draws only the row's hover and selection

    def paint(self, painter, option, index) -> None:
        opt = QStyleOptionViewItem(option)
        self.initStyleOption(opt, index)
        style = opt.widget.style() if opt.widget is not None else QApplication.style()
        style.drawControl(QStyle.CE_ItemViewItem, opt, painter, opt.widget)
        t, row, state = theme.current(), option.rect, index.data(STATE_ROLE)
        hovered = bool(option.state & QStyle.State_MouseOver)
        selected = bool(option.state & QStyle.State_Selected)
        dpr = opt.widget.devicePixelRatioF() if opt.widget is not None else 1.0

        def icon(path, color, box):
            target = QRectF(0, 0, _ICON, _ICON)
            target.moveCenter(QRectF(box).center())
            pixmap = theme.icon_pixmap(path, color, _ICON, dpr)
            painter.drawPixmap(target, pixmap, QRectF(pixmap.rect()))

        painter.save()
        painter.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        left = QRect(row.left() + 4, row.top(), _ICON, row.height())
        icon(Icons.movie, t.text_dim, left)
        end = action_rect(row)
        if state != "done" or hovered or selected:
            over = hovered and index.model().property("action_under_pointer") == index.data(ID_ROLE)
            if over:
                painter.setPen(Qt.NoPen)
                painter.setBrush(QColor(t.pressed))
                painter.drawEllipse(end)
            icon(_ACTIONS[state][0], t.text if over else t.text_dim, end)

        small = QFont(option.font)
        small.setPixelSize(11)
        text = QRect(left.right() + 9, row.top() + 7, end.left() - left.right() - 14, 18)
        painter.setFont(option.font)
        painter.setPen(QColor(t.text if hovered or selected else t.text_dim))
        name, metrics = index.data(Qt.DisplayRole), painter.fontMetrics()
        if metrics.horizontalAdvance(name) > text.width():
            # What tells two episodes apart is their number, not the release details after it.
            name = metrics.elidedText(up_to_episode(name), Qt.ElideMiddle, text.width())
        painter.drawText(text, Qt.AlignLeft | Qt.AlignVCenter | Qt.TextSingleLine, name)
        text.translate(0, 18)
        painter.setFont(tabular(small))
        watched = index.data(PROGRESS_ROLE)
        if watched:
            label = "Watched" if watched == "\u2713" else f"{watched} watched"
            painter.setPen(QColor(t.text_dim if watched == "\u2713" else t.accent_hi))
            painter.drawText(text, Qt.AlignLeft | Qt.AlignVCenter | Qt.TextSingleLine, label)
            text.setLeft(text.left() + painter.fontMetrics().horizontalAdvance(label + "  "))
        painter.setPen(QColor(t.bad if state == "failed" else t.text_dim if selected else t.text_faint))
        painter.drawText(text, Qt.AlignLeft | Qt.AlignVCenter | Qt.TextSingleLine,
                         painter.fontMetrics().elidedText(index.data(STATUS_ROLE), Qt.ElideRight, text.width()))
        fraction = index.data(FRACTION_ROLE)
        if fraction is not None:
            bar = QRectF(left.right() + 9, row.bottom() - 4, end.left() - left.right() - 14, 2)
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor(t.line))
            painter.drawRoundedRect(bar, 1, 1)
            bar.setWidth(bar.width() * fraction)
            painter.setBrush(QColor(t.accent))
            painter.drawRoundedRect(bar, 1, 1)
        painter.restore()


class _DownloadTree(BrowserTree):
    """The browsers' tree, whose rows end in a button."""

    action_clicked = Signal(str)
    play_requested = Signal(str)
    delete_pressed = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setItemDelegate(_RowDelegate(self))
        self.setHeaderHidden(True)
        self.setRootIsDecorated(False)
        self.setMouseTracking(True)
        self.setUniformRowHeights(True)
        self._pressed = ""

    def _action_at(self, point) -> str:
        index = self.indexAt(point)
        return index.data(ID_ROLE) if index.isValid() and action_rect(self.visualRect(index)).contains(point) else ""

    def _point_at(self, id_: str) -> None:
        if self.model().property("action_under_pointer") != id_:
            self.model().setProperty("action_under_pointer", id_)
            self.viewport().setCursor(Qt.PointingHandCursor if id_ else Qt.ArrowCursor)
            self.viewport().update()

    def mouseMoveEvent(self, event) -> None:
        self._point_at(self._action_at(event.position().toPoint()))
        super().mouseMoveEvent(event)

    def leaveEvent(self, event) -> None:
        self._point_at("")
        super().leaveEvent(event)

    def mousePressEvent(self, event) -> None:
        self._pressed = self._action_at(event.position().toPoint()) if event.button() == Qt.LeftButton else ""
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        super().mouseReleaseEvent(event)
        pressed, self._pressed = self._pressed, ""
        if pressed and pressed == self._action_at(event.position().toPoint()):
            self.action_clicked.emit(pressed)

    def mouseDoubleClickEvent(self, event) -> None:
        point = event.position().toPoint()
        index = self.indexAt(point)
        if event.button() == Qt.LeftButton and index.isValid() and not self._action_at(point):
            self.play_requested.emit(index.data(ID_ROLE))

    def keyPressEvent(self, event) -> None:
        id_ = self.currentIndex().data(ID_ROLE)
        if id_ and event.key() in (Qt.Key_Return, Qt.Key_Enter):
            self.play_requested.emit(id_)
        elif id_ and event.key() == Qt.Key_Delete:
            self.delete_pressed.emit(id_)
        else:
            super().keyPressEvent(event)


class _DownloadModel(QStandardItemModel):
    def find(self, id_: str) -> QStandardItem | None:
        return next((self.item(row) for row in range(self.rowCount())
                     if self.item(row).data(ID_ROLE) == id_), None)


class DownloadsPanel(QWidget):
    """Shows what ``refresh`` is given and says what is asked of it; the
    signals carry a download's id."""

    play_requested = Signal(str)
    remove_requested = Signal(str)
    retry_requested = Signal(str)
    folder_requested = Signal(str)  # "": the folder new downloads go to
    watched_requested = Signal(str, bool)

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        title = QLabel("Upscaled videos")
        title.setProperty("role", "dim")
        self.folder_btn = IconButton(Icons.folder, size=30, icon_size=18)
        self.folder_btn.setToolTip("Open the downloads folder")
        self.folder_btn.clicked.connect(lambda: self.folder_requested.emit(""))
        row = QHBoxLayout()
        row.setContentsMargins(20, 0, 12, 0)
        row.addWidget(title)
        row.addStretch(1)
        row.addWidget(self.folder_btn)
        self.placeholder = QLabel()
        self.placeholder.setProperty("role", "faint")
        self.placeholder.setAlignment(Qt.AlignHCenter | Qt.AlignTop)
        self.placeholder.setWordWrap(True)
        self.placeholder.setContentsMargins(24, 24, 24, 0)
        self.tree = _DownloadTree()
        self.model = _DownloadModel(self.tree)
        self.tree.setModel(self.model)
        self.tree.setContextMenuPolicy(Qt.CustomContextMenu)
        self.tree.customContextMenuRequested.connect(self._menu)
        self.tree.play_requested.connect(self.play_requested)
        self.tree.delete_pressed.connect(self.remove_requested)
        self.tree.action_clicked.connect(self._act)
        box = QVBoxLayout()
        box.setContentsMargins(8, 0, 4, 0)
        box.addWidget(self.tree)
        layout.addLayout(row)
        layout.addWidget(self.placeholder, stretch=1)
        layout.addLayout(box, stretch=1)
        self.show_message("")

    def show_message(self, text: str) -> None:
        """``text`` instead of the list; "" shows the list again."""
        self._message = text
        self._show_placeholder()

    def _show_placeholder(self) -> None:
        empty = bool(self._message) or not self.model.rowCount()
        self.placeholder.setText(self._message or (
            "No downloads yet.\n\nRight-click a video in the Server tab and choose Download upscaled, "
            "if your server offers it. The video then plays here without the server."))
        self.placeholder.setVisible(empty)
        self.tree.setVisible(not empty)

    def refresh(self, downloads: list[Download], name_of: Callable[[str], str],
                watched: Callable[[Download], str | None]) -> None:
        """Only what changed is set, so the selection and the scroll position
        stay; another order builds the rows again and keeps the selection."""
        ids = [download.id for download in downloads]
        if [self.model.item(row).data(ID_ROLE) for row in range(self.model.rowCount())] != ids:
            selected = self.tree.currentIndex().data(ID_ROLE)
            self.model.clear()
            for id_ in ids:
                item = QStandardItem()
                item.setEditable(False)
                item.setData(id_, ID_ROLE)
                self.model.appendRow(item)
                if id_ == selected:
                    self.tree.setCurrentIndex(item.index())
        for row, download in enumerate(downloads):
            item, name, status = self.model.item(row), download.name, download.status
            values = {
                Qt.DisplayRole: name_of(name), STATE_ROLE: download.state, STATUS_ROLE: status,
                # A 200th is about what the bar can show.
                FRACTION_ROLE: (round(download.progress * 200) / 200
                                if download.state == "active" and download.progress is not None else None),
                PROGRESS_ROLE: watched(download) if download.state == "done" else None,
                Qt.ToolTipRole: f"{name}\n{status}",
                Qt.AccessibleTextRole: f"{name}, {status}",
            }
            for role, value in values.items():
                if item.data(role) != value:
                    item.setData(value, role)
        self._show_placeholder()

    def _state(self, id_: str) -> str | None:
        item = self.model.find(id_)
        return item.data(STATE_ROLE) if item is not None else None

    def _act(self, id_: str) -> None:
        (self.retry_requested if self._state(id_) == "failed" else self.remove_requested).emit(id_)

    def _menu(self, point) -> None:
        id_ = self.tree.indexAt(point).data(ID_ROLE)
        if not id_:
            return
        state = self._state(id_)
        menu = QMenu(self.tree)
        style_menu(menu)
        menu.setAttribute(Qt.WA_DeleteOnClose)

        def add(text, signal):
            menu.addAction(text).triggered.connect(lambda: signal.emit(id_))

        if state == "done":
            add("Play", self.play_requested)
            add("Open folder", self.folder_requested)
            add("Delete…", self.remove_requested)
            menu.addSeparator()
            for label, watched in (("Mark watched", True), ("Mark unwatched", False)):
                menu.addAction(label).triggered.connect(
                    lambda _checked=False, value=watched: self.watched_requested.emit(id_, value))
        elif state == "failed":
            add("Try again", self.retry_requested)
            add("Remove", self.remove_requested)
        else:
            add("Cancel", self.remove_requested)
        menu.popup(self.tree.viewport().mapToGlobal(point))
