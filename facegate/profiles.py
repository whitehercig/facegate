"""Dialogs for naming and managing local profiles."""

import logging
import sqlite3

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
)

from .store import MAX_NAME_LENGTH


def enter_name(parent, store, profile=None):
    dialog = QDialog(parent, objectName="profiles")
    dialog.setWindowTitle("Переименовать профиль" if profile else "Регистрация лица")
    dialog.setMinimumWidth(410)
    layout = QVBoxLayout(dialog)
    layout.setContentsMargins(24, 22, 24, 22)
    layout.setSpacing(12)
    layout.addWidget(QLabel("Имя пользователя"))
    name_input = QLineEdit(profile.name if profile else "")
    name_input.setPlaceholderText("Например, Алия Садыкова")
    name_input.setMaxLength(MAX_NAME_LENGTH)
    name_input.setAccessibleName("Имя пользователя")
    layout.addWidget(name_input)

    hint = QLabel("Имя будет показано после успешного входа.")
    hint.setObjectName("muted")
    hint.setWordWrap(True)
    layout.addWidget(hint)

    row = QHBoxLayout()
    row.addStretch()
    cancel = QPushButton("Отмена", objectName="secondary")
    cancel.clicked.connect(dialog.reject)
    row.addWidget(cancel)
    submit = QPushButton("Сохранить" if profile else "Перейти к камере")
    submit.setDefault(True)
    row.addWidget(submit)
    layout.addLayout(row)

    name = None

    def confirm():
        nonlocal name
        try:
            name = store.check_name(name_input.text(), exclude=profile.id if profile else None)
        except ValueError as error:
            hint.setText(str(error))
            name_input.setFocus()
        else:
            dialog.accept()

    submit.clicked.connect(confirm)
    name_input.setFocus()
    name_input.selectAll()
    return name if dialog.exec() == QDialog.DialogCode.Accepted else None


class ProfilesDialog(QDialog):
    def __init__(self, parent, store):
        super().__init__(parent, objectName="profiles")
        self.store = store
        self.enrollment_name = None
        self.setWindowTitle("Профили FaceGate")
        self.resize(490, 370)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 22, 24, 22)
        layout.setSpacing(12)
        description = QLabel("Пользователи с доступом")
        description.setObjectName("muted")
        layout.addWidget(description)
        self.list = QListWidget()
        self.list.setAccessibleName("Зарегистрированные профили")
        self.list.setTextElideMode(Qt.TextElideMode.ElideRight)
        layout.addWidget(self.list, 1)

        row = QHBoxLayout()
        self.rename = QPushButton("Переименовать", objectName="secondary")
        self.rename.clicked.connect(self.rename_profile)
        row.addWidget(self.rename)
        self.remove = QPushButton("Удалить", objectName="secondary")
        self.remove.clicked.connect(self.remove_profile)
        row.addWidget(self.remove)
        row.addStretch()
        add = QPushButton("Добавить человека")
        add.clicked.connect(self.add_profile)
        row.addWidget(add)
        layout.addLayout(row)
        self.list.currentItemChanged.connect(self.update_actions)
        self.refresh()

    def selected(self):
        item = self.list.currentItem()
        return item.data(Qt.ItemDataRole.UserRole) if item else None

    def update_actions(self):
        selected = self.selected() is not None
        self.rename.setEnabled(selected)
        self.remove.setEnabled(selected)

    def refresh(self, selected_id=None):
        self.list.clear()
        for profile in self.store.profiles():
            item = QListWidgetItem(profile.name, self.list)
            item.setData(Qt.ItemDataRole.UserRole, profile)
            if profile.id == selected_id:
                self.list.setCurrentItem(item)
        if self.list.currentItem() is None:
            self.list.setCurrentRow(0)
        self.update_actions()

    def add_profile(self):
        self.enrollment_name = enter_name(self, self.store)
        if self.enrollment_name:
            self.accept()

    def rename_profile(self):
        profile = self.selected()
        if profile is None:
            return
        name = enter_name(self, self.store, profile)
        if name:
            try:
                self.store.rename(profile.id, name)
                self.refresh(profile.id)
            except (sqlite3.DatabaseError, ValueError):
                self.mutation_error()

    def remove_profile(self):
        profile = self.selected()
        if profile is None:
            return
        deleting_owner = self.list.currentRow() == 0
        message = f"Пользователь «{profile.name}» потеряет доступ."
        if deleting_owner and self.list.count() > 1:
            successor = self.list.item(1).data(Qt.ItemDataRole.UserRole)
            message += f" Управление профилями перейдёт к «{successor.name}»."
        confirmation = QMessageBox(
            QMessageBox.Icon.Question,
            "Удалить профиль?",
            message,
            QMessageBox.StandardButton.NoButton,
            self,
        )
        confirmation.setTextFormat(Qt.TextFormat.PlainText)
        delete_button = confirmation.addButton("Удалить", QMessageBox.ButtonRole.DestructiveRole)
        cancel_button = confirmation.addButton("Отмена", QMessageBox.ButtonRole.RejectRole)
        confirmation.setDefaultButton(cancel_button)
        confirmation.setEscapeButton(cancel_button)
        confirmation.exec()
        if confirmation.clickedButton() == delete_button:
            try:
                self.store.erase(profile.id)
                if deleting_owner:
                    self.accept()
                else:
                    self.refresh()
            except (sqlite3.DatabaseError, ValueError):
                self.mutation_error()

    def mutation_error(self):
        logging.exception("Profile mutation failed")
        QMessageBox.warning(self, "Ошибка хранилища", "Не удалось обновить список профилей.")
        self.reject()
