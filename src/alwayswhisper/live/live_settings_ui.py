"""Native macOS settings panel and context menu, constructed lazily from the overlay."""
from __future__ import annotations

from .live_settings import ENGINE_LABELS, TRANSCRIBE_ENGINES
from .transcription_modes import LANGUAGE_MODES, MODE_DESCRIPTIONS, MODE_LABELS

_Delegate = None
_ContextDelegate = None


class CaptionContextMenu:
    """Right-click menu for the caption overlay (Dynamic Island and free mode)."""

    def __init__(self, owner):
        import AppKit as A
        global _ContextDelegate
        if _ContextDelegate is None:
            class _CaptionContextDelegate(A.NSObject):
                def showSettings_(self, sender):
                    if self.owner is not None:
                        self.owner._show_settings()

                def quitTranscription_(self, sender):
                    if self.owner is not None:
                        self.owner.request_quit()
            _ContextDelegate = _CaptionContextDelegate
        self.target = _ContextDelegate.alloc().init()
        self.target.owner = owner
        self.menu = A.NSMenu.alloc().initWithTitle_("文字起こし")
        self.menu.setAutoenablesItems_(False)
        settings = self.menu.addItemWithTitle_action_keyEquivalent_(
            "音声入力の設定…", "showSettings:", ""
        )
        settings.setTarget_(self.target)
        self.menu.addItem_(A.NSMenuItem.separatorItem())
        self.quit_item = self.menu.addItemWithTitle_action_keyEquivalent_(
            "文字起こしを終了", "quitTranscription:", ""
        )
        self.quit_item.setTarget_(self.target)

    def close(self):
        self.target.owner = None
        self.menu.cancelTracking()


class LiveSettingsWindow:
    """Floating settings window for live engine and language switching."""

    def __init__(self, owner):
        import AppKit as A
        global _Delegate
        self.A, self.owner = A, owner
        if _Delegate is None:
            class _LiveSettingsDelegate(A.NSObject):
                def changeEngine_(self, sender):
                    self.owner.change_engine()

                def changeLanguage_(self, sender):
                    self.owner.change_language()

                def closeSettings_(self, sender):
                    self.owner.panel.close()

                def quitTranscription_(self, sender):
                    self.owner.quit_transcription()
            _Delegate = _LiveSettingsDelegate
        self.delegate = _Delegate.alloc().init()
        self.delegate.owner = self
        style = (
            A.NSWindowStyleMaskTitled
            | A.NSWindowStyleMaskClosable
            | A.NSWindowStyleMaskNonactivatingPanel
        )
        self.panel = A.NSPanel.alloc().initWithContentRect_styleMask_backing_defer_(
            A.NSMakeRect(0, 0, 480, 300), style, A.NSBackingStoreBuffered, False
        )
        self.panel.setTitle_("音声入力の設定")
        self.panel.setReleasedWhenClosed_(False)
        self.panel.setFloatingPanel_(True)
        self.panel.setHidesOnDeactivate_(False)
        self.panel.setLevel_(A.NSScreenSaverWindowLevel)
        self.panel.setCollectionBehavior_(
            A.NSWindowCollectionBehaviorCanJoinAllSpaces
            | A.NSWindowCollectionBehaviorFullScreenAuxiliary
        )
        self.panel.setDelegate_(self.delegate)
        self.content = self.panel.contentView()

        self.label("音声認識エンジン", 24, 256, 432, bold=True)
        self.engine = A.NSPopUpButton.alloc().initWithFrame_pullsDown_(
            A.NSMakeRect(24, 213, 432, 32), False
        )
        self.engine.setTarget_(self.delegate)
        self.engine.setAction_("changeEngine:")
        for eng in TRANSCRIBE_ENGINES:
            self.engine.addItemWithTitle_(ENGINE_LABELS[eng])
        self.content.addSubview_(self.engine)
        self.label(
            "OpenAI Whisper API は話しながら単語単位で逐次表示します（OPENAI_API_KEYが必要）。",
            24, 188, 432, small=True,
        )

        self.label("言語モード", 24, 148, 432, bold=True)
        self.language = A.NSPopUpButton.alloc().initWithFrame_pullsDown_(
            A.NSMakeRect(24, 105, 432, 32), False
        )
        self.language.setTarget_(self.delegate)
        self.language.setAction_("changeLanguage:")
        for mode in LANGUAGE_MODES:
            self.language.addItemWithTitle_(f"{MODE_LABELS[mode]}  {MODE_DESCRIPTIONS[mode]}")
        self.content.addSubview_(self.language)

        self.status = self.label(
            "変更はすぐに反映され、エンジンの選択は次回の起動にも引き継がれます。",
            24, 46, 432, height=48, small=True,
        )
        self.quit_button = self.button("文字起こしを終了", 24, 10, 170, 30, "quitTranscription:")
        self.quit_button.setEnabled_(owner.can_quit)
        self.button("閉じる", 352, 10, 104, 30, "closeSettings:")
        self.refresh()

    @property
    def visible(self):
        return bool(self.panel.isVisible())

    def label(self, text, x, y, width, height=24, bold=False, small=False):
        A = self.A
        label = A.NSTextField.labelWithString_(text)
        label.setFrame_(A.NSMakeRect(x, y, width, height))
        label.setFont_(
            A.NSFont.boldSystemFontOfSize_(14)
            if bold
            else A.NSFont.systemFontOfSize_(11 if small else 13)
        )
        if small:
            label.setTextColor_(A.NSColor.secondaryLabelColor())
        label.setLineBreakMode_(A.NSLineBreakByWordWrapping)
        label.setMaximumNumberOfLines_(3 if height > 24 else 1)
        self.content.addSubview_(label)
        return label

    def button(self, title, x, y, width, height, action):
        A = self.A
        button = A.NSButton.alloc().initWithFrame_(A.NSMakeRect(x, y, width, height))
        button.setTitle_(title)
        button.setBezelStyle_(A.NSBezelStyleRounded)
        button.setTarget_(self.delegate)
        button.setAction_(action)
        self.content.addSubview_(button)
        return button

    def message(self, text, error=False):
        self.status.setStringValue_(str(text))
        self.status.setTextColor_(
            self.A.NSColor.systemRedColor() if error else self.A.NSColor.secondaryLabelColor()
        )

    def refresh(self):
        settings = self.owner._live_settings
        active_engine = self.owner._engine_pending or self.owner._engine or settings.transcribe_engine
        if active_engine in TRANSCRIBE_ENGINES:
            self.engine.selectItemAtIndex_(TRANSCRIBE_ENGINES.index(active_engine))
        can_switch_engine = (
            self.owner._engine_change is not None
            and self.owner._engine_pending is None
            and (self.owner._engine in TRANSCRIBE_ENGINES or self.owner._engine is None)
        )
        self.engine.setEnabled_(can_switch_engine)

        active_lang = self.owner._language_pending or self.owner._language
        if active_lang in LANGUAGE_MODES:
            self.language.selectItemAtIndex_(LANGUAGE_MODES.index(active_lang))
        can_switch_lang = (
            self.owner._language_change is not None and self.owner._language_pending is None
        )
        self.language.setEnabled_(can_switch_lang)
        self.quit_button.setEnabled_(self.owner.can_quit)

    def show(self):
        self.refresh()
        panel = getattr(self.owner.renderer, "panel", None)
        screen = (panel.screen() if panel is not None else None) or self.A.NSScreen.mainScreen()
        visible = screen.visibleFrame()
        frame = self.panel.frame()
        x = visible.origin.x + (visible.size.width - frame.size.width) / 2
        y = visible.origin.y + visible.size.height - frame.size.height - 24
        self.panel.setFrameOrigin_(self.A.NSMakePoint(x, max(visible.origin.y, y)))
        self.panel.makeKeyAndOrderFront_(None)

    def change_engine(self):
        index = self.engine.indexOfSelectedItem()
        if not 0 <= index < len(TRANSCRIBE_ENGINES):
            return
        target = TRANSCRIBE_ENGINES[index]
        try:
            self.owner.set_transcribe_engine(target)
            self.message(f"{ENGINE_LABELS[target]} に切り替え、保存しました。")
        except Exception as exc:
            self.message(f"エンジンを変更できません: {exc}", True)
        self.refresh()

    def change_language(self):
        index = self.language.indexOfSelectedItem()
        if not 0 <= index < len(LANGUAGE_MODES):
            return
        target = LANGUAGE_MODES[index]
        try:
            self.owner.request_language(target)
            self.message(f"言語モードを {MODE_LABELS[target]} に切り替えました。")
        except Exception as exc:
            self.message(f"言語を切り替えられません: {exc}", True)
        self.refresh()

    def quit_transcription(self):
        self.quit_button.setEnabled_(False)
        self.message("トランスクリプトを保存して終了しています…")
        try:
            self.owner.request_quit()
        except Exception as exc:
            self.quit_button.setEnabled_(self.owner.can_quit)
            self.message(f"終了できません: {exc}", True)

    def close(self):
        self.panel.close()
        self.panel.setDelegate_(None)
        self.delegate.owner = None
