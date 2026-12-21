import AppKit
import SwiftUI

@MainActor
final class AppWindowManager: NSObject, NSWindowDelegate {
    static let shared = AppWindowManager()

    private var onboardingController: NSWindowController?
    private var studioController: NSWindowController?

    private override init() {
        super.init()
    }

    func showOnboarding(coordinator: DictationCoordinator) {
        NSApp.setActivationPolicy(.regular)

        if let existing = onboardingController?.window {
            existing.makeKeyAndOrderFront(nil)
            NSApp.activate(ignoringOtherApps: true)
            return
        }

        let view = OnboardingView(
            coordinator: coordinator,
            onFinish: { [weak self] openStudio in
                self?.closeOnboarding()
                if openStudio {
                    self?.showStudio(coordinator: coordinator)
                }
            }
        )

        let window = makeWindow(
            title: "Idiolect 시작하기",
            size: NSSize(width: 640, height: 560),
            resizable: false,
            rootView: view
        )
        let controller = NSWindowController(window: window)
        onboardingController = controller
        controller.showWindow(nil)
        window.center()
        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
    }

    func closeOnboarding() {
        onboardingController?.window?.close()
        onboardingController = nil
        syncActivationPolicy()
    }

    func showStudio(coordinator: DictationCoordinator, tab: StudioTab? = nil) {
        if let tab {
            coordinator.requestedStudioTab = tab
        }
        NSApp.setActivationPolicy(.regular)

        if let existing = studioController?.window {
            existing.makeKeyAndOrderFront(nil)
            NSApp.activate(ignoringOtherApps: true)
            return
        }

        let view = IdiolectStudioView(
            coordinator: coordinator,
            initialTab: tab ?? .overview,
            onOpenOnboarding: { [weak self] in
                self?.showOnboarding(coordinator: coordinator)
            }
        )

        let window = makeWindow(
            title: "Idiolect Studio",
            size: NSSize(width: 1000, height: 680),
            resizable: true,
            rootView: view
        )
        let minStudioSize = NSSize(width: 880, height: 600)
        window.contentMinSize = minStudioSize
        window.minSize = minStudioSize
        window.collectionBehavior.insert(.fullScreenPrimary)
        let controller = NSWindowController(window: window)
        studioController = controller
        controller.showWindow(nil)
        window.center()
        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
    }

    private func makeWindow<Content: View>(
        title: String,
        size: NSSize,
        resizable: Bool,
        rootView: Content
    ) -> NSWindow {
        var mask: NSWindow.StyleMask = [.titled, .closable, .miniaturizable, .fullSizeContentView]
        if resizable {
            mask.insert(.resizable)
        }
        let window = NSWindow(
            contentRect: NSRect(origin: .zero, size: size),
            styleMask: mask,
            backing: .buffered,
            defer: false
        )
        window.title = title
        window.titleVisibility = .hidden
        window.titlebarAppearsTransparent = true
        window.isMovableByWindowBackground = false
        window.backgroundColor = IdiolectTheme.adaptiveWindowBackground
        window.appearance = nil
        window.isReleasedWhenClosed = false
        window.delegate = self

        let hosting = NSHostingView(rootView: rootView)
        hosting.sizingOptions = []
        hosting.frame = NSRect(origin: .zero, size: size)
        window.contentView = hosting
        return window
    }

    func windowWillClose(_ notification: Notification) {
        guard let closedWindow = notification.object as? NSWindow else { return }
        if closedWindow == onboardingController?.window {
            onboardingController = nil
        } else if closedWindow == studioController?.window {
            studioController = nil
        }
        Task { @MainActor in
            self.syncActivationPolicy()
        }
    }

    private func syncActivationPolicy() {
        let hasVisibleWindow =
            (onboardingController?.window?.isVisible == true)
            || (studioController?.window?.isVisible == true)
        if !hasVisibleWindow {
            NSApp.setActivationPolicy(.accessory)
        }
    }
}
