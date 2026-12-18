#include "window.hpp"
#include <QApplication>
#include <QFile>
#include <QIcon>
#include <QTimer>
#ifdef Q_OS_MACOS
#include <QTranslator>
#import <AppKit/AppKit.h>

// Cocoa replaces the QAction text when it merges About into the application menu.
class AppMenuTranslator final : public QTranslator {
  public:
    bool isEmpty() const override { return false; }
    QString translate(const char *context, const char *source, const char *, int) const override {
        if (qstrcmp(context, "MAC_APPLICATION_MENU") == 0 && qstrcmp(source, "About %1") == 0)
            return QStringLiteral("关于 %1");
        return {};
    }
};
#endif

int main(int argc, char **argv) {
    QApplication app(argc, argv);
#ifdef Q_OS_MACOS
    NSApp.appearance = [NSAppearance appearanceNamed:NSAppearanceNameDarkAqua];
    AppMenuTranslator menuTranslator;
    app.installTranslator(&menuTranslator);
#endif
    app.setApplicationName("AstroDrizzle Studio");
#ifdef ASTRODRIZZLE_VERSION
    app.setApplicationVersion(QStringLiteral(ASTRODRIZZLE_VERSION));
#endif
    app.setOrganizationName("FluorineZ");
#ifdef Q_OS_WIN
    app.setStyle("Fusion");
    app.setWindowIcon(QIcon(QStringLiteral(":/app/AstroDrizzle.ico")));
#endif
    QFile sheet(":/ui/theme.qss");
    if (sheet.open(QIODevice::ReadOnly))
        app.setStyleSheet(QString::fromUtf8(sheet.readAll()));
    AstroWindow window;
    window.showMaximized();
    const auto args = app.arguments();
    if (args.contains("--smoke-test"))
        QTimer::singleShot(0, &app, &QCoreApplication::quit);
    else if (args.size() == 2)
        QTimer::singleShot(0, &window, [&window, path = args[1]] { window.openSource(path); });
    return app.exec();
}
