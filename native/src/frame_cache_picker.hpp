#pragma once
#include <QWidget>

class QLineEdit;
class QLabel;
class QPushButton;

// The loader takes a snapshot of directory() at the start of each import.
// An empty string means "system default", not the path resolved on a prior run.
class FrameCachePicker final : public QWidget {
  public:
    explicit FrameCachePicker(QWidget *parent = nullptr);
    QString directory() const { return selected; }
    bool choose();
    void showEstimate(qint64 bytes, qint64 available);
    void showCurrent(qint64 bytes);

  private:
    void save(const QString &path);
    void refresh();
    QString selected;
    qint64 currentBytes = 0;
    QLineEdit *display;
    QLabel *space;
    QPushButton *reset;
};
