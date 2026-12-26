#pragma once

#include "astro.hpp"
#include "window_view.hpp"
#include <QMainWindow>
#include <atomic>
#include <memory>
#include <optional>
class FrameCachePicker;
class QCheckBox;
class QCloseEvent;
class QComboBox;
class QDoubleSpinBox;
class QLabel;
class QPlainTextEdit;
class QProgressBar;
class QPushButton;
class QSlider;
class QSpinBox;
class QTableView;
class QThread;
class QTimer;

class AstroWindow final : public QMainWindow {
  public:
    AstroWindow();
    AstroWindow(bool enableCachePicker, qint64 frameMemoryLimit);
    ~AstroWindow() override;
    void openSource(const QString &);

  protected:
#ifdef Q_OS_WIN
    void showEvent(QShowEvent *) override;
#endif
    void closeEvent(QCloseEvent *) override;
    void keyPressEvent(QKeyEvent *) override;

  private:
    using Completion = std::function<void()>;
    using Job = std::function<Completion(const astro::Progress &)>;
    void buildControls(QWidget *);
    void buildViewer(QWidget *);
    enum class JobKind { Other, Load, Scan, Grid };
    void startJob(const QString &, Job, JobKind kind = JobKind::Other, const QString &source = {});
    void closeSource();
    void showError(const QString &);
    void updateState();
    void modeChanged();
    void cameraChanged();
    void refreshSourceLabel();
    void clearExtraction();
    void clearAlignment();
    void applyRotationEstimate(const astro::RotationEstimate &);
    void resetRotation();
    void clearResult();
    void runExtract();
    void runAlign();
    enum class Advice { Pending, Keep, Kernel, Rotation, Rebuild };
    void requestAdvice(Advice action);
    void runDrizzle();
    void updateGrid();
    void showResult(const std::shared_ptr<astro::Image> &, const astro::Settings &,
                    const std::optional<std::array<double, 3>> &, bool resetView);
    void scheduleAdvice(bool inputsChanged = false);
    void exportImage();
    astro::Settings settings() const;
    void refreshFrame(bool reset = false);
    void setFrameView();
    void refreshSelection(bool table = true);
    void previewKeep(int percent);
    void rebuildPlaylist(bool keepCurrent = false);
    int playlistPosition() const;
    void updatePlaybackLabel();
    void step(int);
    void togglePlayback();
    void stopPlayback();
    void toggleFrame(int);
    void restoreAll();
    QWidget *controls{}, *apRow{}, *angleBox{}, *formulaBox{}, *playBar{};
    const qint64 frameMemoryLimit;
    FrameCachePicker *cachePicker{};
    QPushButton *closeSourceButton{};
    std::vector<QWidget *> idleOnly;
    QComboBox *mode{}, *sensor{}, *pattern{}, *crop{}, *ap{}, *derot{}, *scale{}, *output{}, *kernel{},
        *view{}, *stretch{}, *fps{}, *filter{}, *playbackOrder{}, *gridSuppression{};
    QSpinBox *cropCustom{}, *outCustom{};
    QDoubleSpinBox *rate{}, *epoch{}, *latitude{}, *altitude{}, *azimuth{}, *param{};
    QCheckBox *apOverlay{}, *normalize{}, *weighted{}, *rgb{}, *detail{}, *chroma{}, *whiteBalance{},
        *autoKeep{}, *autoKernel{};
    QPushButton *extractButton{}, *alignButton{}, *drizzleButton{}, *exportButton{}, *restoreButton{},
        *keepButton{}, *kernelButton{}, *rotationButton{}, *play{}, *prev{}, *next{}, *toggle{}, *cancel{};
    QLabel *sourceLabel{}, *keepLabel{}, *status{}, *psf{}, *playLabel{}, *zoomLabel{}, *keepHint{},
        *kernelHint{}, *paramLabel{}, *angleLabel{}, *gridLabel{};
    QSlider *keep{}, *scrub{};
    QProgressBar *progress{};
    QTableView *table{};
    FrameListModel *frameList{};
    QPlainTextEdit *log{};
    QTimer *timer{}, *adviceTimer{};
    AstroCanvas *canvas{};
    FrameGraph *graph{};

    QString path, lastVideo, lastFits, rotationWarning;
    std::shared_ptr<astro::Sequence> loaded, data;
    std::shared_ptr<astro::Alignment> alignment;
    std::shared_ptr<astro::Image> image;
    astro::Settings resultSettings;
    std::vector<int> playlist;
    std::vector<bool> alignedFrames;
    std::array<double, 3> balance{1, 1, 1};
    std::optional<std::array<double, 3>> frameBalance;
    std::optional<double> automaticRate;
    double manualRate = 0, formulaRate = 0, rotationMidpoint = 0;
    bool keepPending = false, kernelPending = false, manualKeep = false;
    int frameIndex = 0;
    std::atomic_bool stop{false};
    QThread *worker{};
    JobKind activeJob = JobKind::Other;
    std::optional<int> loadTarget;
    bool closing = false, applying = false, restartScan = false;
};
