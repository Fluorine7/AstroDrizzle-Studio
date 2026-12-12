#pragma once
#include "image_io.hpp"
#include <QImage>
#include <QMouseEvent>
#include <QWidget>
#include <optional>

// Display conversion always works on a separate image; scientific pixels stay linear.
astro::DisplayOptions displayOptions(int stretch, std::array<double, 3> balance = {1, 1, 1});
QImage stretchPreview(const std::vector<cv::Mat> &planes, int stretch,
                      std::array<double, 3> balance = {1, 1, 1});
QImage weightPreview(const std::vector<cv::Mat> &weights);
std::array<double, 3> previewBalance(const astro::Image &);
std::vector<cv::Mat> framePreview(const astro::Frame &, const astro::Settings &, double rawMax,
                                  const astro::Point *alignment);
class AstroCanvas : public QWidget {
  public:
    explicit AstroCanvas(QWidget *);
    void showImage(QImage, std::vector<cv::Mat>, bool fit, bool crosshair,
                   std::vector<std::pair<QRectF, bool>> grid = {});
    void showComparison(QImage single, const std::shared_ptr<astro::Image> &result, double scale,
                        int stretch, std::array<double, 3> balance, bool reset);
    void fit();
    void magnify(double scale);
    std::function<void(const QString &)> info;

  protected:
    void paintEvent(QPaintEvent *) override;
    void mousePressEvent(QMouseEvent *) override;
    void mouseReleaseEvent(QMouseEvent *) override;
    void mouseMoveEvent(QMouseEvent *) override;
    void mouseDoubleClickEvent(QMouseEvent *) override;
    void leaveEvent(QEvent *) override;
    void wheelEvent(QWheelEvent *) override;
    void resizeEvent(QResizeEvent *) override;

  private:
    QImage image;
    // Comparison uses two separate images and a virtual canvas. Only the left side plays.
    QImage singleFrame;
    std::weak_ptr<astro::Image> comparedResult;
    std::array<double, 3> comparedBalance{};
    int comparedStretch = -1;
    double singleScale = 1;
    QSizeF contentSize() const;
    std::vector<cv::Mat> linear;
    std::vector<std::pair<QRectF, bool>> boxes;
    QPointF offset;
    std::optional<QPointF> drag;
    bool cross = false, fitted = true;
    double zoom = 1;
    void updateInfo(std::optional<QPointF> cursor = {});
};
class FrameGraph : public QWidget {
  public:
    explicit FrameGraph(QWidget *parent) : QWidget(parent) { setMinimumHeight(96); }
    void setData(const astro::Sequence *, const astro::Alignment *);
    int includedCount() const { return int(sorted.size()); }
    void setKeep(int percent);

  protected:
    void paintEvent(QPaintEvent *) override;

  private:
    std::vector<double> quality, light, sorted;
    int keep = 50;
};
